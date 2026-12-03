"""
translate.py - the app in Hindi, Bengali, Marathi and Telugu: the question is translated into English, the
answer is made and checked in English as before (agent.py, checks.py), and the checked answer is translated.

    english, problems = to_english(question, "hi", llm)
    ...  agent.ask(english, ...) -> the checked English answer
    t = from_english(answer, "hi", llm)          # t.text, t.sentences [(english, translated, problems)]

Decided 2026-11-28 (with Animesh): checking in English and then translating keeps every check that exists;
answering in each language would have meant rebuilding the checks of numbers, amounts, periods and clauses
for four languages and three scripts. The four languages were the four largest mother tongues of India in
the Population Census 2011 (table C-16, Office of the Registrar General & Census Commissioner, India).

A translation is checked, sentence by sentence, without a model (check):
  * every citation [D1-p8-5] is there, as often as in the English;
  * every quotation from the wording, taken out before translating and replaced by a marker <q1/>, is put
    back in English, with its translation after it, marked as a translation; the marker must be there once;
  * every clause number ("clause C.I.2", "Section B-2.9") and code ("Excl02") is there as written;
  * the numbers are the same as in the English (digits of the language's script read as 0-9; "5,00,000"
    and "500,000" are the same number; "three days" may become "3 days");
  * the sentence is in the language's script, is not the English left as it was, and has no ordinary
    English words left in it (outside quotations, citations and English in brackets).
The model is given one word for each of 26 insurance terms (glossary.json), so that every answer names a
thing the same way; eval_translate.py counts how often it used them.
A sentence whose translation fails is translated once more; if it fails again it is shown in English with
a note saying why. What the check cannot see is a word translated wrongly ("covered" for "not covered"):
that is why a sample in each language is read before the language is offered (Bengali by Animesh; Hindi,
Marathi and Telugu by Claude, the AI assistant that wrote this app, who reads them less surely than a
fluent reader would).

The first run (2026-11-28, DeepSeek-V4-Flash on Hugging Face, batches of 800 characters one after another,
4,096 tokens a reply) left 34 to 41 of 87 sentences in each language in English: whole batches came back
with nothing readable, at 3,400 to 3,800 output tokens a call, because DeepSeek's reasoning counts against the
reply's tokens and the cut-off JSON could not be read; an answer took 54 to 87 s. Since then: batches of
BATCH_CHARS, TOKENS and TIMEOUT for each call, WORKERS batches at a time, and every complete item of a
cut-off reply is kept (_parse).
"""
import contextvars
import json
import os
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import checks

LANGUAGES = {          # code: (name in English, name in the language, Unicode block of its script)
    "en": ("English", "English", None),
    "hi": ("Hindi", "हिन्दी", (0x0900, 0x097F)),
    "bn": ("Bengali", "বাংলা", (0x0980, 0x09FF)),
    "mr": ("Marathi", "मराठी", (0x0900, 0x097F)),
    "te": ("Telugu", "తెలుగు", (0x0C00, 0x0C7F)),
}
# a quotation from the wording is shown translated, with the document's own English after it, marked as the
# original: “এই বিকল্পটি গ্রহণ করলে” (মূল: "On availing this option"). Until 2026-11-30 the English came first,
# with the translation in brackets after it, and the sentence did not read as Bengali (Animesh's marks)
ORIGINAL_WORD = {"hi": "मूल", "bn": "মূল", "mr": "मूळ", "te": "మూలం"}   # "original"
_DIGITS = {}
for zero in (0x0966, 0x09E6, 0x0C66):        # Devanagari, Bengali and Telugu digits
    for i in range(10):
        _DIGITS[chr(zero + i)] = str(i)
_DIGIT_MAP = str.maketrans(_DIGITS)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CITATION = re.compile(r"\[(?:\s*D\d+-p\d+-\d+\s*,?)+\]")
_CODE = re.compile(r"\bExcl\s?\d+\b", re.I)
_MARKER = re.compile(r"<q\d+/>")
# a list item's "- " (or "* ", "1. "), kept out of the text sent for translation and put back after it: a
# model leaves it out, and without it the items of a list run together into one paragraph (2026-11-29,
# the app, Bengali)
_LIST_MARK = re.compile(r"[ \t]*(?:[-*•]|\d{1,2}[.)])[ \t]+")
# a "- " a model put before its translation (2026-11-29); at the start only: unanchored, it took the "* " of
# "**36 মাস** শেষ" and left "**36 মাস*শেষ", shown as "*36 মাসশেষ" (2026-11-30, Bengali)
_ADDED_MARK = re.compile(r"^[ \t]*[-*•][ \t]+")
# the languages whose sentences end with "।" (Marathi and Telugu use the full stop)
DANDA = ("hi", "bn")
_FINAL_STOP = re.compile(r"(?<![.\d])\.(?=\s*$)")          # a full stop at the end, not "..." or "2.5"
# a citation a model moved after the full stop ("... দায়। [1]"); put back before it, as in the English
_CITATION_AFTER_STOP = re.compile(r"\s*([।.])\s*(\[[^\[\]]+\])\s*$")
_DECORATION = re.compile(r"([*_# ]*)(.*?)([*_ ]*)", re.S)


def _fixed() -> dict:
    """The sentences the app itself writes into an answer, and their entry in ui_text.json: they are
    written once in each language, so that the heading of the conditions reads the same in every answer
    (a model wrote it three ways in three Bengali answers, 2026-11-29)."""
    import agent
    first, second = [answer[a:b].strip() for answer in [agent.NOTHING_FOUND]
                     for a, b in checks.sentence_spans(answer)]
    return {checks.CONDITIONS_HEAD: "conditions_head", checks.NONE_FOUND: "none_found",
            first: "nothing_found_1", second: "nothing_found_2"}


def _fixed_translation(sentence: str, language: str):
    """The translation of a sentence the app writes, from ui_text.json, keeping its bold or italics; None for
    any other sentence."""
    import ui_text
    pre, core, post = _DECORATION.fullmatch(sentence.strip()).groups()
    key = _fixed().get(core)
    return None if key is None else pre + ui_text.t(key, language) + post


def ascii_digits(text: str) -> str:
    return text.translate(_DIGIT_MAP)


def numbers(text: str) -> set:
    """The numbers in a text, as plain digits: "Rs. 5,00,000" and "₹500,000" are both 500000; the digits of
    the Indian scripts are read as 0-9; a number written in words is not a number here."""
    out = set()
    for m in _NUMBER.finditer(ascii_digits(text)):
        n = m.group(0).rstrip(",").replace(",", "")
        out.add(n.rstrip("0").rstrip(".") if "." in n else n)
    return out


_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                     "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i > 1}
_WORD_NUMBER = re.compile(r"\b(" + "|".join(_TENS) + r")(?:[- ](" + "|".join(list(_UNITS)[1:10]) + r"))?\b|\b("
                          + "|".join(_UNITS) + r"|hundred|thousand)\b", re.I)


def word_numbers(english: str) -> set:
    """The numbers an English text writes in words ("three days": 3, "sixty-five": 65), as digits: the
    prompt asks for digits, so "three days" may come back as "3 दिन" (2026-11-28)."""
    out = set()
    for m in _WORD_NUMBER.finditer(english):
        if m.group(1):
            out.add(str(_TENS[m.group(1).lower()] + (_UNITS[m.group(2).lower()] if m.group(2) else 0)))
        else:
            w = m.group(3).lower()
            out.add({"hundred": "100", "thousand": "1000"}.get(w) or str(_UNITS[w]))
    return out


# the words for 2 to 12 in each language: a number the English writes in words may come back in words too
# ("three months": তিন মাস); a larger one must come back as digits, as the prompt asks. 2026-11-30: "sixty
# continuous months" came back as ছয়টি (six) and passed the check, which compared digits only
NUMBER_WORDS = {
    "hi": {2: ["दो"], 3: ["तीन"], 4: ["चार"], 5: ["पाँच", "पांच"], 6: ["छह", "छः"], 7: ["सात"], 8: ["आठ"], 9: ["नौ"],
           10: ["दस"], 11: ["ग्यारह"], 12: ["बारह"]},
    "bn": {2: ["দুই", "দুটি", "দুটো", "দু'টি", "দুবার"], 3: ["তিন"], 4: ["চার"], 5: ["পাঁচ"], 6: ["ছয়", "ছয়"],
           7: ["সাত"], 8: ["আট"], 9: ["নয়", "নয়"], 10: ["দশ"], 11: ["এগারো"], 12: ["বারো"]},
    "mr": {2: ["दोन"], 3: ["तीन"], 4: ["चार"], 5: ["पाच"], 6: ["सहा"], 7: ["सात"], 8: ["आठ"], 9: ["नऊ"], 10: ["दहा"],
           11: ["अकरा"], 12: ["बारा"]},
    "te": {2: ["రెండు"], 3: ["మూడు"], 4: ["నాలుగు"], 5: ["ఐదు"], 6: ["ఆరు"], 7: ["ఏడు"], 8: ["ఎనిమిది"],
           9: ["తొమ్మిది"], 10: ["పది"], 11: ["పదకొండు"], 12: ["పన్నెండు"]},
}


def word_numbers_lost(english: str, translated: str, language: str) -> list:
    """The numbers from 2 to 99 that the English writes in words and the translation has neither as digits nor
    (up to 12) as the language's word. "one" is left out: "any one illness", "from one insurer to another"."""
    need = {n for n in word_numbers(english) if 2 <= int(n) < 100}
    have = numbers(translated)
    words = NUMBER_WORDS.get(language, {})
    return [n for n in sorted(need - have, key=int)
            if not (int(n) <= 12 and any(w in translated for w in words.get(int(n), ())))]


_LEFT = re.compile(r"(?<![\w-])[a-z][a-z'-]{2,}(?![\w-])")


def english_left(translated: str) -> list:
    """Ordinary English words (in small letters) left in a translation, outside quotations, citations, web
    addresses and English in brackets: "ఈ పాలసీ nevertheless అన్ని ... subject ఉంటుంది" (Telugu,
    2026-11-28: the only one of 348 translated sentences)."""
    s = re.sub(r'"[^"]*"|<q\d+/>', " ", translated)
    s = re.sub(r"\([^()]*\)", lambda m: " " if not re.search(r"[^\x00-\x7f]", m.group(0)) else m.group(0), s)
    s = re.sub(r"\[[^\]]*\]|https?://\S+|\S+\.(?:in|com|org|gov)\S*", " ", s)
    return _LEFT.findall(s)


def citations(text: str) -> list:
    """The citations [D1-p8-5] of a text, as often as they occur."""
    return sorted(re.sub(r"\s+", "", m.group(0)) for m in _CITATION.finditer(text))


def clause_numbers(english: str) -> list:
    """The clause numbers ("clause C.I.2": C.I.2) and exclusion codes (Excl02) of an English text."""
    return [m.group("num") for m in checks._CLAUSE_REF.finditer(english)] + \
        [m.group(0) for m in _CODE.finditer(english)]


def _has(text: str, token: str) -> bool:
    """token in text as written, not as part of a longer number or code ("C.I.2" is not in "C.I.21")."""
    return re.search(r"(?<![\w.])" + re.escape(token) + r"(?![\w]|\.\w)", ascii_digits(text)) is not None


def _in_script(text: str, language: str) -> bool:
    """Is the text in the language's script? Its letters and vowel signs (which Python does not count as
    letters: "দাবিগুলি") against Latin letters, leaving out English in brackets, which the prompt asks for
    after an insurance term; at least half as many as the Latin ones. The first rule (half of all letters,
    vowel signs not counted) turned down "- AYUSH দাবিগুলি <q1/>" and "শর্ত ও বর্জন (Conditions and
    exclusions) পাওয়া গেছে:" (2026-11-28)."""
    lo, hi = LANGUAGES[language][2]
    text = re.sub(r"\([^()]*\)", lambda m: "" if not re.search(r"[^\x00-\x7f]", m.group(0)) else m.group(0), text)
    own = sum(lo <= ord(c) <= hi and unicodedata.category(c)[0] in "LM" for c in text)
    latin = sum(c.isascii() and c.isalpha() for c in text)
    return own > 0 and own >= 0.5 * latin


def languages_of(text: str) -> list:
    """The languages whose script the text is written in, if not Latin: ["hi", "mr"] for Devanagari (Hindi
    and Marathi share it), ["bn"], ["te"]; [] for English, for an English question with a word of another
    script in it (at least twice as many of that script's letters and vowel signs as Latin letters), or for
    too few letters to tell."""
    latin = sum(c.isascii() and c.isalpha() for c in text)
    counts = {}
    for code, (_name, _native, block) in LANGUAGES.items():
        if block:
            counts[code] = sum(block[0] <= ord(c) <= block[1] and unicodedata.category(c)[0] in "LM" for c in text)
    best = max(counts.values(), default=0)
    if best < 2 or best < 2 * latin:
        return []
    return [code for code, n in counts.items() if n == best]


def _words(text: str) -> bool:
    """Has the text words of its own, outside quotation markers and citations?"""
    return re.search(r"[^\W\d_]{2,}", _CITATION.sub(" ", _MARKER.sub(" ", text))) is not None


def check(english: str, translated: str, language: str) -> list:
    """What is wrong with the translation of one sentence (or quotation): [] if nothing."""
    problems = []
    found = citations(translated)
    for c in citations(english):
        if c in found:
            found.remove(c)
        else:
            problems.append(f"the citation {c} is missing")
    for r in clause_numbers(english):
        if not _has(translated, r):
            problems.append(f"the clause number {r} is missing")
    markers = _MARKER.findall(english)
    for q in markers:
        if translated.count(q) != 1:
            problems.append(f"the quotation {q} is missing or repeated")
    for q in set(_MARKER.findall(translated)) - set(markers):
        problems.append(f"a quotation marker {q} was added")
    plain = lambda s: _CITATION.sub(" ", _MARKER.sub(" ", s))       # noqa: E731 - numbers outside citations
    lost = numbers(plain(english)) - numbers(plain(translated))
    added = numbers(plain(translated)) - numbers(plain(english)) - word_numbers(plain(english))
    if lost:
        problems.append("a number is missing: " + ", ".join(sorted(lost)))
    in_words = word_numbers_lost(plain(english), plain(translated), language)
    if in_words:
        problems.append("a number written in words is missing (write it in digits): " + ", ".join(in_words))
    if added:
        problems.append("a number was added: " + ", ".join(sorted(added)))
    bare = _CITATION.sub("", _MARKER.sub("", translated)).strip()
    if re.search(r"[^\W\d_]", bare) and not _in_script(bare, language):
        problems.append(f"it is not in {LANGUAGES[language][0]} script")
    if translated.strip() == english.strip() and _words(english):
        problems.append("it was not translated")
    elif english_left(translated):
        problems.append("English words were left: " + ", ".join(dict.fromkeys(english_left(translated))))
    return problems


# ---------------------------------------------------------------- the calls

class Translation:
    """A translated answer: text (Markdown, with the original citations), and sentences: (English,
    translated or None, problems) for each sentence; a sentence left in English has translated None.
    rejected: {sentence index (0-based): the last translation of it that the check turned down}."""

    def __init__(self, text: str, sentences: list, rejected: dict | None = None):
        self.text, self.sentences, self.rejected = text, sentences, rejected or {}

    @property
    def left_in_english(self) -> int:
        return sum(t is None for _e, t, _p in self.sentences)


GLOSSARY_FILE = "glossary.json"
_GLOSSARY = {}
# words of the glossary that are not insurance terms: always these words, but with no English in brackets
# ("টাকা (rupees)" would be odd); added on 2026-11-30, when a translation wrote রুপি and ডকুমেন্ট, and
# "covered" when one wrote আচ্ছাদিত (covered with a cloth) for "provided the same are covered"
PLAIN = ("rupees", "document", "covered", "discharged")


def glossary(language: str) -> dict:
    """{English term: the word for it} in the language (glossary.json; {} without the file)."""
    if not _GLOSSARY:
        import os
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), GLOSSARY_FILE)
        try:
            _GLOSSARY.update(json.load(open(path, encoding="utf-8"))["terms"])
        except (OSError, ValueError, KeyError):
            return {}
    return {term: words[language] for term, words in _GLOSSARY.items() if language in words}


def _term_pattern(term: str) -> re.Pattern:
    p = re.escape(term).replace("isation", "i[sz]ation").replace(r"\-", "[- ]?").replace(r"\ ", r"\s+")
    return re.compile(r"(?<![\w-])" + p + r"(?:s)?(?![\w-])", re.I)


def terms_used(english: str, translated: str, language: str) -> tuple:
    """(listed terms in the English, how many of them have their listed word in the translation): longer
    terms first, so that "pre-hospitalisation expenses" is not also counted as "hospitalisation"."""
    found = used = 0
    rest = english
    for term, word in sorted(glossary(language).items(), key=lambda kv: -len(kv[0])):
        pat = _term_pattern(term)
        if pat.search(rest):
            found += 1
            used += word in translated
            rest = pat.sub(" ", rest)
    return found, used


def _prompt(language: str) -> str:
    name, native, _block = LANGUAGES[language]
    listed = glossary(language)
    words = "; ".join(f"{t} = {w}" for t, w in listed.items() if t not in PLAIN)
    plain = "; ".join(f"{t} = {listed[t]}" for t in PLAIN if t in listed)
    return (
        f"You translate parts of an answer about an Indian health insurance policy from English into {name} "
        f"({native}), for an ordinary reader. Translate each item's text completely and faithfully: add "
        "nothing, leave nothing out, and do not soften or strengthen anything; keep every negation and every "
        "exception (not, no, only, except, excluded, unless) with its meaning. Keep every number exactly as "
        "the English writes it. Keep every citation in square brackets, such as [D1-p8-5], unchanged, at the "
        "end of the same statement. Keep every marker such as <q1/> exactly once and unchanged: it stands "
        "for a quotation. Keep clause numbers and codes (C.I.2, B-2.9, Excl02) exactly as written. For an "
        f"insurance term, use the word that {name} insurance documents use, followed the first time by the "
        "English term in brackets" + (f"; for these terms always use these words: {words}" if words else "") +
        (f". Always write these words too, with no English in brackets: {plain}" if plain else "") +
        ". Write numbers with the digits 0-9, as the English does. Reply with JSON only: {\"items\": [{\"id\": 1, \"text\": \"...\"}, ...]}, "
        "the same ids as given.")


_ITEM = re.compile(r'\{\s*"id"\s*:\s*"?(\d+)"?\s*,\s*"text"\s*:\s*("(?:[^"\\]|\\.)*")\s*\}')


def _parse(content: str) -> dict:
    """{id: text} of every complete item in a reply, also of a reply cut off in the middle."""
    out = {}
    for m in _ITEM.finditer(content or ""):
        try:
            out[int(m.group(1))] = json.loads(m.group(2))
        except ValueError:
            continue
    return out


TOKENS, TIMEOUT = 8192, 120      # a reply's tokens (reasoning included) and seconds, for each call
# A call with no reply after DEADLINE seconds (TRANSLATE_DEADLINE) is left for the next model of the chain
# (llm.chain_providers): on the Space on 2026-12-02, DeepSeek's translation calls took 24, 51, 68, 73 and 151 s
# and one Bengali answer 232 s to translate, while gpt-oss-120b answered in seconds. 40 s, Animesh's choice
# (45 s was proposed). The cost: a batch moved to gpt-oss has its more frequent slips of meaning (measured on
# 2026-11-30); "Translated by" names every model used.
DEADLINE = 40
# batches at a time (TRANSLATE_WORKERS in .env for another number): 8 since 2026-11-30, when the 6 answers of
# translation_samples_long.json took 196 s in Bengali at 8 and 356 s at 3, with backup models making 10 of 39
# and 8 of 42 calls (rate limits on both Hugging Face models at once, then Groq)
WORKERS = 8


def workers() -> int:
    """Batches at a time: TRANSLATE_WORKERS, or WORKERS. More is quicker for a long answer (6 or more batches
    went in rounds of 3, 80 to 103 s in the app, 2026-11-30), but more calls at once can meet more rate
    limits, and then a backup model translates (measured with eval_translate.py --workers: see WORKERS)."""
    try:
        return max(1, int(os.getenv("TRANSLATE_WORKERS", "") or WORKERS))
    except ValueError:
        return WORKERS


def translator():
    """The model chain of llm.py, with room for translations (TOKENS, TIMEOUT). TRANSLATE_HF_MODEL (and
    TRANSLATE_HF_FALLBACK) in .env put another Hugging Face model first for translations only: DeepSeek, the
    answering model, took up to 67 s for one translation call in the app (2026-11-30), so the two are to be
    compared with eval_translate.py --hf-model before the app's default is changed."""
    import llm
    main = os.getenv("TRANSLATE_HF_MODEL", "").strip()
    models = (main, os.getenv("TRANSLATE_HF_FALLBACK", "").strip() or llm.DEFAULT_HF_MODEL) if main else None
    return llm.text_llm(max_tokens=TOKENS, timeout=TIMEOUT, hf_models=models, deadline=deadline())


def deadline() -> float:
    try:
        return max(1.0, float(os.getenv("TRANSLATE_DEADLINE", "") or DEADLINE))
    except ValueError:
        return float(DEADLINE)


def _call(llm, language: str, items: dict) -> tuple:
    """({id: text}, why an item may be missing)."""
    from langchain_core.messages import HumanMessage, SystemMessage
    payload = json.dumps({"items": [{"id": k, "text": v} for k, v in items.items()]}, ensure_ascii=False)
    try:
        reply = llm.invoke([SystemMessage(_prompt(language)), HumanMessage(payload)])
    except Exception as e:  # noqa: BLE001 - every provider failed: these items stay in English
        return {}, f"no model answered ({type(e).__name__})"
    meta = getattr(reply, "response_metadata", None) or {}
    cut = meta.get("finish_reason") == "length"
    return _parse(getattr(reply, "content", "") or ""), ("the reply was cut off at its token limit" if cut
                                                         else "the reply did not have it")


def _protect(sentence: str, quotes: list) -> str:
    """The sentence with each quotation replaced by a marker <qN/> (N counts over the whole answer)."""
    def keep(m):
        quotes.append(m.group(0))
        return f"<q{len(quotes)}/>"
    return checks._QUOTED.sub(keep, sentence)


BATCH_CHARS = 500      # English characters per call: a whole answer in Telugu, with its quotations, can pass
                       # the output tokens of a reply, reasoning included


def _batches(items: dict) -> list:
    out, size = [{}], 0
    for k, v in items.items():
        if out[-1] and size + len(v) > BATCH_CHARS:
            out.append({})
            size = 0
        out[-1][k] = v
        size += len(v)
    return out


def _translate_items(llm, language: str, items: dict) -> tuple:
    """({id: translation}, {id: problems}, {id: the last translation turned down}): the items in batches of
    about BATCH_CHARS, then once more for the items that failed."""
    done, problems, rejected = {}, {}, {}
    todo = dict(items)
    for _attempt in range(2):
        if not todo:
            break
        got, why = {}, {}
        batches = _batches(todo)
        with ThreadPoolExecutor(max_workers=workers()) as pool:   # each in the caller's session (session.py)
            futures = [pool.submit(contextvars.copy_context().run, _call, llm, language, b) for b in batches]
            for b, f in zip(batches, futures):
                items, note = f.result()
                got.update(items)
                why.update({k: note for k in b if k not in items})
        for k, english in todo.items():
            t = got.get(k)
            p = [f"no translation came back ({why.get(k, 'the reply did not have it')})"] if not t else \
                check(english, t, language)
            if p:
                problems[k] = p
                if t:
                    rejected[k] = t
            else:
                done[k] = t
                problems.pop(k, None)
        todo = {k: v for k, v in todo.items() if k not in done}
    return done, problems, {k: v for k, v in rejected.items() if k not in done}


def from_english(answer: str, language: str, llm) -> Translation:
    """The checked English answer in the language (see the module text)."""
    if language == "en" or not answer.strip():
        return Translation(answer, [(answer[a:b], answer[a:b], []) for a, b in checks.sentence_spans(answer)])
    spans = checks.sentence_spans(answer)
    quotes, items, marks = [], {}, {}
    fixed = {}
    for i, (a, b) in enumerate(spans, 1):
        m = _LIST_MARK.match(answer, a, b)
        marks[i] = m.group(0) if m else ""
        fixed_i = _fixed_translation(answer[a + len(marks[i]):b], language)
        if fixed_i is not None:
            fixed[i] = fixed_i
            continue
        items[i] = _protect(answer[a + len(marks[i]):b], quotes)
    q0 = len(spans)
    for j, q in enumerate(quotes, 1):
        items[q0 + j] = q.strip("\"“”")
    bare = {k: v for k, v in items.items() if k <= q0 and not _words(v)}     # "- <q1/> [D1-p43-3]": a quotation
    to_send = {k: v for k, v in items.items() if k not in bare}
    done, problems, rejected = _translate_items(llm, language, to_send) if to_send else ({}, {}, {})
    # a sentence (not a quotation): no "- " of the model's own, and its citation before its full stop
    done = {k: _CITATION_AFTER_STOP.sub(r" \2\1", _ADDED_MARK.sub("", t, count=1)) if k <= q0 else t
            for k, t in done.items()}
    # bold or italics the translation did not keep whole ("**3 বছর** ... *36 মাসশেষ", 2026-11-30, Bengali):
    # an asterisk left alone would show, and turn the rest of the line to italics; the words stay
    done = {k: t.replace("*", "") if k in items and t.count("*") != items[k].count("*") else t
            for k, t in done.items()}
    # Hindi and Bengali end a sentence with "।", not ".": two Bengali sentences ended "[D1-p8-2]." (Animesh,
    # 2026-11-30); Marathi and Telugu use the full stop
    if language in DANDA:
        done = {k: _FINAL_STOP.sub("।", t) if k <= q0 else t for k, t in done.items()}
    done.update(bare)
    if not to_send or any(k <= q0 for k in done):
        done.update(fixed)      # not when no sentence of the model's came back: then the answer stays English

    word = ORIGINAL_WORD[language]

    def quotation(j):
        original = quotes[j - 1]
        t = done.get(q0 + j)
        if t is None:
            return original                    # not translated: the document's words alone, as they are
        inner = ascii_digits(t.strip("\"“” "))
        return f"“{inner}” ({word}: {original})"

    pieces, sentences, last = [], [], 0
    for i, (a, b) in enumerate(spans, 1):
        pieces.append(answer[last:a])
        t = done.get(i)
        if t is None:
            pieces.append(answer[a:b])
            sentences.append((answer[a:b], None, problems.get(i, [])))
        else:
            # digits 0-9, as the prompt asks and as glossary.json records for Bengali; a model still wrote
            # "২৫%" in one sentence and "25%" in the next (2026-11-29, the app); the check reads both alike
            t = marks[i] + _MARKER.sub(lambda m: quotation(int(m.group(0)[2:-2])), ascii_digits(t))
            pieces.append(t)
            sentences.append((answer[a:b], t, []))
        last = b
    pieces.append(answer[last:])
    return Translation("".join(pieces), sentences, {i - 1: rejected[i] for i in range(1, len(spans) + 1)
                                                    if i in rejected})


def to_english(question: str, language: str, llm) -> tuple:
    """(the question in English, problems): the numbers (clause numbers among them) must come through
    unchanged."""
    if language == "en":
        return question, []
    from langchain_core.messages import HumanMessage, SystemMessage
    name = LANGUAGES[language][0]
    system = (f"Translate this question about an Indian health insurance policy from {name} into plain "
              "English, faithfully: add nothing and leave nothing out. Keep every number, date, amount and "
              "clause number exactly as written. An amount of money is in Indian rupees, whatever word the "
              "question uses for it (টাকা in Bengali means rupees): write rupees, never taka. Reply with the "
              "English question only.")
    problems = []
    for _attempt in range(2):
        reply = llm.invoke([SystemMessage(system), HumanMessage(question)])
        english = (getattr(reply, "content", "") or "").strip().strip('"')
        problems = [] if numbers(question) == numbers(english) else ["the numbers differ"]
        if english and not problems:
            return english, []
    return english, problems or ["no translation came back"]
