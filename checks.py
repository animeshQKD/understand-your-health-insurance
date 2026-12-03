"""
checks.py - the deterministic check of an answer about a document: traceground 0.2.0 (used as it is,
from PyPI) plus four checks of this project. No language model is involved, and nothing in the answer is
changed: every problem is reported with the span, the reason and what the document actually says.

    check(answer, passages, question="", calls=None) -> traceground.result.Result

passages  {passage id: text}, or {passage id: {"text": ..., "clause": "3", "ref": "C.I.3"}} when the reader
          knows the clause a passage belongs to (as printed, and its full reference). Ids must contain no decimal point: traceground reads "4.2" in a
          citation [D1-p7-4.2] as a number of the answer (measured 2026-11-22), so a clause number lives in
          the passage's "clause" field and in its label, never in its id.
calls     the tool calls of this answer, [{"name", "args", "result"}]; the calculator's are "calculate".

What traceground checks (unchanged): numbers and quotes against the passages, the question and the tool
results; failed tool calls; tools never called; thinking aloud; "the passages do not say X" followed by X.

What this module changes in traceground's input: clause numbers in the passages ("4.2 Co-payment",
"Section 6", "Excl 07") are masked before traceground reads them, since it accepts a whole number of the
answer that a clause number rounds to ("6%" on "6.2 Expenses ...", measured 2026-11-22). Clause numbers
are checked by check 3 instead, on the unmasked text.

What this module adds, because traceground does not do it:
  1. numbers in the CITED passages: traceground accepts a number found in any passage, so "the co-payment
     for Plan A is 20%" passes when 20% is Plan B's (measured). Each sentence that cites passages is
     checked again against those passages only;
  2. durations: "24 months" for "2 years" is right (traceground reports it), and "2 years" for "3 years"
     is wrong (traceground does not check whole numbers up to 10). Every duration is compared, in months
     or in days (units.py), with the durations of the cited passages;
  3. clause numbers: "under clause 4.3" when the cited passage is clause 4.2, or "clause C.I.4" when it is
     C.I.3 (traceground skips numbers after "clause" and "section", as it skips "Eq. (3)", and does not
     read references with letters or Roman numerals at all);
  4. calculator inputs: traceground accepts a number that equals a tool result, so the calculator's own
     inputs must be, exactly, numbers of the document, the question or an earlier calculation; otherwise a
     made-up amount can pass through it;
  5. amounts of money by value (money.py): "₹6 lakh" must be 6,00,000 in the cited passages, the question
     or a tool result, exactly unless hedged ("about ₹6 lakh"); traceground lets "₹6 lakh" pass on a
     bare 6 or 6.2;
  6. dates (dates.py): every date in the answer must be the person's own date (in the question), a date
     in the cited passages, or a result of the date tool, and the date tool's inputs must be the person's
     date and a period the passages give (24 months, 3 years, 30 days). The model never works out a date.

check_terms (a note, severity "low", never repaired or shown as a warning): a named benefit or condition
("domiciliary hospitalisation", "AYUSH") in a sentence must appear in a passage that sentence cites.

Unsure means silent: each added check reports only when the passages give something to compare with
(a duration of the same kind, a clause number of their own).
"""
import re

from traceground import check_answer
from traceground import citations as tg_citations
from traceground import textnorm as tg_text
from traceground.result import Finding, Result

import dates
import money
import units
from calculator import format_indian

FILES_VERSION = "2026-11-23a"

CALCULATOR = "calculate"
DATE_TOOL = dates.NAME
PERCENT_CONSTANT = 100          # "x * 10 / 100": the 100 is not an amount from the document

# a clause reference as the documents number them: 4.3, 4.1.1 (ICICI), C.I.3 (Go Digit), III.A.1.2 and
# III.A.1.i (United India). Letters and Roman numerals are matched in capitals only ("(?-i:"), so that
# "clause a" or "section i" is not read as a reference.
_REF = (r"(?-i:(?:\d{1,3}|[IVX]{1,5}|[A-Z])(?:\.(?:\d{1,3}|[IVX]{1,5}|[A-Z]|[ivx]{1,4}|[a-z]))*)"
        r"(?![\w])")
_CLAUSE_REF = re.compile(r"\b(?:clause|section|sec\.|condition|para(?:graph)?|article|item)\s+"
                         rf"(?:no\.\s*)?(?P<num>{_REF})", re.I)
_CLAUSE_LIKE = re.compile(r"(?<![\d.])\d+(?:\.\d+)+(?![\d])")       # 4.2, 4.1.1 (not 12 or 1.5% alone)


# "in Clause 7. EXCLUSIONS, which states ...": a clause number and its heading, not the end of a sentence
# (2026-11-26, third run, p13i)
_HEADING_AFTER = re.compile(r"\b(?:clause|section)\s+[\dA-Z.]*\d\.\s*$", re.I)
_NOT_AN_END = re.compile(r"\b(?:Rs|No|Nos|Sl|Sr|Cl|Sec|approx|viz|i\.e|e\.g|Dr|Mr|Mrs|Ms|St|Vol)\.\s*$")


_LEADING_CITATION = re.compile(r"\s*\[(?:\s*D\d+-p\d+-\d+\s*,?)+\]\s*")


def _open_quote(s: str) -> bool:
    """Does s end inside a quotation? (an odd number of straight quotes, or more “ than ”). Used on one line:
    "the heading "D. EXCLUSIONS"" is one sentence (2026-11-26, p13d)."""
    return s.count('"') % 2 == 1 or s.count("“") > s.count("”")


def sentence_spans(text: str) -> list:
    """traceground's sentence spans, joined where it ends a sentence after "Rs.", "No.", "Sl." or "e.g.":
    "up to Rs. 5,000 per day [D1-p7-2]." is one sentence (Indian amounts are written "Rs. 5,000";
    traceground 0.2.0 splits after "Rs.", measured 2026-11-23)."""
    out = []
    for a, b in _line_parts(text, tg_text.sentence_spans(text)):
        if out and text.find("\n", out[-1][1], a) < 0 and (
                _NOT_AN_END.search(text[out[-1][0]:out[-1][1]]) or _HEADING_AFTER.search(text[out[-1][0]:out[-1][1]])
                and re.match(r"[A-Z]{4,}\b", text[a:b]) or
                _open_quote(text[text.rfind("\n", 0, out[-1][1]) + 1:out[-1][1]])):
            out[-1] = (out[-1][0], b)       # "Rs." is no end, nor a full stop inside a quotation on the line
        else:
            out.append((a, b))
    # a citation written after the full stop belongs to the sentence before it: 'It states that "... in India
    # only." [D1-p16-4] Treatment taken outside India is excluded [D1-p11-4].' (2026-11-27, tuning run, g3)
    for i in range(1, len(out)):
        (pa, pb), (a, b) = out[i - 1], out[i]
        m = _LEADING_CITATION.match(text, a, b)
        if m and text.find("\n", pb, m.end()) < 0:
            rest = a + len(m.group(0))
            rest += len(text[rest:b]) - len(text[rest:b].lstrip())
            out[i - 1], out[i] = (pa, a + len(m.group(0).rstrip())), (rest, b)
    return [(a, b) for a, b in out if b > a]


def _line_parts(text: str, spans) -> list:
    """The spans cut at line breaks: a sentence never runs from one bullet into the next (traceground's
    may: "... Company." [3]\n- "Post-hospitalisation ..." is one span of traceground 0.2.0)."""
    out = []
    for a, b in spans:
        for m in re.finditer(r"[^\n]+", text[a:b]):
            if m.group(0).strip():
                lead = len(m.group(0)) - len(m.group(0).lstrip())
                out.append((a + m.start() + lead, a + m.end()))
    return out


# 2026-11-24, u1: "1% of Rs. 5,00,000 is Rs. 5,000" worked out without the calculator; the message
# pointed only at an unrelated passage that happens to say Rs. 5,000 (the health check-up maximum)
_WORKED_OUT = " If it was worked out from other numbers, call the calculator and give its result."


def _texts(passages: dict) -> dict:
    out = {}
    for pid, p in (passages or {}).items():
        if "." in str(pid):
            raise ValueError(f"passage id {pid!r} contains a decimal point; traceground would read it as a number")
        out[str(pid)] = p["text"] if isinstance(p, dict) else str(p)
    return out


_HEADING_NUM = re.compile(r"(?m)^\s*\d+(?:\.\d+)+\.?(?=\s+[A-Z(])")             # "4.2 Co-payment" at a line start
_WORD_NUM = re.compile(r"\b(?:clause|section|sec\.|condition|article|para(?:graph)?|item|excl(?:usion)?|code)"
                       r"\s*[-:]?\s*(?:no\.\s*)?(?:(?:[IVX]{1,5}|[A-Z])\.){0,3}\d+(?:\.\d+)*(?:\.[ivx]{1,4})?"
                       r"(?:\s?\([a-z0-9]{1,3}\))?", re.I)       # also "Clause III.A.1.i" (United India)
_DEEP_NUM = re.compile(r"(?<![\d.])\d+\.\d+\.\d+(?:\.\d+)*(?![\d])")                 # 4.1.1: never an amount


def mask_clause_numbers(text: str, clause: str = "") -> str:
    """The text with the digits of its clause numbers replaced by '#' (same length), for traceground."""
    spans = [m.span() for rx in (_HEADING_NUM, _WORD_NUM, _DEEP_NUM) for m in rx.finditer(text)]
    if clause:
        spans += [m.span() for m in re.finditer(rf"^\s*{re.escape(clause)}(?![\d])", text)]
    chars = list(text)
    for a, b in spans:
        for i in range(a, b):
            if chars[i].isdigit():
                chars[i] = "#"
    return "".join(chars)


def _clauses(passages: dict, key: str = "clause") -> dict:
    """{id: the passage's clause number as printed ("3")}, or with key="ref" its full reference ("C.I.3")."""
    return {str(pid): str(p.get(key) or "") for pid, p in (passages or {}).items() if isinstance(p, dict)}


def _overlaps(f, a: int, b: int) -> bool:
    return f.start < b and a < f.end


def _finding(check, severity, start, end, answer, sentence, message, evidence=None) -> Finding:
    return Finding(check=check, severity=severity, start=start, end=end, text=answer[start:end],
                   sentence=sentence, message=message, evidence=evidence or [])


def _leads_cited_list(answer: str, end: int, core: str) -> bool:
    """A line that only leads into a list ("The standard exclusions (Section D.I) are:") whose bullets each cite
    their passage (2026-11-26, sixth held-out run, p13d: two such lines were the answer's only problems)."""
    if not core.rstrip().endswith(":") or "\n" in core.strip():
        return False
    bullets = []
    for line in answer[end:].lstrip("\n").split("\n"):
        if not re.match(r"\s*[-*•]\s", line):
            break
        bullets.append(line)
    return bool(bullets) and all(PASSAGE_ID.search(line) for line in bullets)


def _bullet_ids(answer: str, pos: int) -> list:
    """The passage ids cited on the bullet line ("- ...") that position pos is on; [] if it is not a bullet.
    A bullet is one item: its citation at the end covers all its sentences (2026-11-26, held-out run: a
    bullet copying two sentences of a clause, cited once, was flagged uncited in 12 answers)."""
    start = answer.rfind("\n", 0, pos) + 1
    end = answer.find("\n", pos)
    line = answer[start:end if end >= 0 else len(answer)]
    return PASSAGE_ID.findall(line) if re.match(r"\s*[-*•]\s", line) else []


def _scope(sentence: str, texts: dict) -> tuple:
    """(the ids the sentence cites, the ids to check against): the cited ones, or all when none."""
    cited = tg_citations.cited(sentence, texts.keys())
    return cited, (cited or list(texts))


def _number_supported(text: str, sources: dict, question: str, calls) -> bool:
    r = check_answer(text, sources=sources, question=question, trace=calls or None, check_quotes=False,
                     check_wording=False, check_bindings=False, check_small_integers=True)
    return not any(f.severity == "high" and f.check == "number" for f in r.findings)


def _question_numbers(question: str) -> set:
    return set(re.findall(r"(?<![\d.,])\d+(?:\.\d+)?(?![\d,])", question or ""))


def _check_durations(answer, spans, texts, question, base, extra, stats, handled):
    replaced = []
    for a, b in spans:
        sentence = answer[a:b]
        markers = tg_citations.marker_spans(sentence, texts.keys())
        cited, scope = _scope(sentence, texts)
        evidence = [(pid, d) for pid in scope for d in units.find_durations(texts[pid])]
        evidence += [("question", d) for d in units.find_durations(question)]
        for d in units.find_durations(sentence):
            if any(m0 <= d.start < m1 for m0, m1 in markers):
                continue
            stats["durations_checked"] += 1
            if sentence[d.number_start:d.number_end] in _question_numbers(question):
                handled.append((a + d.start, a + d.end))
                continue       # the person's own number: "my father is 70" -> "a 70-year-old" (2026-11-26, x16)
            s0, s1 = a + d.start, a + d.end
            n0, n1 = a + d.number_start, a + d.number_end
            handled.append((s0, s1))
            match = next(((pid, e) for pid, e in evidence if units.equivalent(d, e)), None)
            flagged = [f for f in base.findings if f.check == "number" and f.severity == "high" and _overlaps(f, n0, n1)]
            if match:
                pid, e = match
                if flagged and e.text.lower() != d.text.lower():
                    replaced += flagged
                    stats["durations_converted"] += 1
                    eq = units.equation(d)
                    extra.append(_finding(
                        "conversion", "low", s0, s1, answer, sentence,
                        f"\"{d.text}\" is the same as \"{e.text}\" in {pid}" + (f": {eq}." if eq else "."),
                        [{"source": pid, "value": e.text, "context": e.text}]))
                continue
            same_kind = [(pid, e) for pid, e in evidence if e.group == d.group]
            if flagged:
                continue           # traceground reports it
            if not same_kind:
                # nothing of the same kind in the cited passages: right only if it comes from elsewhere, and
                # then it cites the wrong passage. "within 30 days ... [the rest-cure exclusion]" for the
                # 30-day waiting period passed (2026-12-01, heldout_claude.json c12)
                elsewhere = [pid for pid in texts if pid not in scope
                             and any(units.equivalent(d, e) for e in units.find_durations(texts[pid]))]
                if cited and elsewhere:
                    stats["durations_unsupported"] += 1
                    extra.append(_finding(
                        "duration", "high", s0, s1, answer, sentence,
                        f"\"{d.text}\" is not in the cited passage{'s' if len(cited) > 1 else ''} "
                        f"({', '.join(cited)}), which give{'' if len(cited) > 1 else 's'} no period of that kind; "
                        f"it appears in {', '.join(elsewhere[:4])}: cite the passage it comes from.",
                        [{"source": pid, "value": d.text, "context": d.text} for pid in elsewhere[:3]]))
                continue
            elsewhere = [pid for pid in texts if pid not in scope
                         and any(units.equivalent(d, e) for e in units.find_durations(texts[pid]))]
            given = ", ".join(sorted({e.text for _pid, e in same_kind}))
            where = (f" It also appears in {', '.join(elsewhere)}, which the sentence does not cite: cite them only "
                     f"if they are about the same thing." if elsewhere else "") + _WORKED_OUT
            stats["durations_unsupported"] += 1
            extra.append(_finding(
                "duration", "high", s0, s1, answer, sentence,
                f"\"{d.text}\" is not in the {'cited passages' if cited else 'passages'} or the question; "
                f"they give: {given}.{where}",
                [{"source": pid, "value": e.text, "context": e.text} for pid, e in same_kind[:3]]))
    return replaced


def _tool_texts(calls) -> str:
    return " ".join(str(c.get("result", "")) for c in calls or [])


def _check_amounts(answer, spans, texts, question, calls, findings, stats, handled):
    """Returns (new findings, traceground findings they replace): for a wrong amount of money this
    project's message names the amounts the passages give, where traceground's may offer a percentage
    as the closest value; for a right one, traceground's "number" finding (if any) is dropped."""
    out, replaced = [], []
    tools = _tool_texts(calls)
    for a, b in spans:
        sentence = answer[a:b]
        markers = tg_citations.marker_spans(sentence, texts.keys())
        cited, scope = _scope(sentence, texts)
        evidence = [(pid, x) for pid in scope for x in money.find_amounts(texts[pid])]
        evidence += [("question", x) for x in money.find_amounts(question)]
        evidence += [("tool result", x) for x in money.find_amounts(tools)]
        for x in money.find_amounts(sentence):
            if not x.marked or any(m0 <= x.start < m1 for m0, m1 in markers):
                continue
            stats["amounts_checked"] += 1
            s0, s1 = a + x.start, a + x.end
            overlapping = [f for f in findings if _overlaps(f, s0, s1) and f.severity == "high"]
            if any(money.supports(x, e) for _pid, e in evidence):
                # the amount is there: traceground may still miss it where the PDF glues it to a word
                # ("orRs.40,000/-" in ICICI 4.3), so its "number" finding is a false alarm
                replaced += [f for f in overlapping if f.check == "number"]
                handled.append((s0, s1))
                continue
            in_passages = sorted({money.rupees_text(e) for pid, e in evidence
                                  if pid in texts and e.marked and e.rupees >= 100}, key=len)
            elsewhere_given = sorted({money.rupees_text(e) for pid, e in evidence
                                      if pid not in texts and e.marked and e.rupees >= 100}, key=len)
            if not in_passages and not elsewhere_given:
                continue                                   # no amount of money to compare with
            if any(f.check != "number" for f in overlapping):
                continue                                   # reported already by a check of this project
            replaced += overlapping
            elsewhere = [pid for pid in texts if pid not in scope
                         and any(money.supports(x, e) for e in money.find_amounts(texts[pid]))]
            stats["amounts_unsupported"] += 1
            value = money.rupees_text(x)
            what = f"\"{x.text}\"" + ("" if x.text.replace(" ", "") == value else f" ({value})")
            where_cited = ("the cited passage" if len(cited) == 1 else "the cited passages") if cited \
                else "the passages"
            verb = "gives" if len(cited) == 1 else "give"
            gives = (f"{where_cited} {verb} {', '.join(in_passages[:5])}" if in_passages else
                     f"{where_cited} {verb} no amount of money")
            msg = f"{what} is not in {where_cited}, the question or a tool result; {gives}."
            if elsewhere:
                msg += (f" It also appears in {', '.join(elsewhere)}, which the sentence does not cite: cite them "
                        f"only if they are about the same thing.")
            msg += _WORKED_OUT
            out.append(_finding("amount", "high", s0, s1, answer, sentence, msg))
    return out, replaced


def _check_cited_numbers(answer, spans, texts, question, calls, findings, stats, handled):
    out = []
    for a, b in spans:
        sentence = answer[a:b]
        cited, _scope_ids = _scope(sentence, texts)
        if not cited or len(cited) == len(texts):
            continue
        sub = {pid: texts[pid] for pid in cited}
        # "Code Excl 38" is the label of an exclusion, masked in the passages: masked here too (2026-11-27,
        # held-out run, n13s); the clause check compares clause numbers
        sentence = mask_clause_numbers(sentence)
        r = check_answer(sentence, sources=sub, question=question, trace=calls or None, check_quotes=False,
                         check_wording=False, check_bindings=False)
        for f in r.findings:
            if f.check != "number" or f.severity != "high":
                continue
            s0, s1 = a + f.start, a + f.end
            if any(_overlaps(g, s0, s1) for g in findings + out) or any(h0 < s1 and s0 < h1 for h0, h1 in handled):
                continue                           # already reported, or a duration or an amount checked above
            stats["numbers_not_in_cited"] += 1
            elsewhere = [pid for pid in texts if pid not in cited
                         and _number_supported(f"The value is {f.text}.", {pid: texts[pid]}, "", None)]
            where = (f" It also appears in {', '.join(elsewhere)}: cite them only if they are about the same "
                     f"thing." if elsewhere else "") + _WORKED_OUT
            out.append(_finding(
                "number-not-in-cited", "high", s0, s1, answer, sentence,
                f"\"{f.text}\" is not in the cited passage{'s' if len(cited) > 1 else ''} ({', '.join(cited)}).{where}",
                [{"source": pid, "value": "", "context": ""} for pid in elsewhere]))
    return out


def _item_path(rest: str, text: str) -> bool:
    """"f.i": a line labelled "f)" or "f.", and after it a line labelled "i." or "i)", in text."""
    at = 0
    for label in rest.split("."):
        if not label or len(label) > 4:
            return False
        m = re.compile(rf"(?m)^\s*\(?{re.escape(label)}[.)]\s").search(text, at)
        if not m:
            return False
        at = m.end()
    return True


def _check_clauses(answer, spans, texts, clauses, refs, question, stats, passages=None):
    """A clause reference in the answer must be the cited passage's clause (its full reference, the number
    as printed, or a heading above it: "section C" for C.I.3), or appear in the cited passages, anywhere in
    the clause a cited passage is part of, or the question ("as per Clause III.A.1.i"). SBI's C.1 is split
    over pages 8 and 9, and "Co-payment under Section E.6" is in its second passage: a quotation of it citing
    the first was flagged, though the quotation check accepts it (2026-11-30)."""
    out = []
    for a, b in spans:
        sentence = answer[a:b]
        cited, scope = _scope(sentence, texts)
        for m in _CLAUSE_REF.finditer(sentence):
            num = m.group("num")
            if num == "I" and re.match(r"\s+[a-z]", sentence[m.end("num"):]):
                continue                      # "the clause I mentioned": a pronoun
            stats["clauses_checked"] += 1
            token = re.compile(rf"(?<![\w.]){re.escape(num)}(?![\w]|\.\w)")
            if token.search(question):
                continue
            own = {c for pid in scope for c in (clauses.get(pid, ""), refs.get(pid, "")) if c}
            if any(c == num or c.startswith(num + ".") for c in own):
                continue
            if any(token.search(texts[pid]) or (passages and token.search(_clause_text(pid, passages)))
                   for pid in scope):
                continue
            # "Clause C.3.l" for item l) of the cited clause C.3 (2026-11-27, held-out run, n04h)
            if any(num.startswith(c + ".") and re.search(rf"(?m)^\s*\(?{re.escape(num[len(c) + 1:])}[.)]\s",
                                                       texts[pid]) for pid in scope
                   for c in (refs.get(pid, ""), clauses.get(pid, "")) if c):
                continue
            # "clause 4.2.f.i" for list i. under item f) of the cited clause 4.2, which itself writes "4.2.f).i"
            # (2026-12-03, National, reading_questions.json r17i): each label in turn, in the whole clause
            if any(num.startswith(c + ".") and _item_path(num[len(c) + 1:], _clause_text(pid, passages or {pid: texts[pid]}))
                   for pid in scope for c in (refs.get(pid, ""), clauses.get(pid, "")) if c):
                continue
            item = re.compile(rf"(?<![\w.])\(?{re.escape(num)}[.)]")   # "9.Cataract": a numbered item of the list
            if m.group(0).lower().startswith("item") and any(item.search(texts[pid]) for pid in scope):
                continue                      # "listed as item 9 under ... clause 6.3" (2026-11-26, p09i)
            shown = sorted({refs.get(pid) or clauses.get(pid, "") for pid in scope} - {""} |
                           {x for pid in scope for x in _CLAUSE_LIKE.findall(texts[pid])})
            if not shown:
                continue                      # the passages show no clause numbers: nothing to compare with
            stats["clauses_unsupported"] += 1
            s0, s1 = a + m.start("num"), a + m.end("num")
            where = "cited passage" if len(cited) == 1 else "cited passages" if cited else "passages"
            cited_refs = [refs.get(pid) or clauses.get(pid, "") for pid in cited]
            if cited and all(cited_refs):
                what = (f"the cited passage is clause {cited_refs[0]}" if len(cited) == 1 else
                        f"the cited passages are clauses {', '.join(cited_refs)}")
            else:
                what = f"they show clause numbers {', '.join(shown[:6])}"
            out.append(_finding(
                "clause", "high", s0, s1, answer, sentence,
                f"Clause {num} is not in the {where} or the question; {what}.",
                [{"source": pid, "value": refs.get(pid) or clauses.get(pid, ""), "context": ""} for pid in scope[:3]]))
    return out


_WORD_RE = re.compile(r"\b(" + "|".join(sorted((re.escape(w) for w in units.WORDS if len(w) > 2), key=len,
                                                 reverse=True)) + r")\b", re.I)
_PERCENT_AFTER = re.compile(r"\s*(?:%|per\s?cent)", re.I)


def exact_numbers(text: str) -> set:
    """Every number of `text` as an exact value: digits with their scale word (5 lakh = 500000), number
    words ("thirty" = 30), and a percentage also as a fraction (10% = 0.1)."""
    from decimal import Decimal
    out = set()
    for x in money.find_amounts(text):
        out.add(x.rupees)
        if _PERCENT_AFTER.match(text, x.end):
            out.add(x.rupees / 100)
    for m in _WORD_RE.finditer(text):
        v = units.WORDS.get(re.sub(r"[\s\-]+", " ", m.group(1).lower()))
        if v is None:
            v = units.WORDS.get(re.sub(r"[\s\-]+", "-", m.group(1).lower()))
        if v is not None:
            out.add(Decimal(v))
    return out


def _check_calculator_inputs(answer, spans, texts, question, calls, stats):
    """Each input of a calculator call must be, exactly, a number of the (clause-masked) passages, the
    question or an earlier calculator result: rounding is not allowed here (5 is not 5.5)."""
    from decimal import Decimal
    out = []
    known = set().union(*(exact_numbers(t) for t in texts.values())) if texts else set()
    known |= exact_numbers(question)
    for i, c in enumerate(calls or []):
        if c.get("name") != CALCULATOR:
            continue
        res = c.get("result") or {}
        if not isinstance(res, dict) or "error" in res:
            continue
        for v in res.get("inputs", []):
            if v == PERCENT_CONSTANT:
                continue
            stats["calculator_inputs_checked"] += 1
            if Decimal(str(v)) in known:
                continue
            stats["calculator_inputs_unsupported"] += 1
            where = _where_used(answer, spans, res.get("value"))
            s0, s1, sentence = where if where else (0, 0, "")
            out.append(_finding(
                "calculator-input", "high", s0, s1, answer, sentence,
                f"The calculator was given {v} (in \"{res.get('expression', '')}\"), which is not in the document, "
                f"the question or an earlier calculation.",
                [{"source": f"call {i + 1}", "value": str(v), "context": res.get("expression", "")}]))
        if res.get("value") is not None:
            known.add(Decimal(str(res["value"])))
    return out


def _calculator_calls_supported(calls, masked, question) -> set:
    """The numbers (1, 2, ...) of the calculator calls whose every input this module's own check accepts: a
    number of the passages, the question or an earlier result, read with its scale ("₹10 lakhs" is
    10,00,000). traceground's "argument" finding on such a call is dropped: it takes a question number
    that no call used, next to a call that used "the same digits shifted by a power of ten", for a misread
    input (asked 0.3, called with 0.03), and so read "1% of 10,00,000" (the room rent limit of the policy)
    against a question's "10% co-payment" and "₹10 lakhs" (2026-11-30, SBI Arogya Supreme)."""
    from decimal import Decimal
    known = set().union(*(exact_numbers(t) for t in masked.values())) if masked else set()
    known |= exact_numbers(question)
    ok = set()
    # numbered as traceground names them: among the calculator's calls only ("calculate (call 2)")
    for i, c in enumerate((c for c in calls or [] if c.get("name") == CALCULATOR), 1):
        res = c.get("result") or {}
        if not isinstance(res, dict) or "error" in res:
            continue
        if all(v == PERCENT_CONSTANT or Decimal(str(v)) in known for v in res.get("inputs", [])):
            ok.add(i)
        if res.get("value") is not None:
            known.add(Decimal(str(res["value"])))
    return ok


def _call_number(f) -> int:
    """Which calculator call a traceground finding is about: "calculate (call 2)" is the second, and a plain
    "calculate" the only one."""
    for e in f.evidence or []:
        source = str(e.get("source", ""))
        m = re.fullmatch(rf"{re.escape(CALCULATOR)} \(call (\d+)\)", source)
        if m:
            return int(m.group(1))
        if source == CALCULATOR:
            return 1
    return 0


def _where_used(answer, spans, value):
    """The span of the answer's number that is the calculator's result, if the answer quotes it."""
    if value is None:
        return None
    forms = {format_indian(value), str(value)}
    if isinstance(value, int):
        forms.add(f"{value:,}")
    for a, b in spans:
        sentence = answer[a:b]
        for form in sorted(forms, key=len, reverse=True):
            m = re.search(rf"(?<![\d.,]){re.escape(form)}(?![\d]|[.,]\d)", sentence)
            if m:
                return a + m.start(), a + m.end(), sentence
    return None


_PLAN_NAMES = re.compile(r"((?:[A-Z][a-z]+)(?:(?:\s+and\s+|\s*,\s*|\s*/\s*|\s+)[A-Z][a-z]+)*)\s+[Pp]lans?\b")
_NOT = re.compile(r"\b(?:not|no|nothing)\b|n't\b", re.I)


def check_plans(answer: str, known_text: str) -> list:
    """A plan the answer names ("For the Gold and Senior Citizen plans, ...") must be named in a passage given
    or in the question (2026-11-26, fifth held-out run, x04: a Go Digit answer, a document without plans,
    limited its cumulative bonus to "the Gold and Senior Citizen plans", another insurer's plans)."""
    known = (known_text or "").lower()
    out = []
    for a, b in sentence_spans(answer):
        sentence = answer[a:b]
        for name in sorted(_plans(sentence)):
            if name not in known:
                at = sentence.lower().find(name)
                out.append(_finding("plan", "high", a + max(at, 0), a + max(at, 0) + len(name), answer, sentence,
                                    f"\"{name}\": no passage given names this plan. Name a plan only as a "
                                    "passage names it."))
    return out


def _plans(text: str) -> set:
    """The plans a text names: "the Gold and Senior Citizen plans" -> {"gold", "senior citizen"}."""
    out = set()
    for m in _PLAN_NAMES.finditer(text or ""):
        for part in re.split(r",|/|\band\b", m.group(1)):
            name = re.sub(r"^(?:the|for|on|under)\s+", "", part.strip(), flags=re.I).lower()
            if name and name not in {"the", "this", "each", "all", "your"}:
                out.add(name)
    return out


def _other_plan(f) -> bool:
    """traceground's self-contradiction for a "not given" statement about one plan, when the sentence that
    gives it is about other plans: "... does not give a pre-existing disease waiting period for the Platinum
    plan" against "For the Gold and Senior Citizen plans, ... 48 months" (2026-11-25, u3: the document's
    waiting periods apply only to Gold and Senior Citizen). Not a contradiction."""
    m = re.search(r'then gives it from them: "(.*)"(?:, which cites .*)?\.$', f.message, re.S)
    if not m:
        return False
    no = _NOT.search(f.text)
    denied = _plans(f.text[no.start():]) if no else set()
    return bool(denied) and not denied & _plans(m.group(1))


def _not_the_same(f) -> bool:
    """traceground's self-contradiction where the two sentences are not about the same thing (2026-11-26, four
    held-out runs: all six of its findings were of these kinds; none was a contradiction):
    * the sentence that "gives it" itself says the document does not give something ("... does not set out a
      separate sub-limit ..." against "... does not say ... with no sub-limit at all", p04u);
    * the "not given" part is about something other than what was given: "does not give any OTHER disease-wise
      sub-limits" after giving the cataract sub-limit (p09d), "whether other plans have ..." (p09u);
    * it names a term, in capitals or quotation marks, that the other sentence does not use: "does not mention a
      No Claim Bonus" against "It does speak of "cumulative bonus" ..." (p14u)."""
    m = re.search(r'then gives it from them: "(.*)"(?:, which cites .*)?\.$', f.message, re.S)
    if not m:
        return False
    given, text = m.group(1), f.text or ""
    if _NOT_IN_DOCUMENT.search(given) or re.search(r"\b(?:does|do|did|is|are|will)\s+not\s+apply\b|"
                                                    r"\bnot\s+applicable\b", given, re.I):
        return True     # "... so it does not apply to the Platinum plan" gives nothing (sixth run, x12)
    no = _NOT.search(text)
    denied = text[no.end():] if no else ""
    if re.search(r"\b(?:other|else|further|separate|additional)\b", denied, re.I):
        return True
    # (2026-11-27, held-out run) the sentence that "gives it" says itself that it is absent: "... it says nothing
    # about pre- or post-hospitalization care for the donor" (n23t), "... are not listed as a payable cover"
    # (n24j)
    if re.search(r"\bsays?\s+nothing\s+(?:about|on)\b|\bis\s+silent\s+(?:on|about)\b|\bmakes?\s+no\s+mention\b|"
                 r"\bnot\s+(?:listed|named|mentioned)\b", given, re.I):
        return True
    # ... or that it is a different thing: "The only daily cash benefit it has is a different one: if you are
    # the parent ... staying with your minor insured child" against "does not give a daily cash amount for
    # each day you yourself are in hospital" (2026-12-01, heldout_claude.json c12)
    if re.search(r"\b(?:is|are)\s+(?:a\s+|an\s+)?(?:different|separate)\s+(?:one|ones|benefit|benefits|cover|kind|thing)\b|"
                 r"\b(?:is|are)\s+(?:for|about)\s+(?:a\s+|an\s+)?(?:different|another|other)\b", given, re.I):
        return True
    # ... or that it is something else: "... but that is the family member's travel, not an air ambulance for
    # the patient" against "does not mention emergency air ambulance evacuation" (n22s)
    words = re.findall(r"[a-z]+", denied.lower())
    if any(re.search(rf"\bnot\s+(?:an?\s+|the\s+)?{w1}\s+{w2}\b", given, re.I) for w1, w2 in zip(words, words[1:])):
        return True
    # ... or the "not given" part names a figure the other sentence does not: "does not give any 3-year waiting
    # period" against "the waiting period is 24 months" (n03t)
    # ... or the "not given" sentence states an exclusion ("The document does not cover treatment taken abroad"),
    # and the other sentence gives that exclusion, not a cover: "Treatment taken outside India is also listed
    # among the specific exclusions" (2026-11-27, tuning run, g3)
    if re.search(r"\b(?:does|do|will)\s+not\s+(?:\w+ly\s+)?(?:cover|include|pay)\b", text, re.I) and \
            not _NOT_IN_DOCUMENT.search(text) and \
            re.search(r"\bexclu\w*|\bnot\s+(?:be\s+)?(?:covered|payable|paid|available)\b|\bonly\b", given, re.I):
        return True
    figures = re.findall(r"\d+(?:\.\d+)?", re.split(r"[;:]|\bbut\b", denied)[0])
    if any(not re.search(rf"(?<![\d.]){re.escape(x)}(?![\d])", given) for x in figures):
        return True
    terms = [t[0] or t[1] if isinstance(t, tuple) else t for t in re.findall(
        r"(\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b)|\"([^\"]+)\"", denied)]
    return bool(terms) and not any(t.lower() in given.lower() for t in terms)


def _own_clause_label(answer: str, f, passages: dict) -> bool:
    """A number that is the label of a clause cited on the same bullet line: "- 7.11. Dietary supplements ...
    [D1-p17-6]", where D1-p17-6 is clause 7.11 (2026-11-26, p13i). Clause numbers are hidden from the
    number check on purpose; this one is the cited clause's own label, not a figure."""
    label = (f.text or "").strip().rstrip(".")
    ids = _bullet_ids(answer, f.start) + [pid for a, b in sentence_spans(answer) if a <= f.start < b
                                          for pid in PASSAGE_ID.findall(answer[a:b])]
    refs = {p.get("ref") for pid in ids if isinstance(p := (passages or {}).get(pid), dict)}   # also in a sentence (fifth run, p13i)
    return bool(label) and label in refs


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("’", "'").replace("‘", "'")).strip().lower()


# a list's bullet at the start of a line ("bonus) OR\n• Single private ..."): a quotation runs over it
_LINE_BULLET = re.compile(r"(?m)^[ \t]*[•▪●◦■\uf0b7\uf0a7][ \t]*")


# a word broken at a hyphen over two lines or two passages: "on grounds of non-" | "disclosure, ..." (SBI H.A.I,
# 2026-11-30: a quotation of it, word for word, was flagged)
# National's "Pre-\nExisting Diseases" too (2026-12-03, reading_questions.json r17i)
_LINE_HYPHEN = re.compile(r"(?<=[A-Za-z])-\s*\n\s*(?=[A-Za-z])")


def _flat_q(text: str) -> str:
    return _flat(_LINE_BULLET.sub("", _LINE_HYPHEN.sub("-", text)))


def _pid_order(pid: str) -> tuple:
    m = re.search(r"p(\d+)-(\d+)$", pid)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def _clause_text(pid: str, passages: dict) -> str:
    """The text of the whole clause that passage pid is part of: every passage given with the same reference,
    in the document's order, joined. A clause split over a page ("... shall only apply" | "on ICU / ICCU room
    charges ...") is one clause to the person (2026-11-27, held-out run: n01h, n01j)."""
    p = (passages or {}).get(pid)
    ref = p.get("ref") if isinstance(p, dict) else ""
    if not ref:
        return p["text"] if isinstance(p, dict) else str(p or "")
    doc = pid.split("-")[0]                     # "D1": clause C.1 of another document is another clause
    same = sorted((q for q, x in passages.items() if isinstance(x, dict) and x.get("ref") == ref
                   and q.split("-")[0] == doc), key=_pid_order)
    return "\n".join(passages[q]["text"] for q in same)


def _quote_in_cited(answer: str, f, texts: dict, passages: dict | None = None, question: str = "") -> bool:
    """A quotation that is, word for word, in a passage cited in its sentence. traceground compares quotes with
    the clause-masked passages, so a quote that copies a clause number ("All day care treatments as per
    definition in Clause II.A.8 are covered") is never found there (2026-11-26, p04u). Unmasked, exactly.
    Also (2026-11-27, held-out run): over a list's bullets (n04b); anywhere in the clause the cited passage is
    part of (n01h, n01j); in the cited passage's headings ("List I - Items for which coverage is not available
    in the policy", n08s); and the person's own words in a sentence that says the document does not use them
    ('The document does not use the name "Non-Medical Expenses (Consumables) rider"', n08t)."""
    q = _flat_q(f.text or "").strip(" ,;:.")     # "... are covered," (2026-11-26, third run, p04u)
    if len(q) < 3:
        return False
    passages = passages or {}
    parts = [x.strip(" ,;:") for x in re.split(r"\.\.\.|…", q)]
    if len(parts) > 1:
        # a quotation with words left out ("The Company shall indemnify the Medical Expenses ... incurred for
        # expenses related to ... as per Section 4.2.f.iii", 2026-12-03, National, on the Space): its parts, in
        # order, word for word; the clause number in it hides it from traceground's masked comparison
        if any(len(x) < 3 for x in parts):
            return False
        def found(text):                                      # noqa: E306
            at, flat = 0, _flat_q(text)
            for x in parts:
                k = flat.find(x, at)
                if k < 0:
                    return False
                at = k + len(x)
            return True
        return any(found(texts[pid]) or found(_clause_text(pid, passages))
                   for a, b in sentence_spans(answer) if a <= f.start < b
                   for pid in ([pid for pid in PASSAGE_ID.findall(answer[a:b]) if pid in texts] or
                               [pid for pid in _bullet_ids(answer, f.start) if pid in texts]))
    for a, b in sentence_spans(answer):
        if a <= f.start < b:
            sentence = answer[a:b]
            ids = [pid for pid in PASSAGE_ID.findall(sentence) if pid in texts] or \
                [pid for pid in _bullet_ids(answer, f.start) if pid in texts]
            if any(q in _flat_q(texts[pid]) for pid in ids):
                return True
            if any(q in _flat_q(_clause_text(pid, passages)) for pid in ids):
                return True
            if any(q in _flat_q(str((passages.get(pid) or {}).get("heads", ""))) for pid in ids
                   if isinstance(passages.get(pid), dict)):
                return True
            no = _NOT_IN_DOCUMENT.search(sentence)
            if no and no.start() < f.start - a and q in _flat(question):
                return True
            # the cells of a table, in order, joined with "|": its rows are on separate lines in the passage,
            # so "Cataract | Piles, ... | Benign Prostatic Hypertrophy" spans rows (2026-11-26, fifth run, p02u)
            cells = _letters(q)
            return len(cells) >= 12 and any(" | " in texts[pid] and cells in _letters(texts[pid]) for pid in ids)
    return False


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _date_results(calls) -> list:
    """The successful calls of the date tool, with their result."""
    return [c for c in calls or [] if c.get("name") == DATE_TOOL and isinstance(c.get("result"), dict)
            and "error" not in c["result"]]


def _check_dates(answer, spans, texts, question, calls, stats):
    """Every date in the answer: the person's (the question), one of the cited passages', or a result of
    the date tool."""
    out = []
    asked = {d.value for d in dates.find_dates(question)}
    tool = {dates.parse_date(str(c["result"].get(k, ""))) for c in _date_results(calls)
            for k in ("start", "ends_on", "first_day_after", "on")} - {None}
    for a, b in spans:
        sentence = answer[a:b]
        _cited, scope = _scope(sentence, texts)
        known = asked | tool | {d.value for pid in scope for d in dates.find_dates(texts[pid])}
        for d in dates.find_dates(sentence):
            stats["dates_checked"] += 1
            if d.value in known:
                continue
            stats["dates_unsupported"] += 1
            out.append(_finding(
                "date", "high", a + d.start, a + d.end, answer, sentence,
                f"\"{d.text}\" is not the person's date, a date in the cited passages or a result of "
                f"{DATE_TOOL}. Never work out a date yourself: call {DATE_TOOL} with the person's date and "
                f"the period as the passage gives it, and give the date it returns."))
    return out


def _check_date_inputs(answer, spans, texts, question, calls, stats):
    """The date tool's start date must be the person's date (in the question) and its period one that the
    passages give (24 months = 2 years; days are never compared with months)."""
    out = []
    asked = {d.value for d in dates.find_dates(question)}
    given = [d for t in list(texts.values()) + [question] for d in units.find_durations(t)]
    for i, c in enumerate(_date_results(calls)):
        args, res = c.get("args") or {}, c["result"]
        problems = []
        start = dates.parse_date(str(args.get("start_date", "")))
        stats["date_inputs_checked"] += 2
        if start not in asked:
            problems.append(f"the start date {args.get('start_date')!r} is not a date the person gave")
        period = units.find_durations(res.get("period", ""))
        if not period or not any(units.equivalent(period[0], g) for g in given):
            problems.append(f"the period {res.get('period')!r} is not a period of the document or the question")
        if not problems:
            continue
        stats["date_inputs_unsupported"] += len(problems)
        where = next(((a + d.start, a + d.end, answer[a:b]) for a, b in spans
                      for d in dates.find_dates(answer[a:b]) if d.value == dates.parse_date(res.get("ends_on", ""))),
                     (0, 0, ""))
        out.append(_finding(
            "date-input", "high", where[0], where[1], answer, where[2],
            f"{DATE_TOOL} was called with inputs the person or the document did not give: {'; '.join(problems)}. "
            "Call it with the person's own date and the period exactly as the passage gives it.",
            [{"source": f"call {i + 1}", "value": "", "context": res.get("working", "")}]))
    return out


def check(answer: str, passages: dict, question: str = "", calls=None) -> Result:
    """traceground's check of `answer`, plus this project's four checks (see the module docstring)."""
    texts = _texts(passages)
    clauses = _clauses(passages)
    masked = {pid: mask_clause_numbers(t, clauses.get(pid, "")) for pid, t in texts.items()}
    question = question or ""
    calls = list(calls or [])
    base = check_answer(answer, sources=masked, question=question, trace=calls or None)
    spans = sentence_spans(answer)
    stats = dict(base.stats)
    stats.update({"amounts_checked": 0, "amounts_unsupported": 0, "durations_checked": 0, "durations_converted": 0, "durations_unsupported": 0,
                  "numbers_not_in_cited": 0, "clauses_checked": 0, "clauses_unsupported": 0,
                  "calculator_inputs_checked": 0, "calculator_inputs_unsupported": 0,
                  "dates_checked": 0, "dates_unsupported": 0, "date_inputs_checked": 0, "date_inputs_unsupported": 0})
    extra, handled = [], []
    # a date is checked whole by _check_dates: the numbers inside it ("2027") are not checked again
    date_spans = [(d.start, d.end) for d in dates.find_dates(answer)]
    handled += date_spans
    replaced = _check_durations(answer, spans, texts, question, base, extra, stats, handled)
    replaced += [f for f in base.findings if f.check == "number" and any(_overlaps(f, a, b) for a, b in date_spans)]
    replaced += [f for f in base.findings if f.check == "self-contradiction" and (_other_plan(f) or _not_the_same(f))]
    replaced += [f for f in base.findings if f.check == "number" and _own_clause_label(answer, f, passages)]
    replaced += [f for f in base.findings if f.check == "quote" and _quote_in_cited(answer, f, texts, passages, question)]
    ok_calls = _calculator_calls_supported(calls, masked, question)
    replaced += [f for f in base.findings if f.check == "argument" and _call_number(f) in ok_calls]
    extra = [f for f in extra if not (f.check == "number-not-in-cited" and _own_clause_label(answer, f, passages))]
    findings = [f for f in base.findings if not any(f is r for r in replaced)] + extra
    new, replaced_amounts = _check_amounts(answer, spans, texts, question, calls, findings, stats, handled)
    findings = [f for f in findings if not any(f is r for r in replaced_amounts)] + new
    # the cited clause's own number in a label it is the start of: "under 4.2.f.i" citing clause 4.2 (2026-12-03,
    # National, reading_questions.json r17i)
    findings += [f for f in _check_cited_numbers(answer, spans, masked, question, calls, findings, stats, handled)
                 if not _own_clause_label(answer, f, passages)]
    findings += _check_clauses(answer, spans, texts, clauses, _clauses(passages, "ref"), question, stats, passages)
    findings += _check_calculator_inputs(answer, spans, masked, question, calls, stats)
    findings += _check_dates(answer, spans, texts, question, calls, stats)
    findings += _check_date_inputs(answer, spans, texts, question, calls, stats)
    findings.sort(key=lambda f: (f.start, f.check))
    if replaced:
        stats["numbers_unsupported"] = max(0, stats.get("numbers_unsupported", 0) - len(replaced))
    high = sum(f.severity == "high" for f in findings)
    low = len(findings) - high
    verdict = "problems" if high else ("unsure" if base.verdict == "unsure" else "ok")
    return Result(verdict=verdict, findings=findings, summary=_summary(verdict, high, low, stats, question),
                  stats=stats)


def _n(k: int, one: str, many: str = "") -> str:
    return f"{k} {one if k == 1 else (many or one + 's')}"


def _summary(verdict: str, high: int, low: int, stats: dict, question: str) -> str:
    """How many problems, then what was checked against what (Result.to_text puts OK / PROBLEMS in
    front). The counts of the checks are listed separately: a number can be checked by more than one."""
    checked = [(stats.get("numbers_checked", 0), "number"), (stats.get("quotes_checked", 0), "quote"),
               (stats["durations_checked"], "duration"), (stats["clauses_checked"], "clause number"),
               (stats["amounts_checked"], "amount of money", "amounts of money"),
               (stats["calculator_inputs_checked"], "calculator input"),
               (stats.get("dates_checked", 0), "date")]
    what = ", ".join(_n(*c) for c in checked if c[0])
    against = [_n(stats.get("sources", 0), "passage")]
    if stats.get("tool_calls"):
        against.append(_n(stats["tool_calls"], "tool call"))
    if question:
        against.append("the question")
    against_txt = ", ".join(against[:-1]) + (" and " if len(against) > 1 else "") + against[-1]
    if not what:
        return "Nothing to check: no numbers, quotes, durations, clause numbers, amounts of money or dates."
    head = (_n(high, "problem") if high else "no problems") + (f" and {_n(low, 'note')}" if low else "")
    return f"{head}. Checked {what} against {against_txt}."


# ---------------------------------------------------------------- the form of an answer

CONDITIONS_HEAD = "Conditions and exclusions found:"
# the line under it when none applies; it was "None found in the document.", which says more than the app knows:
# it reads only the clauses found for the question (2026-11-30: under SBI's portability clause, whose own
# conditions are the 30 to 60 days before renewal and cover without lapses)
NONE_FOUND = "None found in the clauses searched for this question."
PASSAGE_ID = re.compile(r"\bD\d+-p\d+-\d+\b")
_BRACKETS = re.compile(r"\[([^\[\]]{1,200})\]")
# a sentence that says the document does not give something needs no citation; "does not cover" does
# (it states an exclusion), so it is not in the list
_NOT_IN_DOCUMENT = re.compile(r"\b(?:document|policy|wording|passages?|it)\b[^.\n]{0,40}\b(?:does|do|did)\s+not\s+"
                              r"(?:say|mention|state|specify|give|answer|explain|contain|define|list|show|use|name|reconcile|resolve|"
                              r"set\s+out)\b|"
                              r"\bnot\s+(?:in|given in|stated in|mentioned in)\s+(?:this|the|your)\s+(?:document|policy|wording)\b|"
                              r"^\W*none found\b", re.I)
# the person's own details are in their policy schedule, not in the wording: "the document does not give
# your sum insured" is no reason to search again (2026-11-24: two needless repairs, g1 and u5)
_PERSONAL = re.compile(r"\b(?:your|actual|the person's)\s+(?:own\s+)?(?:sum insured|plan|premium|policy schedule|"
                       r"schedule|policy number|age|date of birth|start date)\b|\bwhich plan you\b|"
                       r"\bplan you (?:hold|have|bought)\b", re.I)
# a sentence that asks the person for a detail needs no citation
_ASKS_PERSON = re.compile(r"^\W*if you (?:tell|give|share|send|let)\b|\?\s*$", re.I)
# the person never sees "passages": the answer speaks of the document
_PASSAGES_WORD = re.compile(r"\bpassages?\s+(?:given|provided|shown|here|above|you|I|we)\b|\b(?:these|the) passages\b|"
                            r"\bset of passages\b|\bno passages?\b", re.I)
# ... and of "the insurer", never "we" or "us" (the wordings say "accepted by us": 2026-11-24, u3)
_WE_WORD = re.compile(r"\b(?:we|us|our|ours)\b", re.I)
_QUOTED = re.compile(r"\"[^\"]*\"|“[^”]*”")


def _copied(core: str, ids, texts) -> bool:
    """Is this bullet, without its citation, word for word in a passage it cites?"""
    if not core.lstrip().startswith(("-", "*", "•")) or not texts:
        return False
    body = _flat(_BRACKETS.sub("", core).lstrip("-*• ")).strip(" .;:,")
    return len(body) >= 20 and any(body in _flat(texts.get(pid, "")) for pid in ids)


def _unquoted(sentence: str) -> str:
    """The sentence with its quotations blanked out, same length (so positions still point into it)."""
    return _QUOTED.sub(lambda m: " " * len(m.group(0)), sentence)
# the model's notes to itself (2026-11-26, x06: a repair wrote "Let me reconsider which passages apply...",
# "Rule 5 says ..." for 26,000 characters, and the person would have read it)
_REASONING = re.compile(r"\blet me\b|\bi need to\b|\bi should\b|\brule \d+\b|\brules? (?:says?|requires?)\b|"
                        r"\bhmm\b|\bflagged\b|\bthe user\b", re.I)
# advice the app must not give (handoff, section 14): what to do, or how a claim will end
# ("you must inform the insurer within 24 hours" restates a condition of the policy: not advice)
_ADVICE = re.compile(r"\byou\s+(?:should|ought to)\b|\bI\s+(?:would\s+)?"
                     r"(?:recommend|advise|suggest)\b|\bmy\s+advice\b|\b(?:will|would)\s+(?:definitely|certainly|surely)\b|"
                     r"\b(?:claim|it)\s+will\s+be\s+(?:paid|approved|accepted|settled|rejected)\b|\bguarantee[ds]?\b|"
                     r"\bsue\b|\btake\s+(?:them|the\s+(?:insurer|company))\s+to\s+court\b|"
                     # "sign" said to the person, not a step of the document's procedure ("the insured person has
                     # to verify and sign the discharge papers", 2026-11-26, p11d and p11u)
                     r"(?:^\W*|\byou\s+(?:should|must|need\s+to|can)\s+|\bplease\s+|\bdo\s+not\s+|\bdon't\s+)"
                     r"sign\s+(?:it|this|the)\b|"
                     # a verdict on cover from a date (2026-11-24, w1: "so coverage for diabetes will begin after
                     # that date"): the date tool says when a waiting period ends, not that cover begins
                     r"\b(?:cover(?:age)?|it)\b[^.\n]{0,60}?\bwill\s+(?:begin|start|be\s+available)\b|"
                     r"\bwill\s+(?:be|become)\s+covered\s+(?:from|after|on)\b",
                     re.I)
# how much will be paid (2026-11-30, SBI Arogya Supreme, "will the policy cover 100% of a 4 lakh bill?": "the
# insurer would pay the full amount, subject only to the overall 10 lakh limit", though the clause cited limits
# room rent and pays the rest in proportion): the app explains the clauses and never says what a claim will get
_PAYS_IN_FULL = re.compile(r"\b(?:paid|pay|pays|covered|covers|reimbursed)\s+(?:in\s+full|fully|entirely|completely)\b|"
                           r"\b(?:fully|entirely|completely)\s+(?:covered|paid|payable|reimbursed)\b|"
                           r"\bthe\s+(?:full|entire|whole)\s+(?:amount|bill|cost|claim|expenses?)\b|"
                           r"\bsubject\s+only\s+to\b|"
                           r"\b100\s*%\s+of\s+(?:the|your|a|an)\b[^.\n]{0,30}?\b(?:bill|cost|expenses?|claim)\b", re.I)
# a way of joining limits that the clause does not use (2026-11-30, SBI: room rent "1% of base Sum Insured OR
# Single private Air-Conditioned room OR At actuals" was explained as "whichever is less")
_WHICHEVER = re.compile(r"\bwhichever\s+(?:is\s+)?(?:less|lower|lowest|least|higher|highest|more|greater|"
                        r"earlier|later)\b|"
                        # the same in other words: "room rent is limited to the lowest of three things: 1% of
                        # the base Sum Insured, or a single private air-conditioned room, or actual costs"
                        # (2026-11-30, SBI, a later answer)
                        r"\bthe\s+(?:lower|lowest|less|lesser|least|smaller|smallest|higher|highest|greater|"
                        r"greatest|earlier|earliest|later)\s+of\b", re.I)          # not "the highest grade of room"
_COVER_QUESTION = re.compile(r"\b(?:cover\w*|pay\w*|paid|claim\w*|reimburs\w*|includ\w*|eligib\w*|limit\w*|"
                             r"how\s+much|exclu\w*|waiting|sub-?limit\w*|co-?pay\w*|refund\w*|get\s+back)\b", re.I)


def is_cover_question(question: str) -> bool:
    """Does the question ask whether something is covered or paid, or how much? Then the answer must have
    the part "Conditions and exclusions found:", so that a "yes" never hides a waiting period."""
    return bool(_COVER_QUESTION.search(question or ""))


def check_form(answer: str, given, known=(), question: str = "", texts: dict | None = None) -> list:
    """The form of an answer, as findings (severity "high"):
    * every sentence cites a passage, except one that says the document does not give something, and the
      heading of the conditions part;
    * every citation is a passage given to the model ("not given": a passage of the document it was not
      shown; "no such passage": an id that does not exist); a bracket that is not in the form [D1-p6-7];
    * no advice ("you should", "your claim will be paid", "sue");
    * an answer to a question about cover has the part "Conditions and exclusions found:"."""
    given, known = set(given), set(known) | set(given)
    out = []
    for a, b in sentence_spans(answer):
        sentence = answer[a:b]
        core = sentence.strip()
        if not core or _is_head(core):
            continue
        ids = []
        inside = [(m.start(), m.end()) for m in _BRACKETS.finditer(sentence)]
        for m in PASSAGE_ID.finditer(sentence):
            if not any(x <= m.start() < y for x, y in inside):
                out.append(_finding("citation-form", "high", a + m.start(), a + m.end(), answer, sentence,
                                    f"\"{m.group(0)}\" is a passage id outside square brackets: the person would "
                                    "see it as it is. Cite it as [D1-p6-7] at the end of the sentence."))
        for m in _BRACKETS.finditer(sentence):
            if sentence[m.end():m.end() + 1] == "(":
                continue                                   # a Markdown link [text](url)
            found = PASSAGE_ID.findall(m.group(1))
            if not found:
                if re.search(r"[A-Za-z0-9]", m.group(1)):     # "[calculate]", "[Clause 4.3]" (2026-11-24, u1)
                    out.append(_finding("citation-form", "high", a + m.start(), a + m.end(), answer, sentence,
                                        f"\"{m.group(0)}\" is not a citation in the form [D1-p6-7]; cite the "
                                        "passage ids exactly as given."))
                continue
            ids += found
            for pid in found:
                if pid in given:
                    continue
                at = a + m.start() + m.group(0).find(pid)
                why = ("a passage of the document that was not among the passages given for this question"
                       if pid in known else "no such passage")
                out.append(_finding("citation", "high", at, at + len(pid), answer, sentence,
                                    f"[{pid}] is {why}; cite only the passages given."))
        if not re.match(r"\W*none found\b", core, re.I):
            w = _PASSAGES_WORD.search(_unquoted(sentence))   # 2026-11-26, p08u: "in the passages I have"
            if w:
                out.append(_finding("passages-word", "high", a + w.start(), a + w.end(), answer, sentence,
                                    f"\"{w.group(0)}\": the person never sees passages; speak of \"the document\"."))
            w = _WE_WORD.search(_unquoted(_BRACKETS.sub(lambda m: " " * len(m.group(0)), sentence)))
            # the bullet's citation can be at the end of its last sentence (2026-11-27, held-out run, n15s)
            if w and _copied(core, ids or _bullet_ids(answer, a + len(sentence) - len(sentence.lstrip())), texts):
                w = None                                  # (2026-11-26, fifth run, p14d)
            if w:                                          # a quotation keeps "us"
                at = a + w.start()
                out.append(_finding("wording", "high", at, at + len(w.group(0)), answer, sentence,
                                    f"\"{w.group(0)}\": the answer speaks of \"the insurer\", never \"we\" or \"us\" "
                                    "(even where the document does)."))
        r = _REASONING.search(sentence)
        if r:
            out.append(_finding("reasoning", "high", a + r.start(), a + r.end(), answer, sentence,
                                f"\"{r.group(0)}\": this is a note to yourself, not part of the answer. Write only "
                                "the answer for the person, as the rules say; never your reasoning or the rules."))
        if not ids and not _NOT_IN_DOCUMENT.search(core) and not _ASKS_PERSON.search(core) \
                and re.search(r"[A-Za-z]{3}", core) and not _bullet_ids(answer, a + len(sentence) - len(sentence.lstrip())) \
                and not _leads_cited_list(answer, b, core):
            out.append(_finding("uncited", "high", a, b, answer, sentence,
                                "This sentence cites no passage. Every statement must end with the id of the "
                                "passage it comes from, or say that the document does not give it."))
        m = _ADVICE.search(sentence)
        if m and _restates(sentence, m, ids or _bullet_ids(answer, a + len(sentence) - len(sentence.lstrip())), texts or {}):
            m = None
        if m:
            out.append(_finding("advice", "high", a + m.start(), a + m.end(), answer, sentence,
                                f"\"{m.group(0).strip()}\" gives advice or predicts an outcome; explain what "
                                "the document says instead."))
        cited = ids or _bullet_ids(answer, a + len(sentence) - len(sentence.lstrip()))
        m = _PAYS_IN_FULL.search(_unquoted(sentence))
        if m and _restates(sentence, m, cited, texts or {}):
            m = None
        if m:
            out.append(_finding("payment", "high", a + m.start(), a + m.end(), answer, sentence,
                                f"\"{m.group(0).strip()}\" says how much will be paid; the app never says what a "
                                "claim will get. Say what the clauses provide and the limits they set (sub-limits, "
                                "room rent, co-payment, deductible) instead."))
        m = _WHICHEVER.search(_unquoted(sentence))
        if m and texts is not None and not any(_WHICHEVER.search(_flat_q(texts.get(pid, ""))) for pid in cited):
            out.append(_finding("whichever", "high", a + m.start(), a + m.end(), answer, sentence,
                                f"\"{m.group(0)}\" is not in the clauses cited: say how the clause itself joins "
                                "the limits (\"or\", \"and\", \"as specified in the Policy Schedule\")."))
    if is_cover_question(question) and CONDITIONS_HEAD.lower() not in answer.lower() \
            and not _only_not_in_document(answer):
        out.append(_finding("conditions-part", "high", 0, 0, answer, "",
                            f"The question is about cover or payment, and the answer has no part "
                            f"\"{CONDITIONS_HEAD}\" listing the waiting periods, exclusions, sub-limits and "
                            f"co-payments in the passages (\"- {NONE_FOUND}\" if none)."))
    return out


def _restates(sentence: str, m, ids, texts) -> bool:
    """An advice-like phrase that is not the answer's own: the cited passage's own words ("During such Grace
    Period, coverage will be available ...", 2026-11-27, held-out run: n18b, n18h, n18j), or what the sentence
    says the document does not say ("does not state that renewal is guaranteed for life", n20s)."""
    no = _NOT_IN_DOCUMENT.search(sentence)
    if no and no.end() <= m.start():
        return True
    # the phrase with the words after it, so that "so coverage will be available for your claim" is still the
    # answer's own verdict though the passage says "coverage will be available from the due date"
    after = re.match(r"(?:\W+\w+){0,3}", sentence[m.end():]).group(0)
    words = _flat(_BRACKETS.sub("", m.group(0) + after)).strip(" .,;:")
    return len(words.split()) >= 3 and any(words in _flat_q(texts.get(pid, "")) for pid in ids)


def _is_head(core: str) -> bool:
    """The line "Conditions and exclusions found:", also as "**Conditions and exclusions found:**" (2026-11-26,
    third run, p11d: the backup model wrote it in bold, and it was flagged as a sentence that cites nothing)."""
    return core.lstrip("*_# ").lower().startswith(CONDITIONS_HEAD.lower().rstrip(":"))


def _only_not_in_document(answer: str) -> bool:
    """An answer that only says the document does not give it needs no conditions part."""
    spans = [(a, b) for a, b in sentence_spans(answer)
             if not _is_head(answer[a:b].strip())]
    return bool(spans) and all(_NOT_IN_DOCUMENT.search(answer[a:b]) for a, b in spans)


def says_not_in_document(answer: str, personal: bool = False) -> bool:
    """Does a sentence of the answer say that the document does not give something (but for "- None found
    ..." in the conditions part, NONE_FOUND)? A sentence about the person's own details ("your sum
    insured") counts only with personal=True: the check does not ask for a search for those, but the
    scorer counts them (2026-11-26: x10, p01d and p01i said it and were scored as not saying it)."""
    return any(_NOT_IN_DOCUMENT.search(answer[a:b]) and not re.match(r"\W*none found", answer[a:b].strip(), re.I)
               and (personal or not _PERSONAL.search(answer[a:b])) for a, b in sentence_spans(answer))


# ---------------------------------------------------------------- named benefits and conditions (a note)

# words that name a benefit, a treatment or a condition of the cover; normalised text (lower case, no
# hyphens, "-ization" for "-isation"). Generic words ("waiting period", "exclusion", "sum insured") are not
# here: a passage can state them in other words.
_TERMS = [
    ("in-patient", r"\bin ?patient"), ("out-patient", r"\bout ?patient|\bopd\b"), ("day care", r"\bday ?care"),
    ("domiciliary", r"\bdomiciliary"), ("AYUSH", r"\bayush\b"), ("Ayurveda", r"\bayurved"),
    ("homoeopathy", r"\bhom(?:o)?eopath"), ("pre-hospitalisation", r"\bpre ?hospitalization"),
    ("post-hospitalisation", r"\bpost ?hospitalization"), ("ambulance", r"\bambulance"),
    ("maternity", r"\bmaternity|\bchild ?birth|\bnew ?born"), ("organ donor", r"\borgan donor"),
    ("room rent", r"\broom rent"), ("ICU", r"\bicu\b|\bintensive care"), ("cataract", r"\bcataract"),
    ("co-payment", r"\bco ?pay"), ("deductible", r"\bdeductible"), ("cumulative bonus", r"\bcumulative bonus"),
    ("no claim bonus", r"\bno ?claim bonus"), ("loyalty bonus", r"\bloyalty bonus"),
    ("health check-up", r"\bhealth check ?ups?\b"), ("modern treatment", r"\bmodern treatment"),
    ("dental", r"\bdental"), ("pre-existing", r"\bpre ?existing"), ("restoration", r"\brestoration|\brecharge of"),
    ("moratorium", r"\bmoratorium"), ("portability", r"\bportability"), ("migration", r"\bmigration"),
    ("sub-limit", r"\bsub ?limit"), ("grace period", r"\bgrace period"), ("free look", r"\bfree ?look"),
    ("cashless", r"\bcashless"), ("network hospital", r"\bnetwork (?:provider|hospital)"),
    ("hospital cash", r"\bdaily cash|\bhospital cash"), ("vaccination", r"\bvaccinat"),
    ("mental illness", r"\bmental (?:illness|health)"), ("obesity", r"\bbariatric|\bobesity"),
    ("dialysis", r"\bdialysis"), ("chemotherapy", r"\bchemotherapy"), ("robotic surgery", r"\brobotic"),
    ("critical illness", r"\bcritical illness"), ("spectacles", r"\bspectacles|\bcontact lens|\bhearing aid"),
]
_TERM_RES = [(name, re.compile(rx)) for name, rx in _TERMS]


def _norm_terms(text: str) -> str:
    t = (text or "").lower().replace("\u2011", "-").replace("\u2010", "-")
    t = re.sub(r"-", " ", t)
    t = t.replace("isation", "ization").replace("ised", "ized")
    return re.sub(r"\s+", " ", t)


def check_terms(answer: str, passages: dict, question: str = "") -> list:
    """Notes (severity "low"): a named benefit or condition in a sentence that is not in any passage the
    sentence cites (passages: {id: text, with its headings}) nor in the question. A sentence that cites
    nothing is left to check_form."""
    texts = {pid: _norm_terms(t) for pid, t in _texts(passages).items()}
    q = _norm_terms(question)
    out = []
    for a, b in sentence_spans(answer):
        sentence = answer[a:b]
        cited = [pid for pid in PASSAGE_ID.findall(sentence) if pid in texts]
        if not cited:
            continue
        plain = _norm_terms(_BRACKETS.sub(" ", sentence))
        for name, rx in _TERM_RES:
            if rx.search(plain) and not rx.search(q) and not any(rx.search(texts[pid]) for pid in cited):
                out.append(_finding(
                    "term", "low", a, b, answer, sentence,
                    f"\"{name}\" is not in the cited passage{'s' if len(cited) > 1 else ''} ({', '.join(cited)}): "
                    "the sentence may say more than they do."))
    return out


# words of a question that say nothing about its topic: they are in almost every passage, or in none
_TOPIC_STOP = set("""
about above after again also amount amounts another answer before being below between both cannot claim claims cost
costs could cover covered covers covering days does document each either every expense expenses from have having
hospital hospitals hospitalisation hospitalization insurance insured into just like many more most much must need
needs other paid part pays payable paying policy premium same should since some such than that their them then there
these they this those through treatment treatments under until very want were what when where whether which while who
whom will with within without would year years your yours yourself taken taking given giving getting received
receive available apply applies applied happen happens means mention mentioned haven doesn didn wasn
aren weren""".split())


def _topic_words(text: str) -> set:
    """The stems (lower case, no plural or possessive "s") of a text's words of five letters or more that are not in
    _TOPIC_STOP."""
    words = re.findall(r"[a-z]{4,}", _norm_terms(text).replace("’", "'"))
    out = set()
    for w in words:
        if w in _TOPIC_STOP:
            continue
        stem = re.sub(r"(?:'s|s)$", "", w)
        # "bonus" stays "bonus": cut to "bonu" it was too short and dropped, and a sentence on the cumulative
        # bonus citing the clause that defines it was flagged as citing something else (2026-12-02, an uploaded
        # National Insurance wording)
        w = stem if len(stem) >= 5 else w
        if len(w) >= 5 and w not in _TOPIC_STOP:
            out.add(w)
    return out


def check_topic(answer: str, passages: dict, question: str = "", clauses: dict = None) -> list:
    """A sentence that cites passages about something else: it names a topic of the question (a word of the
    question), none of the passages it cites names any topic of the question, and another passage given
    names it, and only one or two do (a specific word, not one of many passages). "The donor's costs are payable
    only when the claim is admissible under section B1 [the ambulance cover]" passed every check (2026-12-01,
    heldout_claude.json c09): the condition is the organ donor clause's. passages: {id: text, with its
    headings}. clauses: {id: the clause it is part of}; the passages of one clause count as one, as the app
    shows them: National's 4.2 is two passages, its "e. Hernia" in the second, and a sentence on hernia that
    cited the first was flagged (2026-12-03, reading_questions.json r18i)."""
    topics = _topic_words(question)
    if not topics:
        return []
    words = {pid: _topic_words(t) for pid, t in _texts(passages).items()}
    own = dict(words)
    clauses = {pid: c for pid, c in (clauses or {}).items() if c and pid in words}
    for pid, c in clauses.items():
        words[pid] = set().union(*(own[q] for q, d in clauses.items() if d == c))
    out = []
    for a, b in sentence_spans(answer):
        sentence = answer[a:b]
        cited = [pid for pid in dict.fromkeys(PASSAGE_ID.findall(sentence)) if pid in words]
        if not cited or any(words[pid] & topics for pid in cited):
            continue
        named = sorted(_topic_words(_BRACKETS.sub(" ", sentence)) & topics)
        for w in named:
            others = [pid for pid in own if pid not in cited and w in own[pid]]
            if 1 <= len(others) <= 2:
                out.append(_finding(
                    "topic", "high", a, b, answer, sentence,
                    f"The sentence is about \"{w}\", which the cited passage{'s' if len(cited) > 1 else ''} "
                    f"({', '.join(cited)}) do{'' if len(cited) > 1 else 'es'} not mention; {', '.join(others[:3])} "
                    f"do{'' if len(others) > 1 else 'es'}: cite the passage the statement comes from."))
                break
    return out
