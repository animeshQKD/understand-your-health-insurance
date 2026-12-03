"""
app.py - the web app (Gradio): upload a health insurance policy (PDF), ask a question about it, and get
an answer in which every sentence cites the clause it comes from, with the clause's full text beside it.

    python app.py            -> http://127.0.0.1:7860

Choose: a policy wording listed in documents.json whose PDF is in documents/ (catalogue.py): type of
policy, insurer, product with its UIN. It is read once when the app starts and copied for each visitor.

Upload: the PDF is read into passages, one per clause or table (reader.py), and indexed for search
(search.py). The file itself is deleted as soon as it is read: only the passages stay, in this browser
tab's memory (session.py), until "Remove my documents", 2 hours without a question, or the end of the app.
The same file twice is refused.

Ask: with more than one document loaded, "Ask about" chooses one, or each of them: the question is then
answered for each document separately (one agent run each, answers under the documents' names), so that
no answer mixes two policies. "Covered continuously since" (optional): the date the person's waiting
periods count from, for the date tool (dates.py); it goes to the model with the question, and is kept
nowhere.

Ask: the agent (agent.py) finds the clauses, the language model (llm.py: the chain in .env) writes the
answer, and the checks (checks.py) verify every number, amount, period, clause number and citation. A
sentence that fails is shown with a warning, never changed.

Language: English, Hindi, Bengali, Marathi or Telugu (translate.py). In another language than English, the
question is translated into English, the answer is made and checked in English as before, and the checked
answer is translated sentence by sentence; the English question is shown above the answer. The warnings, the
line under the answer and the labels of the question's part of the page are written once in each language
(ui_text.json), never by a model. The clauses cited stay as the document writes them.

Limits: MAX_PDF_MB, MAX_PDF_PAGES, MAX_DOCUMENTS_PER_SESSION, MAX_QUESTION_CHARS and the questions per
hour (session.py). Nothing is logged but errors, without the document or the question.
"""
import datetime
import hashlib
import html
import logging
import os
import shutil
import threading
import time
import uuid

# no usage statistics: Gradio's (sent to api.gradio.app and huggingface.co) and huggingface_hub's are off.
# Set before Gradio is imported; Gradio also reads GRADIO_ANALYTICS_ENABLED again at launch.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import gradio as gr  # noqa: E402

import agent  # noqa: E402
import catalogue  # noqa: E402
import checks  # noqa: E402
import dates  # noqa: E402
import llm  # noqa: E402
import ocr  # noqa: E402
import reader  # noqa: E402
import search  # noqa: E402
import session  # noqa: E402
import translate  # noqa: E402
import ui_text  # noqa: E402

log = logging.getLogger("app")
MAX_PDF_MB = float(os.getenv("MAX_PDF_MB", "20"))
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "80"))
MAX_OCR_PAGES = int(os.getenv("MAX_OCR_PAGES", str(MAX_PDF_PAGES)))   # a scanned page takes about 5 s
MAX_QUESTION = int(os.getenv("MAX_QUESTION_CHARS", "500"))
RELOAD = "Your session has not started yet. Please reload the page."
NO_DOCUMENT = "_No document loaded yet._"
SAMPLES_DIR = catalogue.FOLDER     # the listed public wordings (documents.json, fetch_documents.py)
LIST = catalogue.LIST
TITLE = "Understand Your Health Insurance"

_EMB = {"obj": None, "error": None, "tried": False}
_EMB_LOCK = threading.Lock()       # the app's start (catalogue.warm) and a first visitor may ask together
_LLM = {"obj": None}
_TRANSLATOR = {"obj": None}


# ---------------------------------------------------------------- shared models (one per process)

def embeddings():
    """The embedding model, loaded once; None (search by words only) if it cannot be loaded."""
    with _EMB_LOCK:
        return _embeddings()


def _embeddings():
    if not _EMB["tried"]:
        _EMB["tried"] = True
        if os.getenv("EMBEDDINGS", "fastembed").strip().lower() in ("none", "off", "bm25"):
            _EMB["error"] = "switched off (EMBEDDINGS=none)"
        else:
            try:
                e = search.FastEmbedEmbeddings()
                e.embed_query("test")
                _EMB["obj"] = e
            except Exception as e:  # noqa: BLE001 - search by words still works
                log.error("embedding model not available: %s", type(e).__name__)
                _EMB["error"] = f"the embedding model could not be loaded ({type(e).__name__})"
    return _EMB["obj"]


def language_model():
    if _LLM["obj"] is None:
        _LLM["obj"] = llm.get_llm(agent.tools())
    return _LLM["obj"]


def translator():
    """The model chain for translations (translate.translator: no tools, room for a long reply)."""
    if _TRANSLATOR["obj"] is None:
        _TRANSLATOR["obj"] = translate.translator()
    return _TRANSLATOR["obj"]


def new_session_id() -> str:
    return uuid.uuid4().hex


def _drop_quietly(sid):
    try:
        if sid:
            session.drop(sid)
    except Exception:  # noqa: BLE001 - cleanup must never raise into Gradio
        pass


# ---------------------------------------------------------------- documents

def _pdf_problem(path: str) -> str:
    """Why this file cannot be read, or ''."""
    import pymupdf
    if not path or not os.path.isfile(path):
        return "No file received."
    if not path.lower().endswith(".pdf"):
        return "Please upload a PDF file."
    size_mb = os.path.getsize(path) / 1e6
    if size_mb > MAX_PDF_MB:
        return f"The file is {size_mb:.1f} MB; the limit is {MAX_PDF_MB:g} MB."
    try:
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                return "This PDF is protected by a password. Please upload a copy without one."
            if pdf.page_count > MAX_PDF_PAGES:
                return f"The PDF has {pdf.page_count} pages; the limit is {MAX_PDF_PAGES}."
    except Exception:  # noqa: BLE001 - not a readable PDF
        return "This file could not be opened as a PDF."
    return ""


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _already_loaded(s, sha: str) -> str:
    """The message if a document with these exact bytes is already loaded in this session, or ''."""
    for d in s.documents.values():
        if getattr(d, "sha256", None) == sha:
            return f"This document is already loaded as **{d.doc_id}** ({html.escape(d.name)})."
    return ""


def _no_room(s) -> str:
    if len(s.documents) >= session.MAX_DOCUMENTS:
        return (f"You have {len(s.documents)} documents loaded, the limit is {session.MAX_DOCUMENTS}. "
                "Remove them first.")
    return ""


def _next_id(s) -> str:
    return f"D{max([int(d[1:]) for d in s.documents] + [0]) + 1}"


def _index(s, doc, progress, vectors=None):
    """Add doc to the session's search index (by words only if the embedding model fails)."""
    if s.index is None:
        s.index = search.Index(embeddings=embeddings())
    progress(0.4, desc=f"Indexing {sum(p.kind != 'template' for p in doc.passages)} passages")
    try:
        with session.COMPUTE_LOCK:
            s.index.add(doc, vectors=vectors)
    except Exception as e:  # noqa: BLE001 - e.g. the embedding model failed: search by words only
        log.error("indexing failed, words only: %s", type(e).__name__)
        _EMB["error"] = f"the embedding model failed ({type(e).__name__})"
        with session.COMPUTE_LOCK:
            old = list(s.documents.values()) + [doc]
            s.index = search.Index(embeddings=None)
            for d in old:
                s.index.add(d)
    s.documents[doc.doc_id] = doc


def add_document(path: str, s, progress=None) -> tuple:
    """Read and index one PDF for session s. Returns (reader.Document or None, message). The file is
    copied into the session's folder, read, and deleted at once: only the passages are kept."""
    progress = progress or (lambda *a, **k: None)
    problem = _pdf_problem(path) or _no_room(s)
    if not problem:
        sha = _sha256(path)
        problem = _already_loaded(s, sha)
    if problem:
        _remove(path)
        return None, problem
    doc_id = _next_id(s)
    name = os.path.splitext(os.path.basename(path))[0][:60] or doc_id
    os.makedirs(s.data_dir, exist_ok=True)
    own = os.path.join(s.data_dir, f"{doc_id}.pdf")
    shutil.copy(path, own)
    progress(0.1, desc=f"Reading {name}")

    def scans(done, total):
        progress(0.1 + 0.3 * done / max(total, 1), desc=f"Reading scanned pages by OCR: {done} of {total}")
    try:
        with session.COMPUTE_LOCK:
            doc = reader.read(own, doc_id=doc_id, name=name, ocr=True, ocr_limit=MAX_OCR_PAGES, progress=scans)
    except Exception as e:  # noqa: BLE001 - a broken PDF
        log.error("reading failed: %s", type(e).__name__)
        return None, "This PDF could not be read. Please try another copy of it."
    finally:
        _remove(own, path)                # the uploaded file too (Gradio's copy in its cache)
    if not [p for p in doc.passages if p.kind != "template"]:
        if doc.pages_without_text and not doc.ocr_pages and not ocr.available():
            return None, ("No text could be read from this PDF: it is probably a scan (a photo of the pages), "
                          "and reading scans (OCR) is not set up here.")
        return None, ("No text could be read from this PDF, even by OCR (text recognition). "
                      "Please try a clearer copy.")
    doc.sha256 = sha
    _index(s, doc, progress)
    return doc, document_message(doc)


def _remove(*paths):
    for p in paths:
        try:
            if p:
                os.remove(p)
        except OSError:
            pass


LISTED_NOTE = ("This is the insurer's published wording ([the insurer's PDF]({url})); how this app reads it "
               "into clauses was checked on {checked}. **Check that UIN {uin} is the UIN printed on your "
               "policy schedule:** another version of the same product can have other terms. Your own sum "
               "insured, plan and dates are in your policy schedule, not in the wording.")


def add_listed(key: str, s, progress=None, items=None) -> tuple:
    """Load a listed wording (catalogue.py) for session s: (reader.Document or None, message)."""
    progress = progress or (lambda *a, **k: None)
    items = catalogue.entries(LIST, SAMPLES_DIR) if items is None else items
    entry = catalogue.by_key(items, key or "")
    if entry is None:
        return None, "Choose an insurer and a policy first."
    problem = _no_room(s)
    if problem:
        return None, problem
    try:
        problem = _already_loaded(s, catalogue.sha256_of(entry, SAMPLES_DIR))
        if problem:
            return None, problem
        progress(0.1, desc=f"Preparing {entry.get('short') or entry['product']}")
        doc, vectors = catalogue.for_session(entry, _next_id(s), embeddings(), SAMPLES_DIR)
    except (catalogue.NotUsable, OSError) as e:
        log.error("listed wording %s not usable: %s", entry["key"], e)
        return None, "This policy wording cannot be used just now. Please upload your own copy instead."
    doc.sha256 = catalogue.sha256_of(entry, SAMPLES_DIR)
    _index(s, doc, progress, vectors)
    return doc, document_message(doc) + " " + LISTED_NOTE.format(
        url=entry["url"], checked=_date(entry["checked"]), uin=entry["uin"])


USE_BUTTON = "Use this policy"


def using(key):
    """What "Use this policy" shows at once, while the policy is prepared (the left column is in English)."""
    entry = catalogue.by_key(listed(), key or "") if key else None
    name = (entry.get("short") or entry["product"]) if entry else "the policy"
    return (gr.update(value="Loading the policy…", interactive=False),
            f"Preparing **{html.escape(name)}**: the first time after the app starts, this can take a minute.")


def asking(lang):
    """What "Ask" shows at once, while the answer is written: the button, an empty answer, and a line."""
    lang = lang if lang in translate.LANGUAGES else "en"
    return (gr.update(value=ui_text.t("button_asking", lang), interactive=False), "",
            f"*{ui_text.t('working', lang)}*", "")


def asked_done(lang):
    lang = lang if lang in translate.LANGUAGES else "en"
    return gr.update(value=ui_text.t("button_ask", lang), interactive=True)


def _date(iso: str) -> str:
    """'2026-11-23' -> '23 November 2026'."""
    try:
        d = datetime.date.fromisoformat(iso)
        return f"{d.day} {d.strftime('%B')} {d.year}"
    except (TypeError, ValueError):
        return str(iso)


def document_message(doc) -> str:
    tables = sum(p.kind == "table" for p in doc.passages)
    clauses = sum(p.kind == "clause" for p in doc.passages)
    msg = (f"Loaded **{doc.doc_id}** ({html.escape(doc.name)}): {doc.pages} pages, {clauses} clause passages"
           f"{f' and {tables} tables' if tables else ''}" + (f", UIN {doc.uin}" if doc.uin else "") + ".")
    notes = []
    if doc.template_pages:
        notes.append(f"pages {_pages(doc.template_pages)} look like a blank form or an example (for instance a "
                     "specimen schedule): they are never used as your policy")
    if doc.ocr_pages:
        notes.append(f"pages {_pages(doc.ocr_pages)} are scans, read by OCR (text recognition), which can "
                     "misread words, numbers and clause numbers: check what an answer quotes from them, and the "
                     "clause it names, against the page")
    if doc.pages_without_text:
        limit = (f" (only {MAX_OCR_PAGES} scanned pages are read by OCR)"
                 if len(doc.ocr_pages) >= MAX_OCR_PAGES else "")
        notes.append(f"pages {_pages(doc.pages_without_text)} have no text that can be read{limit}: "
                     "their content cannot be searched, so answers cannot use it")
    if _EMB["error"]:
        notes.append(f"search by meaning is off ({_EMB['error']}); search by words works")
    return msg + ("" if not notes else " Note: " + "; ".join(notes) + ".")


def _pages(pages: list) -> str:
    """[19, 20, 21, 25] -> '19-21, 25'."""
    out, start, prev = [], None, None
    for p in sorted(pages) + [None]:
        if start is None:
            start = prev = p
        elif p is not None and p == prev + 1:
            prev = p
        else:
            out.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = p
    return ", ".join(out)


def documents_markdown(s) -> str:
    if not s.documents:
        return NO_DOCUMENT
    rows = ["| | Document | Pages | Passages |", "|---|---|---|---|"]
    for d in s.documents.values():
        n = sum(p.kind != "template" for p in d.passages)
        rows.append(f"| {d.doc_id} | {html.escape(d.name)} | {d.pages} | {n} |")
    return "\n".join(rows)


def listed() -> list:
    """The listed wordings that can be chosen on this computer (catalogue.py)."""
    return catalogue.entries(LIST, SAMPLES_DIR)


# ---------------------------------------------------------------- questions

def limit_message(wait: int, which: str, language: str = "en") -> str:
    minutes = max(1, round(wait / 60))
    limit = ui_text.t("limit_session" if which == "session" else "limit_address", language)
    again = ui_text.t("try_in_one_minute", language) if minutes == 1 else \
        ui_text.t("try_in_minutes", language, minutes=minutes)
    return f"{limit} {again}"


EACH = "each"                       # "Ask about": every loaded document, one answer each
SINCE_FORMAT = ui_text.t("since_format")      # "Please write the date like 01/03/2025 ..."


def about_choices(s, language: str = "en") -> list:
    """The choices of "Ask about" (only when more than one document is loaded)."""
    if len(s.documents) < 2:
        return []
    return [(ui_text.t("each_document", language), EACH)] + \
        [(f"{d.doc_id} · {d.name}", d.doc_id) for d in s.documents.values()]


def parse_since(text: str, today=None, language: str = "en") -> tuple:
    """(datetime.date or None, a message if the text is not a date before today). Digits of the Indian
    scripts are read as 0-9 ("०१/०३/२०२५")."""
    text = (text or "").strip()
    if not text:
        return None, ""
    d = dates.parse_date(translate.ascii_digits(text))
    fmt = ui_text.t("since_format", language)
    if d is None:
        return None, ui_text.t("since_unreadable", language, text=html.escape(text[:40])) + " " + fmt
    if d > (today or datetime.date.today()):
        return None, ui_text.t("since_future", language) + " " + fmt
    return d, ""


def answer_question(s, question: str, address: str = "", about: str = EACH, covered_since: str = "",
                    language: str = "en", progress=None) -> tuple:
    """(answer Markdown, the line about the check, the cited clauses Markdown). With several documents and
    about == EACH, the question is answered for each document separately, one answer under its name.
    In another language than English (translate.LANGUAGES), the question is translated into English first
    and each checked answer is translated after (translate.py)."""
    lang = language if language in translate.LANGUAGES else "en"
    progress = progress or (lambda *a, **k: None)

    def say(key, **values):
        return ui_text.t(key, lang, **values)
    question = (question or "").strip()
    if not question:
        return say("type_question"), "", ""
    if len(question) > MAX_QUESTION:
        return say("shorter_question", n=MAX_QUESTION), "", ""
    written = translate.languages_of(question)
    if written and lang not in written:
        # a question in another script than the language chosen: with English chosen, the model would answer
        # in that language and the checks made for English would not apply (2026-11-29, a Hindi question)
        names = " / ".join(translate.LANGUAGES[c][1] for c in written)
        key = "choose_language" if lang == "en" else "other_script"
        lines = [ui_text.t(key, c, names=names) for c in written] + [say(key, names=names)]
        return "\n\n".join(dict.fromkeys(lines)), "", ""
    if not s.documents or s.index is None:
        return say("upload_first"), "", ""
    since, problem = parse_since(covered_since, language=lang)
    if problem:
        return problem, "", ""
    wait, which = session.allow_question(s, address)
    if wait:
        return limit_message(wait, which, lang), "", ""
    names = {d.doc_id: d.name for d in s.documents.values()}
    docs = [about] if about in s.documents else list(s.documents)
    english, translated_by, t_secs = question, [], 0.0
    if lang != "en":
        progress(0.05, desc=say("step_question"))
        t1 = time.perf_counter()
        session.current().providers_used.clear()
        try:
            english, problems = translate.to_english(question, lang, translator())
        except Exception as e:  # noqa: BLE001 - every provider failed
            log.error("question translation failed: %s", type(e).__name__)
            return say("no_model"), "", ""
        if problems or not english:
            return say("question_not_translated"), "", ""
        translated_by += session.current().providers_used
        t_secs += time.perf_counter() - t1
    progress(0.15 if lang != "en" else 0.1, desc=say("step_answer"))
    t0 = time.perf_counter()
    try:
        model = language_model()
        states = [agent.ask(english, s.index, model, docs=[d], names=names, covered_since=since) for d in docs]
    except Exception as e:  # noqa: BLE001 - every provider failed, or a bug: the visitor gets a message
        log.error("answer failed: %s", type(e).__name__)
        return say("no_model"), "", ""
    secs = time.perf_counter() - t0
    translations = [None] * len(states)
    if lang != "en":
        progress(0.6, desc=say("step_translate"))
        t1 = time.perf_counter()
        session.current().providers_used.clear()
        try:
            tr = translator()
            translations = [translate.from_english(st.get("answer") or "", lang, tr) for st in states]
        except Exception as e:  # noqa: BLE001 - no translator at all: the answers are shown in English
            log.error("answer translation failed: %s", type(e).__name__)
            translations = [translate.Translation(st.get("answer") or "", [
                (a, None, []) for a in _sentences(st.get("answer") or "")]) for st in states]
        translated_by += session.current().providers_used
        t_secs += time.perf_counter() - t1
    if len(s.documents) == 1:
        md, sources = agent.render(states[0], names, translation=translations[0], language=lang)
    else:
        numbers, parts, srcs = {}, [], []
        for d, state, tr in zip(docs, states, translations):
            part, src = agent.render(state, names, numbers, disclaimer=False, translation=tr, language=lang)
            parts.append(f"#### {d} · {html.escape(names[d])}\n\n{part}")
            if src:
                srcs.append(src)
        md, sources = "\n\n".join(parts), "\n\n".join(srcs + [f"*{agent.disclaimer_text(lang)}*"])
    if lang != "en":
        md = f"*{say('understood_as', english=html.escape(english))}*\n\n{md}"
    ok = all(st["result"].verdict == "ok" for st in states)
    verdict = say("verdict_ok") if ok else say("verdict_problems")
    who = ", ".join(dict.fromkeys(name for st in states for name in
                                  (st.get("provider") or say("no_model_used")).split(", ")))
    fixed = sum(bool(st.get("repaired")) for st in states)
    fixes = "" if not fixed else say("after_one_correction") if len(states) == 1 else \
        say("some_after_one_correction", fixed=fixed, n=len(states))
    if lang == "en":
        summaries = [st["result"].summary[:1].upper() + st["result"].summary[1:] for st in states]
    else:
        summaries = [ui_text.summary(st["result"], lang) for st in states]
    summary = summaries[0] if len(states) == 1 else " ".join(f"{d}: {x}" for d, x in zip(docs, summaries))
    answered = say("answered_by", who=html.escape(who), secs=f"{secs:.0f}")
    if lang == "en":
        info = f"{verdict} *{answered}{fixes}. {html.escape(summary)}*"
    else:
        by = ", ".join(dict.fromkeys(translated_by))       # the models that answered a translation call
        by = f" {say('translated_by', who=html.escape(by), secs=f'{t_secs:.0f}')}" if by else ""
        info = f"{verdict} *{answered}{fixes}{say('end_mark')} {html.escape(summary)}{by}*\n\n*{say('translation_note')}*"
    return md, info, sources


def _sentences(text: str) -> list:
    return [text[a:b] for a, b in checks.sentence_spans(text)]


def _address(request) -> str:
    """The visitor's network address, for the limit of questions per hour only (hashed in session.py)."""
    if request is None:
        return ""
    try:
        forwarded = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
        return forwarded or (request.client.host if request.client else "") or ""
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------- the page

def intro(with_list: bool) -> str:
    how = ("Choose your health insurance policy from the list, or upload its policy wording (a PDF), and ask"
           if with_list else "Upload the policy wording of your health insurance (a PDF) and ask")
    return f"## {TITLE}\n{how} about it in plain words: " + INTRO


INTRO = """*Is cataract surgery covered? How much room rent is paid? After how long is my diabetes covered?*

Every sentence of the answer cites the clause it comes from, and the full text of each clause is shown
below the answer. Amounts that have to be worked out go through a calculator, and every number in the
answer is checked against the clauses; a sentence that fails the check is shown with a warning. For a
question about cover, the answer ends with the waiting periods, exclusions and limits found. You can also
ask and read the answer in Hindi, Bengali, Marathi or Telugu: it is written and checked in English, then
translated.
"""

PRIVACY = """**Your document.** An uploaded PDF is read and then deleted; its text stays only in this browser
tab's memory, until you press *Remove my documents*, after 2 hours without a question, or when the app
stops. To answer a question, the question (with the date your cover started, if you give it) and the
clauses found for it are sent to a language model provider (the one named under each answer). In another
language than English, your question and the answer, with what it quotes from your document, are also sent to
a language model provider to be translated (named under the answer as well). This app logs and keeps nothing of your document or your
questions. **This app explains what your document
says; it is not legal or financial advice**, and it does not say whether a claim will be paid."""
OCR_NOTE = (" A scanned PDF (a picture of each page) is read by OCR (text recognition) on this app's own "
            "computer; the pictures are not kept.")


def privacy(ocr_ready: bool) -> str:
    """PRIVACY, with OCR_NOTE after its first sentences only where OCR is set up."""
    if not ocr_ready:
        return PRIVACY
    first, rest = PRIVACY.split(" its text stays only", 1)
    return first[:-1] + "." + OCR_NOTE + " Its text stays only" + rest

SINCE_INFO = ui_text.t("since_info")          # "The start date of your first policy, ..."
UPLOAD_HEIGHT = 95                  # pixels: the drop area, which Gradio makes about 240 pixels high
# "Drop File Here - or - Click to Upload" on one line, so that it fits the lower drop area (Gradio stacks the
# three parts in a column 240 pixels high)
CSS = """
#upload .wrap:has(> .or) {flex-direction: row; flex-wrap: wrap; gap: 0 0.4em; min-height: 0; padding-top: 0}
#upload .wrap:has(> .or) .icon-wrap {margin-bottom: 0; width: 22px}
"""
LANGUAGE_CHOICES = [("English", "en")] + [(native, code) for code, (_name, native, _block)
                                          in translate.LANGUAGES.items() if code != "en"]
LIST_INFO = ("Not listed? Upload your policy wording below: it is on your insurer's website and in your policy kit. "
             "Only wordings whose reading by this app has been checked are listed. A company's group policy (from your "
             "employer) or a government scheme is not a product on this list: upload the document you were given.")


def build_demo():
    items = listed()

    def upload_label(s=None):
        n = len(s.documents) if s is not None else 0
        if n >= session.MAX_DOCUMENTS:
            return gr.update(value=None, label=f"{n} of {session.MAX_DOCUMENTS} documents loaded: remove them "
                                               "to add others", interactive=False)
        size = f"PDF, up to {MAX_PDF_MB:g} MB and {MAX_PDF_PAGES} pages"
        label = f"Upload your policy wording ({size})" if n == 0 else \
            f"Add another document: {n} of {session.MAX_DOCUMENTS} loaded ({size})"
        return gr.update(value=None, label=label, interactive=True)

    def about_update(s=None, lang="en", value=None):
        choices = about_choices(s, lang) if s is not None else []
        keep = value if value in [c[1] for c in choices] else EACH
        return gr.update(choices=choices, value=keep if choices else None, visible=bool(choices),
                         label=ui_text.t("label_about", lang))

    def on_language(lang, about_now, sid):
        """The labels of the question's part of the page in the chosen language."""
        lang = lang if lang in translate.LANGUAGES else "en"
        if sid:
            with session.use(sid) as s:
                about_now = about_update(s, lang, about_now)
        else:
            about_now = about_update(None, lang)
        say = lambda key: ui_text.t(key, lang)       # noqa: E731
        return (gr.update(label=say("label_question"), placeholder=say("placeholder_question")), about_now,
                gr.update(label=say("label_since"), placeholder=say("placeholder_since"), info=say("since_info")),
                gr.update(value=say("button_ask")), gr.update(label=say("clauses_cited"), open=True))

    def on_upload(file, sid, lang="en", progress=gr.Progress()):
        if not sid:
            return RELOAD, gr.update(), gr.update(value=None), gr.update()
        with session.use(sid) as s:
            path = file if isinstance(file, str) else getattr(file, "name", None)
            try:
                _doc, msg = add_document(path, s, progress)
            except Exception as e:  # noqa: BLE001 - a bug must not break the visitor's session
                log.error("upload failed: %s", type(e).__name__)
                msg = "Something went wrong while reading the PDF. Please try another file."
            return msg, documents_markdown(s), upload_label(s), about_update(s, lang)

    def product_update(insurer, kind):
        choices = catalogue.products(items, insurer, kind)
        return gr.update(choices=choices, value=choices[0][1] if len(choices) == 1 else None)

    def on_kind(kind):
        names = catalogue.insurers(items, kind)
        insurer = names[0] if len(names) == 1 else None
        return gr.update(choices=names, value=insurer), product_update(insurer, kind)

    def on_insurer(insurer, kind):
        return product_update(insurer, kind)

    def on_product(key):
        e = catalogue.by_key(items, key or "")
        return f"UIN **{e['uin']}**: check that it is the UIN on your policy schedule." if e else ""

    def on_listed(key, sid, lang="en", progress=gr.Progress()):
        if not sid:
            return RELOAD, gr.update(), gr.update(), gr.update()
        with session.use(sid) as s:
            try:
                _doc, msg = add_listed(key, s, progress, items)
            except Exception as e:  # noqa: BLE001 - a bug must not break the visitor's session
                log.error("listed wording failed: %s", type(e).__name__)
                msg = "Something went wrong while preparing this policy. Please try again or upload it."
            return msg, documents_markdown(s), upload_label(s), about_update(s, lang)

    def on_ask(question, about, since, sid, lang="en", request: gr.Request = None, progress=gr.Progress()):
        if not sid:
            return RELOAD, "", ""
        with session.use(sid) as s:
            return answer_question(s, question, _address(request), about or EACH, since or "", lang or "en",
                                   progress)

    def on_clear(sid):
        _drop_quietly(sid)
        # the question and the date are cleared too: what the person typed goes with their documents
        return (new_session_id(), "Your documents were removed.", NO_DOCUMENT, upload_label(), about_update(),
                "", "", "", "", "")

    with gr.Blocks(title=TITLE, delete_cache=(1800, 3600), analytics_enabled=False) as demo:
        gr.Markdown(intro(bool(items)))
        language = gr.Radio(LANGUAGE_CHOICES, value="en", label=ui_text.t("language"))
        # set by a private load event: a callable default of gr.State would become a public API endpoint
        sid = gr.State(None, delete_callback=_drop_quietly)
        with gr.Row():
            with gr.Column(scale=1):
                if items:
                    gr.Markdown("**Choose your policy**")
                    kind = gr.Dropdown(catalogue.types(items), value=catalogue.ANY_TYPE, label="Type of policy")
                    insurer = gr.Dropdown(catalogue.insurers(items), value=None, label="Insurer")
                    product = gr.Dropdown([], value=None, label="Policy", info=LIST_INFO)
                    uin = gr.Markdown("")
                    use = gr.Button(USE_BUTTON)
                    gr.Markdown("**Or upload your policy wording**")
                upload = gr.File(label=upload_label()["label"], file_types=[".pdf"], type="filepath",
                                 height=UPLOAD_HEIGHT, elem_id="upload")
                status = gr.Markdown("")
                docs = gr.Markdown(NO_DOCUMENT)
                clear = gr.Button("Remove my documents", size="sm")
            with gr.Column(scale=2):
                question = gr.Textbox(label=ui_text.t("label_question"), lines=2, max_length=MAX_QUESTION,
                                      placeholder=ui_text.t("placeholder_question"))
                with gr.Row():
                    about = gr.Dropdown([], value=None, label=ui_text.t("label_about"), visible=False)
                    since = gr.Textbox(label=ui_text.t("label_since"), max_lines=1,
                                       placeholder=ui_text.t("placeholder_since"), info=SINCE_INFO)
                ask = gr.Button(ui_text.t("button_ask"), variant="primary")
                answer = gr.Markdown()
                info = gr.Markdown()
                with gr.Accordion(ui_text.t("clauses_cited"), open=True) as cited:
                    sources = gr.Markdown()
        gr.Markdown(privacy(ocr.available()))
        # UI events are private: none of them is an API endpoint
        demo.load(new_session_id, None, sid, api_visibility="private")
        upload.upload(on_upload, [upload, sid, language], [status, docs, upload, about], api_visibility="private",
                      show_progress_on=[upload])
        if items:
            kind.input(on_kind, kind, [insurer, product], api_visibility="private")
            insurer.input(on_insurer, [insurer, kind], product, api_visibility="private")
            product.change(on_product, product, uin, api_visibility="private")
            # at once, before the policy is read: the button says it is working and cannot be pressed twice,
            # and the status line has a text for the progress bar to show over (empty, it has no height and
            # nothing showed for up to a minute: Animesh, 2026-11-30)
            use.click(using, product, [use, status], api_visibility="private", show_progress="hidden").then(
                on_listed, [product, sid, language], [status, docs, upload, about], api_visibility="private",
                show_progress_on=[status]).then(
                lambda: gr.update(value=USE_BUTTON, interactive=True), None, use, api_visibility="private",
                show_progress="hidden")
        language.change(on_language, [language, about, sid], [question, about, since, ask, cited],
                        api_visibility="private")
        asked = [question, about, since, sid, language]
        # the same for a question: the button says it is working, the last answer goes, and the line under the
        # answer says what is being done, with the progress bar (and the steps of a translation) over it
        for event in (ask.click, question.submit):
            event(asking, language, [ask, answer, info, sources], api_visibility="private",
                  show_progress="hidden").then(
                on_ask, asked, [answer, info, sources], api_visibility="private", show_progress_on=[info]).then(
                asked_done, language, ask, api_visibility="private", show_progress="hidden")
        clear.click(on_clear, sid, [sid, status, docs, upload, about, answer, info, sources, question, since],
                    api_visibility="private")
    return demo


def remove_orphan_folders():
    """Sessions live in memory, so session folders left by a previous run belong to nobody."""
    shutil.rmtree(os.path.join("data", session.SESSIONS_DIR), ignore_errors=True)
    for f in os.listdir("data") if os.path.isdir("data") else []:
        if f.startswith("sample-") and f.endswith(".pdf"):
            os.remove(os.path.join("data", f))


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    remove_orphan_folders()
    if os.getenv("DOCUMENTS_DATASET"):              # on the Space: the listed wordings from the private dataset
        import space_documents
        space_documents.ensure(log=log.info)
        if session.ON_SPACE:
            space_documents.ensure_ocr(log=log.info)
    session.start_sweeper()
    if os.getenv("PREPARE_LISTED", "1") != "0":    # read and embed the listed wordings now, not at first use
        threading.Thread(target=catalogue.warm, args=(listed(), embeddings, log), daemon=True).start()
    demo = build_demo()
    demo.queue(max_size=int(os.getenv("QUEUE_SIZE", "40")))
    demo.launch(theme=gr.themes.Default(text_size=gr.themes.sizes.text_lg), css=CSS)
