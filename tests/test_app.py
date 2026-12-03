"""app.py without a browser and without a model: uploads, limits, answers with a scripted model, and the
page itself (no UI event may be a public API endpoint)."""
import os
import shutil

import pytest
from langchain_core.messages import AIMessage

import agent
import app
import checks
import session
import translate
from policy_factory import digit_style, numbered_policy

# building the Gradio page leaves an event loop and a socket of Gradio's own unclosed (Gradio 6.27):
# ResourceWarnings that are not this project's; ignored here only, so that `pytest -W error` still
# catches this project's own
pytestmark = pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning",
                                        "ignore::ResourceWarning")


@pytest.fixture(autouse=True, scope="module")
def collect_gradio_leftovers():
    """Collect Gradio's unclosed loop and socket here, so their warnings do not land in a later test."""
    yield
    import gc
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gc.collect()


@pytest.fixture(autouse=True)
def words_only(monkeypatch, tmp_path):
    """No embedding model and no language model in the tests; files in a temporary folder."""
    monkeypatch.setitem(app._EMB, "tried", True)
    monkeypatch.setitem(app._EMB, "obj", None)
    monkeypatch.setitem(app._EMB, "error", None)
    monkeypatch.chdir(tmp_path)
    yield


@pytest.fixture()
def s():
    sid = app.new_session_id()
    with session.use(sid) as sess:
        yield sess
    session.drop(sid)


def upload(tmp_path, make=digit_style, name="my policy.pdf"):
    path = str(tmp_path / name)
    make(path)
    return path


class Scripted:
    def __init__(self, *replies):
        self.replies = list(replies)

    def invoke(self, messages):
        return AIMessage(content=self.replies.pop(0))


def test_upload_reads_indexes_and_deletes_the_file(tmp_path, s):
    path = upload(tmp_path)
    doc, msg = app.add_document(path, s)
    assert doc is not None and msg.startswith("Loaded **D1** (my policy): 4 pages, ")
    assert "and 1 tables" in msg
    assert not os.path.exists(path)                                 # the uploaded copy is gone
    assert not os.listdir(s.data_dir)                               # and the session's copy
    assert s.index is not None and s.documents["D1"] is doc
    assert "| D1 | my policy | 4 |" in app.documents_markdown(s)


def test_template_and_scanned_pages_are_named(tmp_path, s):
    from policy_factory import uiic_style
    _doc, msg = app.add_document(upload(tmp_path, uiic_style), s)
    assert "pages 3 look like a blank form" in msg
    _doc, msg = app.add_document(upload(tmp_path, numbered_policy, "n.pdf"), s)
    assert "pages 4 have no text that can be read" in msg


@pytest.mark.parametrize("make_file, message", [
    (lambda p: __import__("pathlib").Path(p).write_text("not a pdf"), "could not be opened as a PDF"),
    (None, "No file received."),
])
def test_bad_files(tmp_path, s, make_file, message):
    path = str(tmp_path / "x.pdf")
    if make_file:
        make_file(path)
    else:
        path = str(tmp_path / "missing.pdf")
    doc, msg = app.add_document(path, s)
    assert doc is None and message in msg


def test_not_a_pdf_name_and_too_many_pages(tmp_path, s, monkeypatch):
    txt = tmp_path / "x.txt"
    txt.write_text("hello")
    assert app.add_document(str(txt), s)[1] == "Please upload a PDF file."
    monkeypatch.setattr(app, "MAX_PDF_PAGES", 2)
    assert "the limit is 2" in app.add_document(upload(tmp_path), s)[1]


@pytest.mark.parametrize("ocr_set_up, message", [
    (False, "it is probably a scan (a photo of the pages), and reading scans (OCR) is not set up here"),
    (True, "No text could be read from this PDF, even by OCR"),       # a blank page: no OCR is run
])
def test_a_pdf_without_text_is_refused(tmp_path, s, monkeypatch, ocr_set_up, message):
    import pymupdf
    monkeypatch.setattr(app.ocr, "available", lambda language="eng": ocr_set_up)
    path = str(tmp_path / "scan.pdf")
    d = pymupdf.open()
    d.new_page()
    d.save(path)
    doc, msg = app.add_document(path, s)
    assert doc is None and message in msg


@pytest.mark.skipif(not app.ocr.available(), reason="no OCR language file: python fetch_ocr_data.py")
def test_a_scanned_upload_is_read_by_ocr(tmp_path, s):
    from policy_factory import scanned
    path = scanned(upload(tmp_path, name="text.pdf"), str(tmp_path / "my scan.pdf"), pages=[0, 1])
    steps = []
    doc, msg = app.add_document(path, s, progress=lambda f, desc="": steps.append(desc))
    assert doc is not None and doc.ocr_pages == [1, 2]
    assert ("pages 1-2 are scans, read by OCR (text recognition), which can misread words, numbers and clause "
            "numbers: check what an answer quotes from them, and the clause it names, against the page") in msg
    assert "Reading scanned pages by OCR: 1 of 2" in steps


def test_at_most_three_documents(tmp_path, s):
    from policy_factory import icici_style, uiic_style
    for i, make in enumerate((digit_style, uiic_style, icici_style)):
        assert app.add_document(upload(tmp_path, make, name=f"p{i}.pdf"), s)[0] is not None
    path = upload(tmp_path, numbered_policy, name="extra.pdf")
    doc, msg = app.add_document(path, s)
    assert doc is None and "the limit is 3" in msg and not os.path.exists(path)


def test_the_same_document_twice_is_refused(tmp_path, s):
    first = upload(tmp_path, name="a.pdf")
    shutil.copy(first, tmp_path / "b.pdf")                # the same bytes under another name
    assert app.add_document(first, s)[0] is not None
    doc, msg = app.add_document(str(tmp_path / "b.pdf"), s)
    assert doc is None and msg == "This document is already loaded as **D1** (a)."
    assert list(s.documents) == ["D1"] and not os.path.exists(tmp_path / "b.pdf")


def test_answer_with_a_scripted_model(tmp_path, s, monkeypatch):
    doc, _ = app.add_document(upload(tmp_path), s)
    c12 = next(p.id for p in doc.passages if p.ref == "C.I.2")
    d12 = next(p.id for p in doc.passages if p.ref == "D.I.2")
    answer = (f"Cataract treatment is covered up to 25% of the sum insured or Rs.40,000 per eye, whichever is "
              f"lower [{c12}].\n\n{checks.CONDITIONS_HEAD}\n- Cataract has a 24 months waiting period [{d12}].")
    monkeypatch.setitem(app._LLM, "obj", Scripted(answer))
    md, info, sources = app.answer_question(s, "Is cataract surgery covered, and up to how much?")
    assert md.startswith("Cataract treatment is covered") and "[1]" in md and "D1-p" not in md
    assert info.startswith("✅ Every sentence passed the check.")
    assert sources.startswith("**[1]** Clause C.I.2 · Cataract Treatment") and "Not legal or financial advice" in sources


def test_a_failed_check_says_so(tmp_path, s, monkeypatch):
    app.add_document(upload(tmp_path), s)
    monkeypatch.setitem(app._LLM, "obj", Scripted("Cataract is covered up to Rs.50,000.", "Cataract is covered up to Rs.50,000."))
    md, info, _ = app.answer_question(s, "Is cataract covered?")
    assert "⚠️ *Not confirmed by the check" in md and info.startswith("⚠️ Some sentences could not be confirmed")
    assert "after one correction" in info


def test_question_checks(tmp_path, s, monkeypatch):
    assert app.answer_question(s, "  ")[0] == "Type a question."
    assert app.answer_question(s, "Is it covered?")[0] == "Upload a policy document first."
    assert "shorter question" in app.answer_question(s, "x" * (app.MAX_QUESTION + 1))[0]
    app.add_document(upload(tmp_path), s)
    monkeypatch.setattr(session, "QUESTIONS_PER_HOUR", 1)
    monkeypatch.setitem(app._LLM, "obj", Scripted("This document does not say."))
    app.answer_question(s, "What is the premium?")
    assert app.answer_question(s, "And the tax?")[0].startswith("The limit of questions per hour for this page")


def test_no_model_answers(tmp_path, s, monkeypatch):
    app.add_document(upload(tmp_path), s)

    class Down:
        def invoke(self, messages):
            raise RuntimeError("all providers failed")
    monkeypatch.setitem(app._LLM, "obj", Down())
    md, info, sources = app.answer_question(s, "Is cataract covered?")
    assert md.startswith("Sorry, no language model could answer") and not info and not sources


def test_pages_text():
    assert app._pages([19, 20, 21, 25]) == "19-21, 25"
    assert app._pages([3]) == "3"


def test_the_page_has_no_public_api_endpoint():
    info = app.build_demo().get_api_info()
    assert info.get("named_endpoints", {}) == {} and info.get("unnamed_endpoints", {}) == {}


def _fn(demo, name):
    return next(f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == name)


def test_events_before_the_session_id_is_set_do_nothing(tmp_path):
    demo = app.build_demo()
    assert _fn(demo, "on_upload")(upload(tmp_path), None)[0] == app.RELOAD
    assert _fn(demo, "on_ask")("Is cataract covered?", None, "", None)[0] == app.RELOAD


def test_a_failing_upload_never_breaks_the_session(tmp_path, monkeypatch):
    demo = app.build_demo()
    monkeypatch.setattr(app.reader, "read", lambda *a, **k: 1 / 0)
    msg, *_ = _fn(demo, "on_upload")(upload(tmp_path), "boom")
    assert msg == "This PDF could not be read. Please try another copy of it."
    session.drop("boom")


def test_remove_my_documents(tmp_path):
    demo = app.build_demo()
    sid = app.new_session_id()
    _fn(demo, "on_upload")(upload(tmp_path), sid)
    assert session.exists(sid)
    new, msg, docs, *_ = _fn(demo, "on_clear")(sid)
    assert not session.exists(sid) and new != sid and docs == app.NO_DOCUMENT


def _list_one(uin="SYNHLIP26001V012627", checked="2026-11-23"):
    """documents.json and documents/ in the test's folder, with one synthetic listed wording."""
    import json
    os.makedirs(app.SAMPLES_DIR, exist_ok=True)
    digit_style(os.path.join(app.SAMPLES_DIR, "synth-digit.pdf"))
    entry = {"key": "synth-digit", "insurer": "Synthetic General Insurance", "product": "Synthetic Policy",
             "short": "Synthetic Digit", "type": "Standard", "uin": uin, "checked": checked,
             "url": "https://example.org/synth.pdf"}
    with open(app.LIST, "w", encoding="utf-8") as f:
        json.dump([entry], f)
    return entry


@pytest.fixture()
def no_cache(monkeypatch):
    import catalogue
    monkeypatch.setattr(catalogue, "_CACHE", {})


def test_choose_a_listed_wording(no_cache):
    _list_one()
    demo = app.build_demo()
    insurer, product = _fn(demo, "on_kind")("Standard")
    assert insurer["choices"] == ["Synthetic General Insurance"] and insurer["value"] == "Synthetic General Insurance"
    assert _fn(demo, "on_kind")("Another type")[0]["choices"] == []
    assert _fn(demo, "on_insurer")("Synthetic General Insurance", "Any type")["value"] == "synth-digit"
    assert product["choices"] == [("Synthetic Policy", "synth-digit")]         # the name alone: not cut off
    assert _fn(demo, "on_product")("synth-digit") == ("UIN **SYNHLIP26001V012627**: check that it is the UIN "
                                                     "on your policy schedule.")
    assert _fn(demo, "on_product")(None) == ""
    assert product["value"] == "synth-digit"                     # the only product is chosen at once
    sid = app.new_session_id()
    msg, docs, _, about = _fn(demo, "on_listed")("synth-digit", sid)
    assert about["visible"] is False                                # one document: nothing to choose
    assert msg.startswith("Loaded **D1** (Synthetic Digit)") and "UIN SYNHLIP26001V012627" in msg
    assert "reads it into clauses was checked on 23 November 2026" in msg and "(https://example.org/synth.pdf)" in msg
    assert "| D1 | Synthetic Digit |" in docs
    assert os.path.exists(os.path.join(app.SAMPLES_DIR, "synth-digit.pdf"))   # the listed file stays
    msg, *_ = _fn(demo, "on_listed")("synth-digit", sid)        # a second click
    assert msg == "This document is already loaded as **D1** (Synthetic Digit)."
    copy = os.path.join("upload.pdf")
    shutil.copy(os.path.join(app.SAMPLES_DIR, "synth-digit.pdf"), copy)
    assert _fn(demo, "on_upload")(copy, sid)[0].startswith("This document is already loaded as **D1**")
    session.drop(sid)


def test_a_listed_wording_is_read_once_and_numbered_for_each_visitor(tmp_path, s, no_cache, monkeypatch):
    items = [_list_one()]
    app.add_document(upload(tmp_path, numbered_policy), s)
    reads = []
    real = app.reader.read
    monkeypatch.setattr(app.reader, "read", lambda *a, **k: reads.append(1) or real(*a, **k))
    doc, _ = app.add_listed("synth-digit", s, items=items)
    assert doc.doc_id == "D2" and all(p.id.startswith("D2-p") and p.doc == "D2" for p in doc.passages)
    assert any(h.id.startswith("D2-") for h in [s.index.by_id[p.id] for p in doc.passages if p.kind != "template"])
    other = app.new_session_id()
    with session.use(other) as s2:
        doc2, _ = app.add_listed("synth-digit", s2, items=items)
    session.drop(other)
    assert doc2.doc_id == "D1" and len(reads) == 1               # read once for both visitors


def test_a_listed_file_of_another_version_is_refused(s, no_cache):
    items = [_list_one(uin="SYNHLIP26001V022728")]
    doc, msg = app.add_listed("synth-digit", s, items=items)
    assert doc is None and msg.startswith("This policy wording cannot be used just now")
    assert not s.documents


def test_what_is_listed(no_cache):
    import catalogue
    assert app.listed() == [] and "Choose your health insurance policy" not in app.intro(False)
    _list_one(checked="")                                         # not checked: not offered
    assert app.listed() == []
    _list_one()
    assert [e["key"] for e in app.listed()] == ["synth-digit"]
    os.remove(os.path.join(app.SAMPLES_DIR, "synth-digit.pdf"))   # no file on this computer: not offered
    assert app.listed() == []
    assert app.add_listed("nothing", session.current(), items=[])[1] == "Choose an insurer and a policy first."
    assert catalogue.types([{"type": "B"}, {"type": "A"}, {}]) == ["Any type", "A", "B", "Other"]


def test_no_usage_statistics_are_sent():
    assert os.environ["GRADIO_ANALYTICS_ENABLED"] == "False"
    assert app.build_demo().analytics_enabled is False
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] in ("1", "True")    # Gradio sets "True" when analytics are off


def test_the_summary_line_starts_with_a_capital(tmp_path, s, monkeypatch):
    doc, _ = app.add_document(upload(tmp_path), s)
    c12 = next(p.id for p in doc.passages if p.ref == "C.I.2")
    d12 = next(p.id for p in doc.passages if p.ref == "D.I.2")
    good = (f"Cataract treatment is covered up to 25% of the sum insured or Rs.40,000 per eye, whichever is "
            f"lower [{c12}].\n\n{checks.CONDITIONS_HEAD}\n- Cataract has a 24 months waiting period [{d12}].")
    monkeypatch.setitem(app._LLM, "obj", Scripted("Cataract is covered up to Rs.50,000.", good))
    _md, info, _ = app.answer_question(s, "Is cataract surgery covered, and up to how much?")
    assert ", after one correction. No problems. Checked " in info


def test_the_page_text_makes_no_claim_it_cannot_keep():
    assert app.TITLE == "Understand Your Health Insurance" and app.intro(True).startswith("## Understand Your Health")
    for text in (app.intro(True), app.intro(False), app.privacy(True), app.privacy(False), app.LIST_INFO):
        assert "always" not in text.lower() and "guarantee" not in text.lower()
    assert "not legal or financial advice" in app.PRIVACY


def test_the_ocr_sentence_is_shown_only_where_ocr_is_set_up():
    assert app.privacy(False) == app.PRIVACY and "OCR" not in app.PRIVACY
    assert app.privacy(True).startswith("**Your document.** An uploaded PDF is read and then deleted. A scanned "
                                         "PDF (a picture of each page) is read by OCR (text recognition) on this "
                                         "app's own computer; the pictures are not kept. Its text stays only in")


# ---------------- several documents: "Ask about", one answer for each

def two_documents(tmp_path, s):
    from policy_factory import icici_style
    d1, _ = app.add_document(upload(tmp_path, digit_style, "digit.pdf"), s)
    d2, _ = app.add_document(upload(tmp_path, icici_style, "icici.pdf"), s)
    return d1, d2


class ByDocument:
    """A scripted model that answers from the first passage id of the document it was given."""

    def __init__(self):
        self.asked = []

    def invoke(self, messages):
        import re
        ids = re.findall(r"\[(D\d)-p\d+-\d+\]", messages[1].content)
        self.asked.append(sorted(set(ids)))
        first = re.search(r"\[(D\d-p\d+-\d+)\]", messages[1].content).group(1)
        return AIMessage(content=f"This document does not mention gym membership [{first}].")


def test_with_two_documents_each_gets_its_own_answer(tmp_path, s, monkeypatch):
    two_documents(tmp_path, s)
    assert [v for _l, v in app.about_choices(s)] == [app.EACH, "D1", "D2"]
    model = ByDocument()
    monkeypatch.setitem(app._LLM, "obj", model)
    md, info, sources = app.answer_question(s, "Is gym membership covered?")
    # each answer saw one document only (each was repaired once: it said "does not mention" without searching)
    assert model.asked == [["D1"], ["D1"], ["D2"], ["D2"]]
    assert md.startswith("#### D1 · digit\n\nThis document does not mention gym membership [1].")
    assert "#### D2 · icici\n\nThis document does not mention gym membership [2]." in md
    assert sources.count("**[1]**") == 1 and sources.count("**[2]**") == 1 and sources.count("Not legal") == 1
    assert "D1: " in info and " D2: " in info


def test_ask_about_one_of_two_documents(tmp_path, s, monkeypatch):
    two_documents(tmp_path, s)
    model = ByDocument()
    monkeypatch.setitem(app._LLM, "obj", model)
    md, _info, _ = app.answer_question(s, "Is gym membership covered?", about="D2")
    assert model.asked == [["D2"], ["D2"]] and md.startswith("#### D2 · icici") and "D1 ·" not in md


def test_ask_about_is_shown_from_two_documents_and_hidden_after_removing(tmp_path):
    demo = app.build_demo()
    sid = app.new_session_id()
    from policy_factory import icici_style
    assert _fn(demo, "on_upload")(upload(tmp_path, digit_style, "a.pdf"), sid)[3]["visible"] is False
    about = _fn(demo, "on_upload")(upload(tmp_path, icici_style, "b.pdf"), sid)[3]
    assert about["visible"] is True and about["value"] == app.EACH and len(about["choices"]) == 3
    cleared = _fn(demo, "on_clear")(sid)
    assert cleared[4]["visible"] is False and cleared[8:] == ("", "")      # the question and the date too


@pytest.mark.parametrize("text, message", [
    ("March 2025", "is not a date I can read"), ("31/02/2025", "is not a date I can read"),
    ("01/03/2099", "is after today"),
])
def test_a_date_that_cannot_be_used_is_refused_before_asking(tmp_path, s, monkeypatch, text, message):
    app.add_document(upload(tmp_path), s)
    monkeypatch.setitem(app._LLM, "obj", None)                       # never reached
    md, info, sources = app.answer_question(s, "When is cataract covered?", covered_since=text)
    assert message in md and app.SINCE_FORMAT in md and not info and not sources


def test_the_date_reaches_the_agent(tmp_path, s, monkeypatch):
    import datetime
    app.add_document(upload(tmp_path), s)
    seen = {}
    real = app.agent.ask

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)
    monkeypatch.setattr(app.agent, "ask", spy)
    monkeypatch.setitem(app._LLM, "obj", Scripted("This document does not say."))
    app.answer_question(s, "When is cataract covered?", covered_since=" 01/03/2025 ")
    assert seen["covered_since"] == datetime.date(2025, 3, 1)
    assert app.parse_since("") == (None, "") and app.parse_since("1 March 2025")[0] == datetime.date(2025, 3, 1)


# ---------------- another language: the question translated in, the checked answer translated out

class Translator:
    """A stand-in for the translation model: a question comes back as `english`; the items of an answer come
    back in fake Hindi (tests/test_translate.py), except that `break_number` turns 25% into 35% in every item
    that has it (so that sentence never passes the check); `down` fails every call for the answer."""

    def __init__(self, english="Is cataract surgery covered, and up to how much?", break_number=False, down=False,
                 word="शब्द"):
        self.english, self.break_number, self.down, self.calls = english, break_number, down, 0
        self.word = word          # the fake word, in the script of the language asked for

    def invoke(self, messages):
        import json
        from test_translate import Reply, fake_hindi
        self.calls += 1
        session.current().providers_used.append("Fake translator")     # as llm.chain_providers records it
        payload = messages[-1].content
        if not payload.startswith('{"items"'):
            return Reply(self.english)
        if self.down:
            raise RuntimeError("all providers failed")
        out = []
        for it in json.loads(payload)["items"]:
            t = fake_hindi(it["text"]).replace("शब्द", self.word)
            out.append({"id": it["id"], "text": t.replace("25%", "35%") if self.break_number else t})
        return Reply(json.dumps({"items": out}, ensure_ascii=False))


def cataract_answer(doc):
    c12 = next(p.id for p in doc.passages if p.ref == "C.I.2")
    d12 = next(p.id for p in doc.passages if p.ref == "D.I.2")
    return (f"Cataract treatment is covered up to 25% of the sum insured or Rs.40,000 per eye, whichever is "
            f"lower [{c12}].\n\n{checks.CONDITIONS_HEAD}\n- Cataract has a 24 months waiting period [{d12}].")


def test_an_answer_in_hindi(tmp_path, s, monkeypatch):
    doc, _ = app.add_document(upload(tmp_path), s)
    monkeypatch.setitem(app._LLM, "obj", Scripted(cataract_answer(doc)))
    tr = Translator()
    monkeypatch.setitem(app._TRANSLATOR, "obj", tr)
    md, info, sources = app.answer_question(s, "क्या मोतियाबिंद की सर्जरी कवर होती है?", language="hi")
    assert md.startswith("*आपका प्रश्न, खोज और जाँच के लिए अंग्रेज़ी में अनुवादित: “Is cataract surgery covered, "
                         "and up to how much?”*\n\n")
    body = md.split("\n\n", 1)[1]
    assert body.startswith("शब्द शब्द शब्द शब्द शब्द शब्द 25% ") and ".40,000 " in body and "[1]" in body
    assert "\n- शब्द शब्द" in body and "[2]" in body and "D1-p" not in body and "Cataract" not in body
    assert info.startswith("✅ हर वाक्य जाँच में खरा उतरा। *उत्तर ")
    assert "। अनुवाद Fake translator ने " in info and info.count(" सेकंड में ") == 2
    assert "जाँचे गए: " in info and "उत्तर अंग्रेज़ी में लिखा और जाँचा गया" in info
    # the clauses cited stay as the document writes them; the notes are in Hindi
    assert sources.startswith("**[1]** Clause C.I.2 · Cataract Treatment")
    assert sources.endswith("*यह बताता है कि आपका दस्तावेज़ क्या कहता है। यह कानूनी या वित्तीय सलाह नहीं है।*")
    assert tr.calls == 2          # the question, then the answer's two sentences in one batch


def test_a_warning_in_bengali_follows_its_sentence(tmp_path, s, monkeypatch):
    doc, _ = app.add_document(upload(tmp_path), s)
    wrong = cataract_answer(doc).replace("Rs.40,000", "Rs.50,000")
    monkeypatch.setitem(app._LLM, "obj", Scripted(wrong, wrong))
    monkeypatch.setitem(app._TRANSLATOR, "obj", Translator(word="শব্দ"))
    md, info, _ = app.answer_question(s, "ছানি অস্ত্রোপচার কি কভার করা হয়?", language="bn")
    first = md.split("\n\n")[1]
    assert first.startswith("শব্দ শব্দ") and ".50,000" in first and first.endswith(" ⚠️ *যাচাইয়ে নিশ্চিত হয়নি: এই অঙ্কটি উল্লিখিত ক্লজে নেই এবং "
                                                  "ক্যালকুলেটর দিয়ে হিসাব করা হয়নি; নথিতে এটি মিলিয়ে দেখুন।*")
    assert info.startswith("⚠️ কিছু বাক্য নিশ্চিত করা যায়নি") and ", একবার সংশোধনের পরে।" in info


def test_a_sentence_that_cannot_be_translated_is_shown_in_english_with_a_note(tmp_path, s, monkeypatch):
    doc, _ = app.add_document(upload(tmp_path), s)
    monkeypatch.setitem(app._LLM, "obj", Scripted(cataract_answer(doc)))
    monkeypatch.setitem(app._TRANSLATOR, "obj", Translator(break_number=True))
    md, _info, _ = app.answer_question(s, "मोतीबिंदूची शस्त्रक्रिया विमा संरक्षणात येते का?", language="mr")
    first = md.split("\n\n")[1]
    assert first.startswith("Cataract treatment is covered up to 25%")
    assert first.endswith(" ℹ️ *हे वाक्य इंग्रजीत दाखवले आहे: त्याचे कोणतेही भाषांतर तपासणीत उत्तीर्ण झाले नाही.*")
    assert "\n- शब्द शब्द" in md and md.count("ℹ️") == 1      # the other sentences are translated


def test_an_answer_that_cannot_be_translated_at_all_is_shown_in_english(tmp_path, s, monkeypatch):
    doc, _ = app.add_document(upload(tmp_path), s)
    monkeypatch.setitem(app._LLM, "obj", Scripted(cataract_answer(doc)))
    monkeypatch.setitem(app._TRANSLATOR, "obj", Translator(down=True))
    md, info, _ = app.answer_question(s, "కంటి శుక్లం శస్త్రచికిత్స కవర్ అవుతుందా?", language="te")
    body = md.split("\n\n", 1)[1]
    assert body.startswith("ℹ️ *ఇప్పుడు సమాధానాన్ని అనువదించలేకపోయాం, అందుకే అది ఇంగ్లీష్‌లో చూపబడింది.*\n\n"
                           "Cataract treatment is covered")
    assert md.count("ℹ️") == 1 and info.startswith("✅ ప్రతి వాక్యం తనిఖీలో నెగ్గింది.")


def test_a_question_whose_number_changes_in_translation_is_not_answered(tmp_path, s, monkeypatch):
    app.add_document(upload(tmp_path), s)

    class Never:
        def invoke(self, messages):
            raise AssertionError("the agent must not be asked")
    monkeypatch.setitem(app._LLM, "obj", Never())
    monkeypatch.setitem(app._TRANSLATOR, "obj", Translator(english="Is a room of Rs. 6,000 a day covered?"))
    md, info, sources = app.answer_question(s, "क्या 5,000 रुपये प्रतिदिन का कमरा कवर है?", language="hi")
    assert md.startswith("आपके प्रश्न का अंग्रेज़ी में अनुवाद उसकी संख्याएँ बदले बिना नहीं हो सका।")
    assert not info and not sources


def test_no_translator_answers_the_question(tmp_path, s, monkeypatch):
    app.add_document(upload(tmp_path), s)

    class Down:
        def invoke(self, messages):
            raise RuntimeError("all providers failed")
    monkeypatch.setitem(app._TRANSLATOR, "obj", Down())
    md, info, _ = app.answer_question(s, "ছানি কি কভার করা হয়?", language="bn")
    assert md.startswith("দুঃখিত, এই মুহূর্তে কোনো ভাষা মডেল উত্তর দিতে পারেনি") and not info


def test_the_messages_before_asking_are_in_the_language(tmp_path, s, monkeypatch):
    assert app.answer_question(s, "  ", language="bn")[0] == "একটি প্রশ্ন লিখুন।"
    assert app.answer_question(s, "x", language="te")[0] == "ముందుగా పాలసీ పత్రాన్ని అప్‌లోడ్ చేయండి."
    app.add_document(upload(tmp_path), s)
    md = app.answer_question(s, "x", covered_since="March 2025", language="hi")[0]
    assert md.startswith("\"March 2025\" को तारीख के रूप में पढ़ा नहीं जा सका। कृपया तारीख 01/03/2025")
    monkeypatch.setattr(session, "allow_question", lambda s, address: (120, "session"))
    assert app.answer_question(s, "x", language="mr")[0].startswith("या पेजसाठी दर तासाच्या प्रश्नांची मर्यादा")
    assert app.answer_question(s, "x", language="xx")[0] == ("The limit of questions per hour for this page is "
                                                             "reached (to share the free models fairly). Please try "
                                                             "again in about 2 minutes.")


def test_a_date_in_indian_digits_is_read():
    import datetime
    assert app.parse_since("०१/०३/२०२५") == (datetime.date(2025, 3, 1), "")
    assert app.parse_since("০১/০৩/২০২৫")[0] == datetime.date(2025, 3, 1)


def test_two_documents_in_hindi_each_answer_translated(tmp_path, s, monkeypatch):
    two_documents(tmp_path, s)
    monkeypatch.setitem(app._LLM, "obj", ByDocument())
    monkeypatch.setitem(app._TRANSLATOR, "obj", Translator(english="Is gym membership covered?"))
    md, info, sources = app.answer_question(s, "क्या जिम की सदस्यता कवर है?", language="hi")
    d1, d2 = md.split("\n\n#### D1 · digit\n\n")[1].split("\n\n#### D2 · icici\n\n")
    assert d1.startswith("शब्द शब्द") and " [1]।" in d1 and d2.startswith("शब्द शब्द") and " [2]।" in d2
    assert "D1: " in info and " D2: " in info and sources.count("कानूनी या वित्तीय सलाह") == 1
    assert [label for label, _v in app.about_choices(s, "hi")][0] == "हर दस्तावेज़, हर एक का अलग उत्तर"


def test_choosing_a_language_changes_the_labels_of_the_question(tmp_path):
    demo = app.build_demo()
    question, about, since, ask, cited = _fn(demo, "on_language")("te", None, None)
    assert question["label"] == "మీ ప్రశ్న" and ask["value"] == "అడగండి" and since["label"].startswith("ఎప్పటి")
    assert about["visible"] is False and about["label"] == "ఏ పత్రం గురించి అడగాలి"
    assert cited["label"].endswith("(పత్రంలోని అసలు పాఠం, ఇంగ్లీష్‌లో)")
    sid = app.new_session_id()
    from policy_factory import icici_style
    _fn(demo, "on_upload")(upload(tmp_path, digit_style, "a.pdf"), sid)
    _fn(demo, "on_upload")(upload(tmp_path, icici_style, "b.pdf"), sid, "bn")
    about = _fn(demo, "on_language")("en", "D2", sid)[1]
    assert about["visible"] is True and about["value"] == "D2" and about["choices"][0][0].startswith("Each")
    english = _fn(demo, "on_language")("en", None, None)
    assert english[0]["label"] == "Your question" and english[3]["value"] == "Ask"
    session.drop(sid)
    assert [c for _n, c in app.LANGUAGE_CHOICES] == ["en", "hi", "bn", "mr", "te"]


def test_a_question_in_another_script_asks_for_its_language(tmp_path, s, monkeypatch):
    app.add_document(upload(tmp_path), s)

    class Never:
        def invoke(self, messages):
            raise AssertionError("no model must be asked")
    monkeypatch.setitem(app._LLM, "obj", Never())
    monkeypatch.setitem(app._TRANSLATOR, "obj", Never())
    md, info, _ = app.answer_question(s, "क्या मोतियाबिंद की सर्जरी कवर होती है?")      # English chosen
    assert md.split("\n\n") == [
        "आपका प्रश्न अंग्रेज़ी में नहीं है। ऊपर Language में उसकी भाषा चुनें (हिन्दी / मराठी): तब उत्तर अंग्रेज़ी में "
        "लिखा और जाँचा जाएगा, और उसका अनुवाद होगा।",
        "तुमचा प्रश्न इंग्रजीत नाही. वर Language मध्ये त्याची भाषा निवडा (हिन्दी / मराठी): मग उत्तर इंग्रजीत लिहून "
        "तपासले जाईल, आणि त्याचे भाषांतर केले जाईल.",
        "Your question is not in English. Choose its language under Language above (हिन्दी / मराठी): the answer is "
        "then written and checked in English, and translated."] and not info
    md = app.answer_question(s, "ছানি কি কভার করা হয়?", language="te")[0]
    assert md.startswith("আপনার প্রশ্নটি বাংলা লিপিতে লেখা") and md.endswith("అప్పుడు సమాధానం అదే భాషలో వస్తుంది.")
    # an English question may be asked in any language; a few words of a script do not count
    assert translate.languages_of("Is cataract covered?") == [] and translate.languages_of("Is मोतियाबिंद covered?") == []
    assert translate.languages_of("కంటి శుక్లం?") == ["te"]


def test_choosing_a_language_keeps_the_clauses_open():
    demo = app.build_demo()
    assert _fn(demo, "on_language")("bn", None, None)[4]["open"] is True


def test_the_upload_text_is_styled_on_one_line():
    demo = app.build_demo()
    files = [b for b in demo.blocks.values() if type(b).__name__ == "File"]
    assert [f.elem_id for f in files] == ["upload"] and files[0].height == app.UPLOAD_HEIGHT
    assert app.CSS.count("#upload .wrap:has(> .or)") == 2 and "flex-direction: row" in app.CSS


def test_two_warnings_after_a_sentence_are_two_sentences():
    import types
    a, b = (types.SimpleNamespace(check=c, severity="high", sentence="Rs. 5,000 a day [D1-p5-1].")
            for c in ("argument", "amount"))
    state = {"answer": "Rs. 5,000 a day [D1-p5-1].", "passages": {}, "result": types.SimpleNamespace(findings=[a, b])}
    md, _src = agent.render(state)
    assert md.endswith(" ⚠️ *Not confirmed by the check: this working-out uses a number that is not in the document "
                       "or your question; check it in the document. Not confirmed by the check: this amount is not "
                       "in the clause cited and was not worked out by the calculator; check it in the document.*")


def test_the_policy_menu_says_what_to_do_when_a_policy_is_not_listed():
    assert app.LIST_INFO.startswith("Not listed? Upload your policy wording below")


def test_the_steps_of_an_answer_are_shown_in_the_language(tmp_path, s, monkeypatch):
    # 2026-11-30: after "Ask" nothing showed for up to a minute; the steps now go to the progress bar
    doc, _ = app.add_document(upload(tmp_path), s)
    monkeypatch.setitem(app._LLM, "obj", Scripted(cataract_answer(doc)))
    monkeypatch.setitem(app._TRANSLATOR, "obj", Translator(word="শব্দ"))
    steps = []
    app.answer_question(s, "ছানি অস্ত্রোপচার কি কভার করা হয়?", language="bn",
                        progress=lambda value, desc="": steps.append((value, desc)))
    # the Bengali as Animesh corrected it on 2026-12-03 (each action with হচ্ছে, and … as after "Ask")
    assert steps == [(0.05, "আপনার প্রশ্ন ইংরেজিতে অনুবাদ করা হচ্ছে…"),
                     (0.15, "ক্লজগুলি খোঁজা হচ্ছে, উত্তর লেখা হচ্ছে এবং যাচাই করা হচ্ছে…"), (0.6, "উত্তর অনুবাদ করা হচ্ছে…")]
    steps.clear()
    monkeypatch.setitem(app._LLM, "obj", Scripted(cataract_answer(doc)))
    app.answer_question(s, "Is cataract surgery covered?", progress=lambda value, desc="": steps.append(desc))
    assert steps == ["Finding the clauses, writing and checking the answer…"]


def test_the_buttons_say_at_once_that_they_are_working():
    button, answer, line, sources = app.asking("bn")
    assert button["value"] == "উত্তর তৈরি হচ্ছে…" and button["interactive"] is False
    assert answer == sources == "" and "এক মিনিট" in line
    assert app.asked_done("bn")["value"] == "জিজ্ঞাসা করুন" and app.asked_done("bn")["interactive"] is True
    assert app.asking("xx")[0]["value"] == "Working on your answer…"
    use, status = app.using(None)
    assert use["interactive"] is False and status.startswith("Preparing **the policy**")
