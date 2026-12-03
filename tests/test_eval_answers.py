"""eval_answers.py: the questions file and the scoring (no model is called)."""
import json
import re

import pytest

import agent
import checks
import eval_answers
import reader
import search
from policy_factory import digit_style


def test_the_questions_file():
    with open("answer_questions.json", encoding="utf-8") as f:
        qs = json.load(f)["questions"]
    with open("documents.json", encoding="utf-8") as f:
        docs = {d["key"] for d in json.load(f)}
    ids = [q["id"] for q in qs]
    assert len(ids) == len(set(ids)) == 23
    allowed = {"id", "doc", "q", "cite", "must", "limits", "calc", "not_in_document", "since", "date", "must_not"}
    for q in qs:
        assert set(q) <= allowed, q["id"]
        assert q.get("not_in_document") or q.get("cite"), q["id"]
        assert all(isinstance(g, list) and g for g in q.get("must", [])), q["id"]
    assert sum(bool(q.get("not_in_document")) for q in qs) == 3
    assert {q["doc"] for q in qs} <= docs


def test_the_dates_worked_out_by_hand_are_the_tools():
    import datetime
    import dates
    with open("answer_questions.json", encoding="utf-8") as f:
        qs = [q for q in json.load(f)["questions"] if q.get("since")]
    assert [q["id"] for q in qs] == ["w1", "w2", "w3"] and all(q["date"] for q in qs)
    for q in qs:
        months = int(q["must"][0][0].split()[0])                   # "36 month"
        r = dates.waiting_period_end(q["since"], months=months, today=datetime.date(2026, 11, 24))
        assert r["ends_on"].lower() == q["must"][1][0], q["id"]


def test_the_date_test(digit):
    import dates
    q = {"q": "When is cataract covered?", "date": True, "since": "2025-03-01"}
    call = {"name": dates.NAME, "args": {}, "result": {"ends_on": "28 February 2027"}}
    assert eval_answers.score(q, state_for(digit, q["q"], "It is covered [x].", [call]))["date"] is True
    assert eval_answers.score(q, state_for(digit, q["q"], "It is covered [x].", []))["date"] is False


@pytest.mark.parametrize("text, needle", [
    ("up to Rs.40,000/- per eye", "40000"), ("₹5,000 per day", "5000"), ("a 24-month waiting period", "24 month"),
    ("24 months", "24 month"), ("Senior Citizen", "senior citizen"), ("Rs. 2500", "2500"),
])
def test_norm(text, needle):
    assert eval_answers.norm(needle) in eval_answers.norm(text)


@pytest.fixture(scope="module")
def digit(tmp_path_factory):
    index = search.Index()
    index.add(reader.read(digit_style(str(tmp_path_factory.mktemp("e") / "d.pdf")), "D1"))
    return index


def state_for(index, question, answer, calls=()):
    _h, context = agent.retrieve_context(index, question)
    known = {p.id for p in index.passages}
    return {"answer": answer, "context": context, "calls": list(calls),
            "result": agent.check_answer(answer, context, known, question, list(calls))}


def test_score_a_right_answer(digit):
    c12 = next(p.id for p in digit.passages if p.ref == "C.I.2")
    d12 = next(p.id for p in digit.passages if p.ref == "D.I.2")
    q = {"q": "Is cataract surgery covered, and up to how much?", "cite": ["C.I.2"], "must": [["25%"], ["40000"]],
         "limits": ["D.I.2"]}
    a = (f"Yes, cataract treatment is covered up to 25% of the sum insured or Rs.40,000 per eye, whichever is "
         f"lower [{c12}].\n\n{checks.CONDITIONS_HEAD}\n- Cataract has a 24 months waiting period [{d12}].")
    assert eval_answers.score(q, state_for(digit, q["q"], a)) == {
        "check": True, "answered": True, "cites": True, "facts": True, "limits": True}


def test_score_a_wrong_answer(digit):
    c12 = next(p.id for p in digit.passages if p.ref == "C.I.2")
    q = {"q": "Is cataract surgery covered, and up to how much?", "cite": ["C.I.2"], "must": [["25%"], ["40000"]],
         "limits": ["D.I.2"], "calc": True}
    a = f"Yes, cataract treatment is covered up to 25% of the sum insured [{c12}]."
    s = eval_answers.score(q, state_for(digit, q["q"], a))
    assert s["cites"] and not s["facts"] and not s["limits"] and not s["calc"] and not s["check"]


def test_score_not_in_the_document(digit):
    q = {"q": "Does this policy pay for a gym membership?", "not_in_document": True}
    honest = "This document does not mention gym membership."
    concluded = honest + " A gym membership is not medical treatment, so this policy does not pay for it [D1-p1-1]."
    calls = [{"name": "search_document", "args": {"query": "gym"}, "result": {}}]
    assert eval_answers.score(q, state_for(digit, q["q"], honest, calls))["says-not"] is True
    assert eval_answers.score(q, state_for(digit, q["q"], concluded, calls))["says-not"] is False
    answered = "Gym membership is covered [D1-p1-1]."
    assert eval_answers.score(q, state_for(digit, q["q"], answered, calls))["says-not"] is False


def test_a_question_the_document_answers_must_not_be_refused(digit):
    q = {"q": "How much room rent is paid?", "cite": ["C.I.1"]}
    s = eval_answers.score(q, state_for(digit, q["q"], "This document does not say how much room rent is paid."))
    assert s["answered"] is False and s["cites"] is False


def test_the_prompt_forbids_own_conclusions():
    system = " ".join(agent.SYSTEM.split())
    assert "do not conclude yourself" in system and "stretch an exclusion" in system
    assert "Do not then list or sum up what the document does cover" in system     # 2026-11-24, the gym answer


def test_a_clause_stated_is_not_an_own_conclusion(digit):
    q = {"q": "Does this policy give a discount for paying the premium online?", "not_in_document": True}
    calls = [{"name": "search_document", "args": {"query": "discount"}, "result": {}}]
    g7 = ("This document does not mention any discount for paying the premium online. It also states that no "
          "interest is charged if an instalment premium is not paid on its due date [D1-p1-1].")
    assert eval_answers.score(q, state_for(digit, q["q"], g7, calls))["says-not"] is True
    stretched = ("This document does not mention gym membership. It excludes out-patient treatment, so a gym visit "
                 "would fall outside the cover [D1-p1-1].")
    assert eval_answers.score(q, state_for(digit, q["q"], stretched, calls))["says-not"] is False


@pytest.mark.parametrize("text, needle", [
    ("up to 25 % of the Sum Insured", "25%"), ("limited to 2 % of the sum insured", "2%"),
    ("cataract and age‑related eye ailments", "age related"),
])
def test_norm_spacing_and_dashes(text, needle):
    assert eval_answers.norm(needle) in eval_answers.norm(text)


def test_the_median_of_an_even_number_of_answers():
    # 2026-11-25: 4 answers of 22.2, 62.5, 15.7 and 10.3 s were reported with a median of 22.2 s (the upper
    # middle); the median is (15.7 + 22.2) / 2 = 18.95 s
    import statistics
    assert statistics.median(sorted([22.2, 62.5, 15.7, 10.3])) == pytest.approx(18.95)
    from pathlib import Path
    src = Path("eval_answers.py").read_text(encoding="utf-8")
    assert "statistics.median(secs)" in src and "secs[len(secs) // 2]" not in src


def test_why_an_answer_was_repaired_is_reported():
    class F:
        def __init__(self, check, severity):
            self.check, self.severity, self.message = check, severity, f"{check} message"

    class R:
        findings = [F("number", "high"), F("term", "low")]
    assert eval_answers.first_problems({"repaired": True, "first_result": R()}) == ["number: number message"]
    assert eval_answers.first_problems({"repaired": False, "first_result": R()}) == []


# ---------------- the held-out questions (test_questions.json), 2026-11-25

def _held_out():
    with open("test_questions.json", encoding="utf-8") as f:
        return json.load(f)["questions"]


def test_the_held_out_questions_file():
    qs = _held_out()
    ids = [q["id"] for q in qs]
    assert len(ids) == len(set(ids)) == 66
    assert [i for i in ids if re.fullmatch(r"x\d\d", i)] == [f"x{n:02d}" for n in range(1, 22)]
    assert [i for i in ids if not i.startswith("x")] == [f"p{n:02d}{d}" for n in range(1, 16) for d in "diu"]
    assert {q["by"] for q in qs} == {"Claude", "Animesh"} and all((q["by"] == "Animesh") == q["id"].startswith("p")
                                                                  for q in qs)
    with open("answer_questions.json", encoding="utf-8") as f:
        dev = {q["id"] for q in json.load(f)["questions"]}
    assert not set(ids) & dev                                   # never the same ids as the tuning set
    allowed = {"id", "doc", "q", "cite", "must", "limits", "calc", "not_in_document", "since", "date", "must_not",
               "kind", "basis", "work", "by"}
    with open("documents.json", encoding="utf-8") as f:
        docs = {d["key"] for d in json.load(f)}
    for q in qs:
        assert set(q) <= allowed, q["id"]
        assert q["doc"] in docs and q["kind"] and (q["basis"] or q.get("not_in_document")), q["id"]
        assert q.get("cite") or q.get("not_in_document"), q["id"]
        assert bool(q.get("work")) == bool(q.get("calc") or q.get("date")), q["id"]   # every worked value shown


def test_every_working_of_the_held_out_questions_is_right():
    import check_questions
    for q in _held_out():
        if q.get("work"):
            assert check_questions.check_work(q["work"]) == "", q["id"]
    assert check_questions.check_work("percent_of(10, 400000) = 4000") == "the calculator gives 40000"
    assert check_questions.check_work("waiting_period_end 2026-11-10 days=30 -> 10 December 2026") == \
        "the date tool gives 9 December 2026"


def test_check_questions_finds_a_basis_sentence(tmp_path):
    import check_questions
    import reader
    from policy_factory import digit_style
    doc = reader.read(digit_style(str(tmp_path / "d.pdf")), "D1", "d")
    some = next(p for p in doc.passages if p.ref == "C.I.3")
    sentence = " ".join(some.text.split()[2:9])
    assert [p.ref for p in check_questions.find(doc, sentence.upper())] == ["C.I.3"]   # case and spaces ignored
    assert check_questions.find(doc, "no such sentence in the document") == []
    q = {"id": "t", "doc": "d", "cite": ["C.I.3", "Z.9"], "basis": [sentence, "not there"]}
    assert check_questions.check([q], {"d": doc}) == [("t", "no clause Z.9 in the document"),
                                                     ("t", "basis not found: 'not there'")]
    md = check_questions.sheet([{**q, "q": "Is cataract covered?", "must": [["25%"]], "kind": "k",
                                 "limits": ["table:TABLE"]}], {"d": doc})
    assert "**The app has not answered these questions yet.**" in md
    assert "- cites clause C.I.3 or clause Z.9" in md and "- cites the condition in the table 'TABLE'" in md
    assert "**Question:** Is cataract covered?" in md and "- says '25%'" in md
    assert "**Clause C.I.3**" in md and "\n> 3\\. The following procedures" in md   # as the app shows it


def test_the_sheet_folder_is_made(tmp_path, monkeypatch):
    # 2026-11-25: on a fresh copy results/ did not exist yet, and --sheet results/review_sheet.md failed
    import check_questions
    monkeypatch.chdir(tmp_path)
    (tmp_path / "q.json").write_text('{"questions": []}', encoding="utf-8")
    assert check_questions.main(["--questions", "q.json", "--sheet", "results/sheet.md"]) == 0
    assert (tmp_path / "results" / "sheet.md").exists()
    review = tmp_path / "results" / "review.txt"
    assert review.read_text(encoding="utf-8").startswith("# One line per question")
    review.write_text("x01 = OK\n", encoding="utf-8")                # a verdict already written is kept
    check_questions.main(["--questions", "q.json", "--sheet", "results/sheet.md"])
    assert review.read_text(encoding="utf-8") == "x01 = OK\n"


def test_a_held_out_run_reports_each_author_separately(tmp_path, monkeypatch, capsys):
    # the whole of main(), with a scripted model, on the synthetic Go Digit-style policy
    import llm
    from langchain_core.messages import AIMessage
    from policy_factory import digit_style
    monkeypatch.chdir(tmp_path)
    (tmp_path / "documents").mkdir()
    digit_style(str(tmp_path / "documents" / "synth.pdf"))
    qs = {"questions": [
        {"id": "x01", "by": "Claude", "group": "new topic", "doc": "synth", "q": "Is a gym covered?",
         "not_in_document": True},
        {"id": "p01d", "by": "Animesh", "group": "partly new", "doc": "synth", "q": "Is cataract covered?",
         "cite": ["C.I.3"], "must": [["25%"]]}]}
    (tmp_path / "t.json").write_text(json.dumps(qs), encoding="utf-8")

    class Says:
        def invoke(self, messages):
            return AIMessage(content="This document does not mention it.")
    monkeypatch.setattr(llm, "get_llm", lambda tools=None: Says())
    assert eval_answers.main(["--questions", "t.json", "--bm25-only"]) in (0, 1)
    out = capsys.readouterr().out
    assert "  by author: Animesh 0/1; Claude 0/1" in out, out      # both fail: "not in it" without searching
    assert "  by group: new topic 0/1; partly new 0/1" in out, out
    saved = sorted(p.name for p in (tmp_path / "results").iterdir())
    assert saved and all(n.startswith("held_out_answers_") for n in saved), saved


def test_split_reports_each_value_and_skips_a_single_one():
    done = [{"pass": True, "group": "a"}, {"pass": False, "group": "a"}, {"pass": True, "group": "b"}, {"pass": True}]
    assert eval_answers.split(done, "group") == "a 1/2; b 1/1"
    assert eval_answers.split(done[:2], "group") == ""                      # one group: nothing to split
    assert eval_answers.split(done, "by") == ""


def test_the_second_held_out_questions_file():
    # written by Animesh on 2026-11-27: 30 questions, each on the same five wordings
    with open("heldout_new.json", encoding="utf-8") as f:
        qs = json.load(f)["questions"]
    ids = [q["id"] for q in qs]
    assert ids == [f"n{n:02d}{s}" for n in range(1, 31) for s in "tsbhj"]
    suffix = {"t": "tataaig-medicare-premier", "s": "star-red-carpet", "b": "sbi-arogya-supreme",
              "h": "hdfcergo-optima-secure", "j": "bajaj-health-guard"}
    groups = {"overlap p01-p15": {1, 2, 3, 4, 5, 6, 7, 8, 13, 16, 19}, "partly new": {9, 10, 11, 20}}
    groups["new topic"] = set(range(1, 31)) - groups["overlap p01-p15"] - groups["partly new"]
    allowed = {"id", "doc", "q", "cite", "must", "limits", "calc", "not_in_document", "since", "date", "must_not",
               "kind", "basis", "work", "by", "group"}
    with open("test_questions.json", encoding="utf-8") as f:
        old = {q["id"] for q in json.load(f)["questions"]}
    with open("answer_questions.json", encoding="utf-8") as f:
        old |= {q["id"] for q in json.load(f)["questions"]}
    assert not set(ids) & old
    for q in qs:
        n = int(q["id"][1:3])
        assert set(q) <= allowed and q["by"] == "Animesh" and q["doc"] == suffix[q["id"][3]], q["id"]
        assert n in groups[q["group"]], q["id"]
        assert q["kind"] and (q.get("cite") or q.get("not_in_document")), q["id"]
        assert not (q.get("not_in_document") and q.get("must")), q["id"]      # never scored: would mislead
        assert len({x["q"] for x in qs if x["id"][1:3] == q["id"][1:3]}) == 1  # the same question on each wording


def test_a_file_that_is_not_held_out_is_not_called_so(tmp_path, monkeypatch, capsys):
    # reading_questions.json was written by Claude to check readings; its results were named held_out_answers_
    # (2026-12-01): a file saying "held_out": false keeps its own name
    import llm
    from langchain_core.messages import AIMessage
    from policy_factory import digit_style
    d = json.load(open("reading_questions.json", encoding="utf-8"))
    assert d["held_out"] is False and len(d["questions"]) == 15
    assert all(q["by"] == "Claude" and q["cite"] and q["must"] for q in d["questions"])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "documents").mkdir()
    digit_style(str(tmp_path / "documents" / "synth.pdf"))
    qs = {"held_out": False, "questions": [{"id": "r1", "doc": "synth", "q": "Is cataract covered?",
                                            "cite": ["C.I.3"], "must": [["25%"]]}]}
    (tmp_path / "reading_questions.json").write_text(json.dumps(qs), encoding="utf-8")

    class Says:
        def invoke(self, messages):
            return AIMessage(content="This document does not mention it.")
    monkeypatch.setattr(llm, "get_llm", lambda tools=None: Says())
    assert eval_answers.main(["--questions", "reading_questions.json", "--bm25-only"]) in (0, 1)
    saved = sorted(p.name for p in (tmp_path / "results").iterdir())
    assert saved and all(n.startswith("reading_questions_answers_") for n in saved), saved


def test_the_questions_claude_wrote():
    # written by Claude on 2026-12-01 at Animesh's request, before looking anything up: 16 questions on the
    # ten listed wordings, one or two each, three of them ones a wording may not say; not independent
    with open("heldout_claude.json", encoding="utf-8") as f:
        d = json.load(f)
    qs = d["questions"]
    assert "held_out" not in d and "not independent" in d["about"] and "no longer held out" in d["about"]
    assert [q["id"] for q in qs] == [f"c{n:02d}" for n in range(1, 17)]
    with open("documents.json", encoding="utf-8") as f:
        # the ten listed when the questions were written; National, listed on 2026-12-02, has none
        listed = {x["key"] for x in json.load(f) if x.get("checked") and x["checked"] <= "2026-12-01"}
    per_doc = {doc: sum(q["doc"] == doc for q in qs) for doc in listed}
    assert set(per_doc.values()) <= {1, 2} and len(listed) == 10, per_doc
    allowed = {"id", "doc", "q", "cite", "must", "limits", "calc", "not_in_document", "must_not", "kind",
               "basis", "work", "by", "group"}
    for q in qs:
        assert set(q) <= allowed and q["by"] == "Claude" and q["kind"], q["id"]
        assert q["group"] in ("your own policy", "may not say (step 2)"), q["id"]
        assert not (q.get("not_in_document") and q.get("must")), q["id"]
        assert q.get("not_in_document") or q.get("must"), q["id"]
    assert sum(q["group"] == "may not say (step 2)" for q in qs) == 3
    assert [q["id"] for q in qs if q.get("not_in_document")] == ["c02", "c04", "c10"]


def test_the_sheet_says_when_review_txt_is_of_other_questions(tmp_path, monkeypatch, capsys):
    # 2026-12-01: results/review.txt of an earlier file was kept, and the sheet said "already listed there"
    import check_questions
    monkeypatch.chdir(tmp_path)
    (tmp_path / "q.json").write_text('{"questions": []}', encoding="utf-8")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "review.txt").write_text("x01 = OK\n", encoding="utf-8")
    check_questions.main(["--questions", "q.json", "--sheet", "results/sheet.md"])
    assert "does not list" not in capsys.readouterr().out                  # no questions: nothing missing
    monkeypatch.setattr(check_questions, "check", lambda qs, docs: [])
    monkeypatch.setattr(check_questions, "sheet", lambda qs, docs: "")
    import reader
    monkeypatch.setattr(reader, "read", lambda *a, **k: None)
    (tmp_path / "documents").mkdir()
    (tmp_path / "documents" / "a.pdf").write_bytes(b"")
    (tmp_path / "q.json").write_text('{"questions": [{"id": "c01", "doc": "a", "q": "?"}, '
                                     '{"id": "x01", "doc": "a", "q": "?"}]}', encoding="utf-8")
    check_questions.main(["--questions", "q.json", "--sheet", "results/sheet.md"])
    out = capsys.readouterr().out
    assert "does not list 1 of these questions" in out, out
    assert (tmp_path / "results" / "review.txt").read_text(encoding="utf-8") == "x01 = OK\n"
