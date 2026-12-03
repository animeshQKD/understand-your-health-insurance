"""agent.py with a scripted model (no keys, no network) on the synthetic policies: retrieval, the tool
loop, the checks, the one repair, and what the person sees."""
import re

import pytest
from langchain_core.messages import AIMessage

import agent
import ui_text
import checks
import reader
import search
from policy_factory import digit_style, uiic_style


class Scripted:
    """A stand-in model: returns the scripted replies in order (text, or ("calc", expression))."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def invoke(self, messages):
        self.seen.append(list(messages))
        r = self.replies.pop(0)
        if isinstance(r, tuple):
            name, arg = r if len(r) == 2 else ("calculate", r[0])
            key = {"calculate": "expression", "search_document": "query", "read_clause": "ref"}.get(name, "expression")
            return AIMessage(content="", tool_calls=[{"name": name, "args": {key: arg},
                                                      "id": f"c{len(self.seen)}"}])
        return AIMessage(content=r)


@pytest.fixture(scope="module")
def digit(tmp_path_factory):
    doc = reader.read(digit_style(str(tmp_path_factory.mktemp("a") / "digit.pdf")), "D1", "digit")
    index = search.Index(embeddings=search.HashEmbeddings())
    index.add(doc)
    return index


@pytest.fixture(scope="module")
def uiic(tmp_path_factory):
    doc = reader.read(uiic_style(str(tmp_path_factory.mktemp("u") / "uiic.pdf")), "D1", "uiic")
    index = search.Index(embeddings=search.HashEmbeddings())
    index.add(doc)
    return index


def pid(index, ref, kind="clause"):
    return next(p.id for p in index.passages if p.ref == ref and p.kind == kind)


def table_id(index):
    return next(p.id for p in index.passages if p.kind == "table")


Q_CATARACT = "Is cataract surgery covered, and up to how much?"


def good_cataract(index):
    return (f"Yes, cataract treatment is covered up to 25% of the sum insured or Rs.40,000 per eye, whichever "
            f"is lower [{pid(index, 'C.I.2')}].\n\n{checks.CONDITIONS_HEAD}\n"
            f"- Cataract is in the list of conditions with a 24 months waiting period [{pid(index, 'D.I.2')}].")


def test_retrieval_gives_the_clause_and_its_limits(digit):
    _hits, context = agent.retrieve_context(digit, Q_CATARACT)
    groups = {p.ref or p.kind: g for g, p in context}
    assert groups["C.I.2"] == "found"
    assert groups["D.I.2"] == "limit"                 # the waiting period that lists cataract
    assert sum(len(p.text) for _g, p in context) <= agent.MAX_CONTEXT_CHARS
    text = agent.context_text(context, {})
    assert "CONDITIONS AND EXCLUSIONS" in text and f"[{pid(digit, 'C.I.2')}] (Clause C.I.2 · Cataract Treatment" in text


def test_plans_and_templates_in_the_context(uiic):
    _hits, context = agent.retrieve_context(uiic, "What is the sub-limit for cataract?")
    labels = [agent.label(p, {}) for _g, p in context]
    assert any(lab.startswith("Clause III.A.1.2") and "applies to plans: Gold, Senior Citizen" in lab for lab in labels)
    assert all(p.kind != "template" for _g, p in context)


def test_a_good_answer_is_not_repaired(digit):
    llm = Scripted(good_cataract(digit))
    state = agent.ask(Q_CATARACT, digit, llm)
    assert state["result"].verdict == "ok", state["result"].to_text()
    assert not state.get("repaired") and len(llm.seen) == 1
    system, human = llm.seen[0][0].content, llm.seen[0][1].content
    assert "Never do arithmetic" in system and human.endswith(f"Question: {Q_CATARACT}")
    md, sources = agent.render(state)
    assert md.startswith("Yes, cataract treatment is covered") and " [1]." in md and " [2]." in md
    assert "⚠️" not in md
    assert sources.startswith("**[1]** Clause C.I.2 · Cataract Treatment · p. 1")
    assert sources.endswith(f"*{agent.DISCLAIMER}*")


def test_a_wrong_answer_is_repaired_once(digit):
    wrong = good_cataract(digit).replace("Rs.40,000", "Rs.50,000")
    llm = Scripted(wrong, good_cataract(digit))
    state = agent.ask(Q_CATARACT, digit, llm)
    assert state["repaired"] and state["first_answer"] == wrong
    assert state["first_result"].verdict == "problems" and state["result"].verdict == "ok"
    repair_request = llm.seen[1][-1].content
    assert "Rs.50,000" in repair_request and "40,000" in repair_request


def test_a_problem_left_after_the_repair_is_shown_not_removed(digit):
    advice = good_cataract(digit) + "\nYou should claim it at once [" + pid(digit, "C.I.2") + "]."
    llm = Scripted(advice, advice)
    state = agent.ask(Q_CATARACT, digit, llm)
    assert state["repaired"] and len(llm.seen) == 2               # one repair, no more
    assert [f.check for f in state["result"].findings if f.severity == "high"] == ["advice"]
    md, _ = agent.render(state)
    assert ("You should claim it at once [1]. ⚠️ *Not confirmed by the check: this sentence goes beyond explaining "
            "the document; check it in the document.*") in md
    assert "D1-p" not in md                                       # no passage id for the person
    assert state["answer"] == advice                              # never changed by code


def test_uncited_sentence_and_missing_conditions_part(digit):
    bare = "Yes, cataract is covered up to Rs.40,000 per eye."
    llm = Scripted(bare, good_cataract(digit))
    state = agent.ask(Q_CATARACT, digit, llm)
    first = sorted({f.check for f in state["first_result"].findings if f.severity == "high"})
    assert first == ["conditions-part", "uncited"]
    assert state["result"].verdict == "ok"


def test_the_calculator_tool_loop(digit):
    q = "My sum insured is Rs. 3,00,000. How much room rent is paid per day?"
    c11 = pid(digit, "C.I.1")
    final = (f"Room rent is paid up to 2% of the sum insured, with a maximum of Rs.5000 per day [{c11}]. "
             f"2% of ₹3,00,000 is ₹6,000, worked out by the calculator, so the limit of Rs.5000 per day applies "
             f"[{c11}].\n\n{checks.CONDITIONS_HEAD}\n- None found in the passages given.")
    llm = Scripted(("percent_of(2, 300000)",), final)
    state = agent.ask(q, digit, llm)
    assert [c["result"]["value"] for c in state["calls"]] == [6000]
    assert state["result"].verdict == "ok", state["result"].to_text()
    assert llm.seen[1][-1].type == "tool" and '"value": 6000' in llm.seen[1][-1].content
    _md, sources = agent.render(state)
    assert "**Worked out by the calculator:** 2% of 3,00,000 = 6,000" in sources


def test_a_calculator_input_not_in_the_document_is_caught(digit):
    q = "How much room rent is paid per day?"
    c11 = pid(digit, "C.I.1")
    final = (f"2% of ₹4,00,000 is ₹8,000, worked out by the calculator [{c11}].\n\n{checks.CONDITIONS_HEAD}\n"
             f"- None found in the passages given.")
    llm = Scripted(("percent_of(2, 400000)",), final, final)
    state = agent.ask(q, digit, llm)
    assert "calculator-input" in {f.check for f in state["result"].findings}


def test_unknown_tool_and_too_many_rounds(digit):
    calls = [("search_web", "x"), ("search_document", "premium")] + [("1+1",)] * (agent.MAX_TOOL_ROUNDS - 1)
    text = "This document does not say what the premium is."
    llm = Scripted(*calls, text)
    state = agent.ask("What is the premium?", digit, llm)
    assert state["calls"][0]["result"]["error"].startswith("there is no tool 'search_web'")
    assert llm.seen[-1][-1].content == "Write the answer now, without further tool calls."
    assert state["answer"] == text and state["result"].verdict == "ok", state["result"].to_text()


def test_nothing_found_asks_no_model():
    llm = Scripted()
    state = agent.ask("Is cataract covered?", search.Index(), llm)
    assert state["answer"] == agent.NOTHING_FOUND and llm.seen == []


def test_a_citation_of_a_passage_not_given(digit):
    _h, context = agent.retrieve_context(digit, Q_CATARACT)
    given = {p.id for _g, p in context}
    other = next(p.id for p in digit.passages if p.id not in given)
    r = agent.check_answer(f"Cataract is covered [{other}].", context, {p.id for p in digit.passages},
                           "What is cataract?", [])
    assert [f.check for f in r.findings if f.severity == "high"] == ["citation"]


def test_thinking_is_removed():
    assert agent._text(AIMessage(content="<think>let me see</think>The answer [D1-p1-1].")) == "The answer [D1-p1-1]."


def test_ask_py_end_to_end_with_a_scripted_model(tmp_path, monkeypatch, capsys):
    import ask
    import llm
    path = digit_style(str(tmp_path / "digit.pdf"))
    doc = reader.read(path, "D1")
    c12 = next(p.id for p in doc.passages if p.ref == "C.I.2")
    d12 = next(p.id for p in doc.passages if p.ref == "D.I.2")
    answer = (f"Yes, cataract treatment is covered up to 25% of the sum insured or Rs.40,000 per eye, whichever "
              f"is lower [{c12}].\n\n{checks.CONDITIONS_HEAD}\n- Cataract has a 24 months waiting period [{d12}].")
    monkeypatch.setattr(llm, "get_llm", lambda tools: Scripted(answer))
    assert ask.main([path, Q_CATARACT, "--bm25-only"]) == 0
    out = capsys.readouterr().out
    assert "=== answer\nYes, cataract treatment is covered" in out and "=== check: OK" in out
    assert "tool calls: none" in out and agent.DISCLAIMER in out


def test_ask_py_without_a_model(tmp_path, monkeypatch, capsys):
    import ask
    import llm

    def none(tools):
        raise RuntimeError("No LLM configured.")
    monkeypatch.setattr(llm, "get_llm", none)
    assert ask.main([digit_style(str(tmp_path / "d.pdf")), "Is cataract covered?", "--bm25-only"]) == 1
    assert "No LLM configured." in capsys.readouterr().out
    assert ask.main([str(tmp_path / "missing.pdf"), "x"]) == 1


@pytest.mark.parametrize("sentence, advice", [
    ("You should claim it at once [D1-p1-1].", True),
    ("I recommend that you go to court [D1-p1-1].", True),
    ("Your claim will be paid within 30 days [D1-p1-1].", True),
    ("You could sue the insurer [D1-p1-1].", True),
    ("You must inform the insurer within 24 hours of an emergency admission [D1-p1-1].", False),
    ("You have to pay 5% of every claim yourself [D1-p1-1].", False),
    ("The claim is paid only after the waiting period [D1-p1-1].", False),
])
def test_advice(sentence, advice):
    found = [f.check for f in checks.check_form(sentence, {"D1-p1-1"})]
    assert ("advice" in found) is advice



# ---------------------------------------------------------------- after the first run with a real model (2026-11-23)

def test_tidy_citations_moves_a_citation_written_after_the_full_stop():
    a = "Covered up to Rs.40,000 per eye. [D1-p11-3, D1-p33-1] The amount depends on it. [D1-p11-3]"
    assert agent.tidy_citations(a) == ("Covered up to Rs.40,000 per eye [D1-p11-3, D1-p33-1]. The amount depends "
                                       "on it [D1-p11-3].")
    assert agent.tidy_citations("This document does not say whether it is covered. [no id]") == \
        "This document does not say whether it is covered."
    assert agent.tidy_citations("Covered [D1-p1-1].") == "Covered [D1-p1-1]."


def test_rs_does_not_end_a_sentence(digit):
    c11 = pid(digit, "C.I.1")
    a = (f"Room rent is paid up to 2% of the sum insured, with a maximum of Rs. 5000 per day [{c11}].\n\n"
         f"{checks.CONDITIONS_HEAD}\n- None found in the passages given.")
    _h, context = agent.retrieve_context(digit, "How much room rent is paid per day?")
    r = agent.check_answer(a, context, {p.id for p in digit.passages}, "How much room rent is paid per day?", [])
    assert r.verdict == "ok", r.to_text()


def test_the_summary_does_not_contradict_the_verdict(digit):
    _h, context = agent.retrieve_context(digit, Q_CATARACT)
    r = agent.check_answer("Cataract is covered up to Rs.40,000 per eye.", context, set(), "What is cataract?", [])
    assert r.verdict == "problems" and r.summary.startswith("1 problem. ")


def test_the_count_of_problems_is_the_count_of_warnings_shown(digit):
    # two amounts of one sentence that no clause gives: two findings, one warning; "3 problems" was shown
    # under two warnings (2026-11-30, SBI co-payment)
    c12 = pid(digit, "C.I.2")
    a = f"Cataract is limited to Rs.47,000 or Rs.83,000 per eye [{c12}]. It is a waiting period."
    _h, context = agent.retrieve_context(digit, Q_CATARACT)
    r = agent.check_answer(a, context, {p.id for p in digit.passages}, "What is cataract?", [])
    high = [f for f in r.findings if f.severity == "high"]
    md, _ = agent.render({"answer": a, "context": context, "calls": [], "result": r})
    assert len(high) == 3 and md.count("⚠️") == 2, (r.to_text(), md)
    assert r.summary.startswith("2 problems. ") and r.stats["problems_shown"] == 2
    assert ui_text.summary(r, "bn").startswith(ui_text.t("summary_problems", "bn", n=2))


def test_a_warning_follows_its_sentence(digit):
    c12 = pid(digit, "C.I.2")
    a = f"Cataract is covered up to Rs.40,000 per eye. It is limited to 25% of the sum insured [{c12}]."
    _h, context = agent.retrieve_context(digit, Q_CATARACT)
    state = {"answer": a, "context": context, "calls": [],
             "result": agent.check_answer(a, context, set(), "What is cataract?", [])}
    md, _ = agent.render(state)
    assert md.startswith("Cataract is covered up to Rs.40,000 per eye. ⚠️ *Not confirmed by the check: this sentence "
                         "cites no clause; check it in the document.*")
    assert md.endswith("It is limited to 25% of the sum insured [1].")


def test_search_document_gives_new_passages_that_may_then_be_cited(digit):
    q = "What happens if I hide information?"
    _h, first = agent.retrieve_context(digit, q)
    given = {p.id for _g, p in first}
    query = "disclosure of information void"
    new = next(h.passage for h in digit.search(query, k=4 + len(given)) if h.passage.id not in given)
    # the passage found is not about disclosure in this synthetic wording, so the sentence does not name the
    # question's topic: check_topic would rightly flag a sentence about "information" citing it (2026-12-01)
    final = f"The document gives a passage on this [{new.id}]."
    llm = Scripted(("search_document", query), final)
    state = agent.ask(q, digit, llm)
    returned = [x["id"] for x in state["calls"][0]["result"]["passages"]]
    assert returned[0] == new.id and not set(returned) & given
    assert new.id in {p.id for _g, p in state["context"]}
    assert state["result"].verdict == "ok", state["result"].to_text()


def test_read_clause(uiic):
    assert [p.ref for p in agent.clause_passages(uiic, "III.A.1.i")][:1] == ["III.A.1"]     # an item of III.A.1
    assert {p.ref for p in agent.clause_passages(uiic, "Clause IV.A")} == {"IV.A.1", "IV.A.2"}
    assert agent.clause_passages(uiic, "Z.9") == []
    c = next(p for p in uiic.passages if p.ref == "III.A.1.1")
    llm = Scripted(("read_clause", "III.A.1"),
                   f"Proportionate payment applies when the room costs more than the limit [{c.id}].")
    state = agent.ask("Explain the proportionate clause", uiic, llm)
    assert state["calls"][0]["result"]["passages"][0]["label"].startswith("Clause III.A.1 ·")


def test_not_in_the_document_only_after_looking_again(digit):
    q = "Does the policy pay for a gym membership?"
    llm = Scripted("This document does not say anything about a gym membership.",
                   ("search_document", "gym fitness membership"),
                   "This document does not say anything about a gym membership.")
    state = agent.ask(q, digit, llm)
    assert [f.check for f in state["first_result"].findings] == ["looked-again"]
    assert state["repaired"] and state["result"].verdict == "ok", state["result"].to_text()


def test_the_asking_part_of_the_question_is_searched_too():
    assert agent._asked("My sum insured is Rs. 5,00,000. How much room rent is paid per day?") == \
        "How much room rent is paid per day?"
    assert agent._asked("Is cataract covered?") == "Is cataract covered?"


def test_the_model_sees_the_headings_above_a_passage(uiic):
    p = next(p for p in uiic.passages if p.ref == "IV.A.1")
    lab = agent.model_label(p, {})
    assert "under: IV. EXCLUSIONS > A. Waiting Periods (Only Applicable for Gold & Senior Citizen Plans)" in lab


# ---------------------------------------------------------------- after eval_answers.py, 2026-11-24

def test_the_persons_own_details_need_no_second_search(digit):
    q = "Is cataract surgery covered, and up to how much?"
    _h, context = agent.retrieve_context(digit, q)
    c12 = pid(digit, "C.I.2")
    d12 = pid(digit, "D.I.2")
    a = (f"Cataract treatment is covered up to 25% of the sum insured or Rs.40,000 per eye, whichever is lower "
         f"[{c12}]. If you tell me your sum insured, I can work out the amount.\n\n{checks.CONDITIONS_HEAD}\n"
         f"- Cataract has a 24 months waiting period [{d12}].")
    r = agent.check_answer(a, context, {p.id for p in digit.passages}, q, [])
    assert r.verdict == "ok", r.to_text()                     # the question to the person needs no citation
    assert not checks.says_not_in_document("The document does not give your sum insured.")
    assert not checks.says_not_in_document("The document does not say which plan you hold.")
    assert checks.says_not_in_document("The document does not say whether dental treatment is covered.")


def test_passages_is_not_a_word_for_the_person(digit):
    _h, context = agent.retrieve_context(digit, Q_CATARACT)
    c12 = pid(digit, "C.I.2")
    a = f"The passages given do not show the sum insured [{c12}].\n\n{checks.CONDITIONS_HEAD}\n- None found in the passages given."
    r = agent.check_answer(a, context, set(), "What is cataract?", [])
    assert sorted(f.check for f in r.findings if f.severity == "high") == ["looked-again", "passages-word"]


@pytest.mark.parametrize("answer, check, text", [
    ("1% of ₹5,00,000 is ₹5,000 [calculate], so the limit is ₹5,000 per day [D1-p1-1].", "citation-form", "[calculate]"),
    ("- D1-p1-1: the disease is excluded for 36 months [D1-p1-1].", "citation-form", "D1-p1-1"),
    ("It is covered if declared and accepted by us [D1-p1-1].", "wording", "us"),
    ("We will pay up to Rs. 2500 [D1-p1-1].", "wording", "We"),
])
def test_marks_the_person_must_not_see(answer, check, text):
    found = [(f.check, f.text) for f in checks.check_form(answer, {"D1-p1-1"}) if f.check == check]
    assert found == [(check, text)]


@pytest.mark.parametrize("answer", [
    "It is covered if declared and accepted by the insurer [D1-p1-1].",
    "See [the insurer's website](https://example.com) for the list [D1-p1-1].",      # a link is not a citation
    "Up to 25% of the sum insured [D1-p1-1, D1-p1-1].",
])
def test_no_false_marks(answer):
    assert [f.check for f in checks.check_form(answer, {"D1-p1-1"})] == []


def test_hf_timeout_and_retries_from_the_environment(monkeypatch):
    import llm
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    m = llm.hf_chat_model("openai/gpt-oss-120b")
    assert (m.request_timeout, m.max_retries) == (45.0, 0)
    monkeypatch.setenv("HF_TIMEOUT", "30")
    monkeypatch.setenv("HF_RETRIES", "1")
    m = llm.hf_chat_model("openai/gpt-oss-120b")
    assert (m.request_timeout, m.max_retries) == (30.0, 1)



def test_every_check_has_a_plain_warning():
    import inspect
    names = set(re.findall(r'_finding\(\s*"([a-z\-]+)"', inspect.getsource(checks)))
    names |= set(re.findall(r'_finding\(\s*"([a-z\-]+)"', inspect.getsource(agent)))
    assert names and names <= set(agent._FOR_THE_PERSON), names - set(agent._FOR_THE_PERSON)


# ---------------- a cited passage as the person reads it

def _p(text, path=(), kind="clause"):
    import reader
    return reader.Passage(id="D1-p1-1", doc="D1", page=1, last_page=1, kind=kind, clause="", ref="",
                          path=list(path), text=text)


def test_a_clause_keeps_its_heading_and_list_items_on_their_own_lines():
    p = _p("10.1. Disclosure of Information\nThe Policy shall be void in the event of\nmisrepresentation.\n"
           "a) Expenses for *items* listed\nin Annexure 1:\n(b) second\nii. third\n15.Piles and fistula\n- dash",
           path=["10. GENERAL", "10.1. Disclosure of Information"])
    assert agent.passage_markdown(p).split("  \n") == [
        "> **10\\.1. Disclosure of Information**",
        "> The Policy shall be void in the event of misrepresentation.",     # the PDF's wrapping undone
        "> a) Expenses for \\*items\\* listed in Annexure 1:",            # no emphasis from the text
        "> (b) second", "> ii. third", "> 15\\.Piles and fistula", "> \\- dash"]


def test_a_definition_wrapped_after_its_first_line_is_one_paragraph():
    p = _p("37. Room Rent\nmeans the amount charged.", path=["A. Definitions", "37. Room Rent"])
    assert agent.passage_markdown(p) == "> 37\\. Room Rent means the amount charged."
    # a number that only wraps onto a new line does not start one
    assert agent.passage_markdown(_p("paid within\n30 days of the claim")) == "> paid within 30 days of the claim"


def test_a_table_is_shown_as_a_table():
    p = _p("(Applicable only for Gold)\nSurgery | Limit\nCataract | Rs. 40,000 per eye\nHernia", kind="table")
    assert agent.passage_markdown(p) == ("**(Applicable only for Gold)**\n\n| Surgery | Limit |\n|---|---|\n"
                                         "| Cataract | Rs. 40,000 per eye |\n| Hernia |   |")   # no line is lost
    p = _p("A | B | C\n1 | 2", kind="table")                    # a short row is padded
    assert agent.passage_markdown(p).splitlines()[-1] == "| 1 | 2 |   |"


def test_every_word_of_a_passage_is_shown():
    import re
    import reader
    from policy_factory import digit_style, icici_style, uiic_style
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        for make in (digit_style, uiic_style, icici_style):
            doc = reader.read(make(os.path.join(d, "p.pdf")))
            for p in doc.passages:
                shown = re.sub(r"[\\*|>\-\s]", "", agent.passage_markdown(p))
                assert shown == re.sub(r"[\\*|>\-\s]", "", p.text), p.id


def test_a_symbol_font_bullet_is_shown_as_a_bullet():
    p = _p("\uf0b7 Policy number; \uf0b7 Your Name;")
    assert agent.passage_markdown(p) == "> • Policy number; • Your Name;"


# ---------------------------------------------------------------- how much will be paid; "whichever" (2026-11-30)

SBI_C1 = ("a) Room rent and boarding expenses as provided by the Hospital/Nursing home subject to below limits "
          "• 1% of base Sum Insured OR • Single private Air-Conditioned room OR • At actuals up to Sum Insured")


@pytest.mark.parametrize("sentence, flagged", [
    # the answers to "will the policy cover 100% of a 4 lakh bill?" (SBI Arogya Supreme, 2026-11-30)
    ("If you have not opted for co-payment, the insurer would pay the full amount, subject only to the overall "
     "10 lakh limit [D1-p1-1].", True),
    ("So a 4 lakh bill is within the limit and could be paid in full if no cost-sharing applies [D1-p1-1].", True),
    ("Room rent is fully covered up to the Sum Insured [D1-p1-1].", True),
    ("The policy covers 100% of the hospital bill [D1-p1-1].", True),
    # what the clauses provide, with their limits: not a verdict on a claim
    ("Room rent is paid up to 1% of the base Sum Insured a day [D1-p1-1].", False),
    ("The insurer will pay 100% of Sum Insured for a listed major illness [D1-p1-1].", False),
    ("The document does not say that the full amount of a bill is paid.", False),
])
def test_a_sentence_that_says_how_much_will_be_paid(sentence, flagged):
    found = [f.check for f in checks.check_form(sentence, {"D1-p1-1"}, texts={"D1-p1-1": SBI_C1})]
    assert ("payment" in found) is flagged, found


def test_the_cited_clause_s_own_words_about_payment_are_not_flagged():
    text = ("The Policyholder shall be entitled to a refund of the premium paid subject only to a deduction of a "
            "proportionate risk premium for the period of cover.")
    answer = "A refund of the premium is paid subject only to a deduction of a proportionate risk premium [D1-p1-1]."
    assert [f.check for f in checks.check_form(answer, {"D1-p1-1"}, texts={"D1-p1-1": text})] == []


def test_whichever_is_less_must_be_the_clause_s_own():
    wrong = ("Room rent is limited to 1% of the base Sum Insured, a single private room or actual expenses, "
             "whichever is less [D1-p1-1].")
    found = checks.check_form(wrong, {"D1-p1-1"}, texts={"D1-p1-1": SBI_C1})
    assert [(f.check, f.text) for f in found] == [("whichever", "whichever is less")]
    star = "Expenses will be considered in proportion to the room rent limit or actuals whichever is less."
    right = "Expenses are considered in proportion to the room rent limit or actuals, whichever is less [D1-p1-1]."
    assert checks.check_form(right, {"D1-p1-1"}, texts={"D1-p1-1": star}) == []
    assert checks.check_form(wrong, {"D1-p1-1"}) == []          # without the clauses' text, nothing to compare
    assert agent.person_warning(found[0]) == ('Not confirmed by the check: the clause cited does not say '
                                              '"whichever is less" or "whichever is higher"; check it in the '
                                              'document.')


@pytest.mark.parametrize("sentence, flagged", [
    # SBI C.1 joins its three limits with "OR"; it does not say which one applies (2026-11-30)
    ("Room rent is limited to the lowest of three things: 1% of the base Sum Insured, a single private room "
     "or actual costs [D1-p1-1].", True),
    ("Room rent is the lower of 1% of the Sum Insured and the actual charges [D1-p1-1].", True),
    ("It is the lesser of the limits [D1-p1-1].", True),
    ("A single private air-conditioned room is the highest grade of room covered [D1-p1-1].", False),
    ("Room rent is limited to 1% of the base Sum Insured, or a single private room, or actual costs "
     "[D1-p1-1].", False),
])
def test_the_lowest_of_is_whichever_is_less_in_other_words(sentence, flagged):
    found = [f.check for f in checks.check_form(sentence, {"D1-p1-1"}, texts={"D1-p1-1": SBI_C1})]
    assert ("whichever" in found) is flagged, found


def test_a_clause_that_says_the_lower_of_supports_whichever_is_less():
    clause = "The amount payable is the lower of the actual expenses or Rs. 10,000."
    answer = "It pays actual expenses or Rs. 10,000, whichever is less [D1-p1-1]."
    assert checks.check_form(answer, {"D1-p1-1"}, texts={"D1-p1-1": clause}) == []


def _sbi_c1(doc="D1"):
    """SBI Arogya Supreme's C.1, split over pages 8 and 9 (reader.MAX_CHARS), shortened."""
    path = ["C. HOSPITALIZATION COVERS", "1. In-patient Hospitalization Treatment:"]
    one = reader.Passage(f"{doc}-p8-5", doc, 8, 9, "clause", "1", "C.1", path,
                  text="1. In-patient Hospitalization Treatment:\na) Room rent subject to below limits\n"
                       "• 1% of base Sum Insured OR\nii. If You are admitted in an ICU category those specified in the Policy")
    two = reader.Passage(f"{doc}-p9-1", doc, 9, 9, "clause", "1", "C.1", path,
                  text="Schedule of this Policy, then proportionate deductions shall not be applicable.\n"
                       "v. Insured Person shall bear specified percentage of admissible Claim amount under each "
                       "and every Claim If Co-payment under Section E.6 is opted and specified in the Policy Schedule.")
    return one, two


QUOTE_E6 = ("\"Insured Person shall bear specified percentage of admissible Claim amount under each and every Claim "
            "If Co-payment under Section E.6 is opted and specified in the Policy Schedule\"")


def test_a_clause_number_in_another_passage_of_the_same_clause_is_supported():
    # 2026-11-30, SBI: the quotation is from C.1's second passage, cited by its first: it was flagged
    one, two = _sbi_c1()
    a = f"{checks.CONDITIONS_HEAD}\n- {QUOTE_E6} [{one.id}]."
    r = agent.check_answer(a, [("found", one), ("found", two)], {one.id, two.id}, "What is my room rent limit?", [])
    assert [f.check for f in r.findings if f.severity == "high"] == [], r.to_text()
    # the same clause number of another document is another clause
    other = _sbi_c1("D2")[1]
    r = agent.check_answer(a, [("found", one), ("found", other)], {one.id, other.id}, "What is my room rent limit?", [])
    assert {"clause", "quote"} <= {f.check for f in r.findings}, r.to_text()


def test_a_clause_split_over_passages_is_shown_whole_under_one_number():
    one, two = _sbi_c1()
    other = reader.Passage("D1-p14-7", "D1", 14, 14, "clause", "6", "E.6", ["E. OPTIONAL COVERS", "6. Co-Payment"],
                    text="6. Co-Payment\nOn availing this option, 10% or 20% Co-Payment ...")
    ctx = [("found", one), ("found", other), ("found", two)]
    a = f"Room rent is 1% [{one.id}]. Co-payment is 10% [{other.id}]. {QUOTE_E6} [{two.id}][{one.id}]."
    md, src = agent.render({"answer": a, "context": ctx, "calls": [], "result": None})
    assert md == f"Room rent is 1% [1]. Co-payment is 10% [2]. {QUOTE_E6} [1]."
    assert src.count("**[") == 2 and "Clause C.1 · In-patient Hospitalization Treatment · pp. 8-9" in src
    flat = " ".join(src.split())
    assert "Section E.6 is opted" in flat and flat.index("1% of base Sum Insured") < flat.index("Section E.6")


@pytest.mark.parametrize("text, link", [
    ("refer the link-https://content.sbigeneral.in//uploads/c6a2844dd65446\n019b130ffbae1fa20f.pdf",
     "https://content.sbigeneral.in//uploads/c6a2844dd65446019b130ffbae1fa20f.pdf"),
    ("at https://www.bajajgeneralinsurance.com/download-documents/health-insurance/OMBUDSMAN-\nADDRESS.pdf",
     "https://www.bajajgeneralinsurance.com/download-documents/health-insurance/OMBUDSMAN-ADDRESS.pdf"),
    ("see https://www.manipalcigna.\ncom/downloads/claims", "https://www.manipalcigna.com/downloads/claims"),
    ("visit https://www.\nstarhealth.in/claims/#claim-process", "https://www.starhealth.in/claims/#claim-process"),
])
def test_a_web_address_broken_over_two_lines_is_joined(text, link):
    assert link in agent._join_urls(text)
    # in what the person sees, a clause and a table alike (2026-11-30: the first fix joined the text, but
    # the clause was laid out from the text before it, and the link in the app was still half an address)
    for kind in ("clause", "table"):
        p = reader.Passage("D1-p22-1", "D1", 22, 22, kind, "3", "H.D.3", ["H. D.", "3. Portability"],
                           text="3. Portability\nFor Detailed Guidelines on Portability, kindly " + text)
        assert link in agent.passage_markdown(p).replace("\\", ""), agent.passage_markdown(p)


@pytest.mark.parametrize("text", [
    "https://bimabharosa.irdai.gov.in/\nE.1.9. Grievance",      # a whole address, then a clause
    "www.hdfcergo.com.\n16. Renewal",                          # then a list item
    "www.hdfcergo.com.\nl. Free look",
    "https://www.cioins.co.in/ombudsman.\nThe Ombudsman",       # then a word
    "final-gro-mapping.pdf.\nlf the",
])
def test_a_whole_web_address_is_not_joined_to_the_next_line(text):
    assert agent._join_urls(text) == text


def test_the_instructions_ask_for_what_shortens_a_waiting_period_and_say_what_was_searched():
    # 2026-11-30: two answers about SBI's waiting periods left out the parts of the same clauses that shorten or
    # lift them; "None found in the document." said more than the app knows
    assert "shortens, lifts or ends its waiting period or limit" in agent.SYSTEM
    assert f'"- {checks.NONE_FOUND}"' in agent.SYSTEM and "in the document." not in checks.NONE_FOUND
    assert ui_text.t("none_found", "en") == checks.NONE_FOUND
    # the checks still read it as the line of a conditions part, not as "the document does not say"
    a = f"Portability is a transfer of credits [D1-p3-1].\n\n{checks.CONDITIONS_HEAD}\n- {checks.NONE_FOUND}"
    assert not checks.says_not_in_document(a)


def test_the_instructions_ask_for_every_limit_a_table_gives():
    # 2026-12-01: asked for Star Red Carpet's limit for "all other major surgeries" on a 10 lakh floater, an
    # answer gave 2,75,000 "per person per policy period" and left out the table's 4,50,000 per policy period
    assert "give every one, each with what its column says it limits" in agent.SYSTEM
    assert "a limit per person and a limit per policy" in agent.SYSTEM


def test_a_word_broken_at_a_hyphen_over_two_passages_is_one_word():
    # SBI H.A.I (2026-11-30): "... on grounds of non-" | "disclosure, misrepresentation ..."; quoted word for
    # word, it was flagged, and the clause showed "non- disclosure"
    path = ["H. GENERAL TERMS", "I. Condition Precedent to the contract"]
    one = reader.Passage("D1-p17-7", "D1", 17, 17, "clause", "I", "H.A.I", path,
                         text="d. Moratorium Period After completion of sixty continuous months of coverage, no Policy "
                              "and claim shall be\ncontestable by the Insurer on grounds of non-")
    two = reader.Passage("D1-p17-8", "D1", 17, 17, "clause", "I", "H.A.I", path,
                         text="disclosure, misrepresentation, except on grounds of established fraud.")
    q = ("\"no Policy and claim shall be contestable by the Insurer on grounds of non-disclosure, misrepresentation, "
         "except on grounds of established fraud\"")
    a = f"{checks.CONDITIONS_HEAD}\n- {q} [{one.id}]."
    r = agent.check_answer(a, [("limit", one), ("limit", two)], {one.id, two.id}, "Can a claim be refused?", [])
    assert "quote" not in [f.check for f in r.findings], r.to_text()
    _md, src = agent.render({"answer": a, "context": [("limit", one), ("limit", two)], "calls": [], "result": r})
    assert "non-disclosure, misrepresentation" in src and "non- disclosure" not in src


def test_an_empty_conditions_part_goes_when_the_question_is_not_about_cover():
    body = "You apply to the new insurer at least 30 days before renewal [D1-p22-1]."
    a = f"{body}\n\n{checks.CONDITIONS_HEAD}\n- {checks.NONE_FOUND}"
    assert agent.without_empty_conditions(a, "How do I port this policy from another insurer?") == body
    assert agent.without_empty_conditions(f"{body}\n\n**{checks.CONDITIONS_HEAD}**\n- None found in the document.",
                                          "How do I port this policy?") == body
    # kept: a question about cover, or a part that lists something
    assert agent.without_empty_conditions(a, "Is cataract covered?") == a
    listed = f"{body}\n\n{checks.CONDITIONS_HEAD}\n- Apply 30 to 60 days before renewal [D1-p22-1]."
    assert agent.without_empty_conditions(listed, "How do I port this policy?") == listed
