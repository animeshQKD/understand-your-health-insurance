"""dates.py (the date tool and the dates of an answer), the date checks in checks.py, and the date tool in
the agent with a scripted model, on the synthetic Go Digit-style policy (no keys, no network)."""
import datetime

import pytest
from langchain_core.messages import AIMessage

import agent
import checks
import dates
import reader
import search
from policy_factory import digit_style

TODAY = datetime.date(2026, 11, 24)
SINCE = datetime.date(2025, 3, 1)


# ---------------- the tool

@pytest.mark.parametrize("start, kw, ends, after", [
    ("2025-03-01", {"months": 24}, "28 February 2027", "1 March 2027"),       # a policy year from 1 March
    ("2024-08-15", {"months": 36}, "14 August 2027", "15 August 2027"),
    ("2023-04-01", {"years": 4}, "31 March 2027", "1 April 2027"),
    ("2026-11-01", {"days": 30}, "30 November 2026", "1 December 2026"),
    ("2024-02-29", {"years": 1}, "27 February 2025", "28 February 2025"),     # no 29 February in 2025
    ("2025-01-31", {"months": 1}, "27 February 2025", "28 February 2025"),
    ("01/03/2025", {"months": "24"}, "28 February 2027", "1 March 2027"),     # day first; a number as text
])
def test_when_a_waiting_period_ends(start, kw, ends, after):
    r = dates.waiting_period_end(start, **kw, today=TODAY)
    assert (r["ends_on"], r["first_day_after"]) == (ends, after) and r["on"] == "24 November 2026"


def test_ended_by_a_date():
    r = dates.waiting_period_end("2025-03-01", months=24, today=TODAY)
    assert r["ended"] is False and r["working"] == ("24 months counted from 1 March 2025 (as day 1) end on "
                                                    "28 February 2027; on 24 November 2026 they have not ended yet")
    assert dates.waiting_period_end("2025-03-01", months=24, on_date="2027-02-28")["ended"] is False
    assert dates.waiting_period_end("2025-03-01", months=24, on_date="2027-03-01")["ended"] is True


@pytest.mark.parametrize("kw, message", [
    ({"start_date": "March 2025", "months": 24}, "start_date must be one date"),
    ({"start_date": "2025-03-01"}, "one unit only"),
    ({"start_date": "2025-03-01", "months": 24, "days": 30}, "one unit only"),
    ({"start_date": "2025-03-01", "months": 2.5}, "whole number"),
    ({"start_date": "2025-03-01", "months": "two"}, "whole number"),
    ({"start_date": "2025-03-01", "months": 121}, "more than 120 months"),
    ({"start_date": "2025-03-01", "days": 30, "on_date": "soon"}, "on_date must be one date"),
])
def test_inputs_the_tool_refuses(kw, message):
    r = dates.waiting_period_end(**kw, today=TODAY)
    assert set(r) == {"error"} and message in r["error"]


def test_dates_in_a_text():
    text = ("From 1st March 2025 to February 28, 2027; 01/03/2025, 2027-02-28 and 3 March, 2025. "
            "Not dates: March 2025, 24/36 months, Rs. 5.000, clause 4.1.1, 31/02/2025.")
    assert [(d.text, d.value.isoformat()) for d in dates.find_dates(text)] == [
        ("1st March 2025", "2025-03-01"), ("February 28, 2027", "2027-02-28"), ("01/03/2025", "2025-03-01"),
        ("2027-02-28", "2027-02-28"), ("3 March, 2025", "2025-03-03")]
    assert dates.parse_date(" 1 March 2025 ") == SINCE and dates.parse_date("01.03.2025") == SINCE
    assert dates.parse_date("1 March 2025 and 2 May 2025") is None and dates.parse_date("") is None


# ---------------- the checks

PASSAGES = {"D1-p2-1": "Excluded until the expiry of 24 months of continuous coverage. Revised on 1 April 2024.",
            "D1-p2-2": "Room rent up to 2% of the sum insured."}
QUESTION = "When can I claim for cataract?\n\nCovered continuously since: 1 March 2025 (2025-03-01)."


def call(start="2025-03-01", **kw):
    args = {"start_date": start, **(kw or {"months": 24})}
    return {"name": dates.NAME, "args": args, "result": dates.waiting_period_end(**args, today=TODAY)}


def high(r):
    return [f.check for f in r.findings if f.severity == "high"]


def test_a_date_from_the_tool_passes():
    answer = ("If your cover has been continuous since 1 March 2025, the 24-month waiting period ends on "
              "28 February 2027 [D1-p2-1].")
    r = checks.check(answer, PASSAGES, QUESTION, [call()])
    assert r.verdict == "ok", r.to_text()
    assert r.stats["dates_checked"] == 2 and "2 dates" in r.summary


def test_a_date_worked_out_by_the_model_is_caught():
    answer = "If your cover has been continuous since 1 March 2025, the waiting period ends on 1 March 2027 [D1-p2-1]."
    r = checks.check(answer, PASSAGES, QUESTION, [])
    assert high(r) == ["date"] and "1 March 2027" in r.findings[0].text
    assert agent.person_warning(r.findings[0]).startswith("Not confirmed by the check: this date was not worked out")


def test_a_date_in_the_cited_passage_passes():
    r = checks.check("The wording was revised on 1 April 2024 [D1-p2-1].", PASSAGES, "When was it revised?", [])
    assert r.verdict == "ok", r.to_text()


@pytest.mark.parametrize("c, what", [
    (call("2025-04-01"), "is not a date the person gave"),
    (call(months=36), "is not a period of the document"),
])
def test_the_date_tool_must_get_the_persons_date_and_the_documents_period(c, what):
    answer = f"The waiting period ends on {c['result']['ends_on']} [D1-p2-1]."
    r = checks.check(answer, PASSAGES, QUESTION, [c])
    assert high(r) == ["date-input"] and what in r.findings[0].message
    assert r.findings[0].text == c["result"]["ends_on"]


def test_two_years_is_the_24_months_of_the_document():
    c = call(years=2)
    r = checks.check(f"It ends on {c['result']['ends_on']} [D1-p2-1].", PASSAGES, QUESTION, [c])
    assert r.verdict == "ok", r.to_text()


# ---------------- a named benefit the cited passages do not name (a note)

def test_a_benefit_the_cited_passages_do_not_name_is_a_note():
    passages = {"D1-p8-1": "7. Cost of Health Check-up: up to 1% of the sum insured.",
                "D1-p8-2": "4. Ayurvedic treatment as an in-patient in an AYUSH Hospital."}
    answer = ("The cover includes in-patient hospitalisation, domiciliary hospitalisation and health check-ups "
              "[D1-p8-1]. Ayurvedic treatment is paid as an inpatient [D1-p8-2]. Room rent is paid [D1-p8-2].")
    notes = checks.check_terms(answer, passages, "Is a gym covered?")
    assert [(f.severity, f.message.split('"')[1]) for f in notes] == [
        ("low", "in-patient"), ("low", "domiciliary"), ("low", "room rent")]
    assert checks.check_terms("Room rent is paid [D1-p8-2].", passages, "How much room rent is paid?") == []
    assert checks.check_terms("Domiciliary care is paid.", passages) == []          # cites nothing: check_form


# ---------------- in the agent, with a scripted model

class Scripted:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def invoke(self, messages):
        self.seen.append(list(messages))
        r = self.replies.pop(0)
        if isinstance(r, dict):
            return AIMessage(content="", tool_calls=[{**r, "id": f"c{len(self.seen)}"}])
        return r if isinstance(r, AIMessage) else AIMessage(content=r)


@pytest.fixture(scope="module")
def digit(tmp_path_factory):
    doc = reader.read(digit_style(str(tmp_path_factory.mktemp("d") / "digit.pdf")), "D1", "digit")
    index = search.Index(embeddings=search.HashEmbeddings())
    index.add(doc)
    return index


def test_the_date_tool_in_the_agent(digit):
    d2 = next(p.id for p in digit.passages if p.ref == "D.I.2")
    q = "When will cataract surgery be covered?"
    final = (f"Cataract has a waiting period of 24 months [{d2}]. If your cover has been continuous since "
             f"1 March 2025, this waiting period ends on 28 February 2027 [{d2}].\n\n{checks.CONDITIONS_HEAD}\n"
             f"- Cataract has a 24 months waiting period [{d2}].")
    llm = Scripted({"name": dates.NAME, "args": {"start_date": "2025-03-01", "months": 24}}, final)
    state = agent.ask(q, digit, llm, covered_since=SINCE, today=TODAY)
    assert "Covered continuously since: 1 March 2025 (2025-03-01)." in llm.seen[0][1].content
    assert state["calls"][0]["result"]["ends_on"] == "28 February 2027"
    assert state["result"].verdict == "ok", state["result"].to_text()
    _md, sources = agent.render(state)
    assert ("**Worked out by the date tool:** 24 months counted from 1 March 2025 (as day 1) end on 28 February "
            "2027; on 24 November 2026 they have not ended yet.") in sources and agent.DATE_NOTE in sources


def test_a_date_the_model_works_out_is_repaired(digit):
    d2 = next(p.id for p in digit.passages if p.ref == "D.I.2")
    wrong = (f"If your cover has been continuous since 1 March 2025, the 24 months waiting period for cataract "
             f"ends on 1 March 2027 [{d2}].\n\n{checks.CONDITIONS_HEAD}\n- 24 months waiting period [{d2}].")
    right = wrong.replace("1 March 2027", "28 February 2027")
    llm = Scripted(wrong, {"name": dates.NAME, "args": {"start_date": "2025-03-01", "months": 24}}, right)
    state = agent.ask("When will cataract surgery be covered?", digit, llm, covered_since=SINCE, today=TODAY)
    assert [f.check for f in state["first_result"].findings if f.severity == "high"] == ["date"]
    assert "1 March 2027" in llm.seen[1][-1].content and state["result"].verdict == "ok"


def test_without_a_date_the_answer_may_ask_for_it(digit):
    d2 = next(p.id for p in digit.passages if p.ref == "D.I.2")
    answer = (f"Cataract has a waiting period of 24 months [{d2}]. If you give the date your cover started, I "
              f"can work out when this waiting period ends.\n\n{checks.CONDITIONS_HEAD}\n- 24 months [{d2}].")
    state = agent.ask("When will cataract surgery be covered?", digit, Scripted(answer), today=TODAY)
    assert state["result"].verdict == "ok", state["result"].to_text()
    assert "Covered continuously since" not in state["answer"]


def test_the_prompt_has_the_date_rule():
    system = " ".join(agent.SYSTEM.split())
    assert "Never work out a date yourself" in system and f"call `{dates.NAME}`" in system
    assert [t.name for t in agent.tools()] == ["calculate", dates.NAME, "search_document", "read_clause"]


def test_a_date_written_in_the_question_is_the_persons_date():
    q = "My policy started on 1 March 2025 and has been renewed every year. When does the 24 months period end?"
    answer = "If your cover has been continuous since 1 March 2025, it ends on 28 February 2027 [D1-p2-1]."
    r = checks.check(answer, PASSAGES, q, [call()])
    assert r.verdict == "ok", r.to_text()


# ---------------- 2026-11-24, the first real run with the date tool

def test_a_mark_with_an_id_and_other_words_keeps_the_ids():
    assert agent.tidy_citations("It is Rs. 5,000 [D1-p23-2, calculation].") == "It is Rs. 5,000 [D1-p23-2]."
    assert (agent.tidy_citations("It ends on 14 August 2027 [D1-p8-2, waiting_period_end result].")
            == "It ends on 14 August 2027 [D1-p8-2].")
    assert agent.tidy_citations("Both [D1-p1-1, D1-p2-3].") == "Both [D1-p1-1, D1-p2-3]."
    assert agent.tidy_citations("A [link](https://x.org) and [calculate].") == "A [link](https://x.org) and [calculate]."


def test_a_date_is_not_a_verdict_on_cover():
    w1 = ("If your cover has been continuous since 15 August 2024, the 36-month pre-existing disease waiting "
          "period will end on 14 August 2027, so coverage for diabetes will begin after that date [D1-p2-1].")
    form = checks.check_form(w1, ["D1-p2-1"], {"D1-p2-1"}, QUESTION)
    assert "advice" in [f.check for f in form]
    for fine in ("If your cover has been continuous since 1 March 2025, the 24-month waiting period for cataract "
                 "ends on 28 February 2027 [D1-p2-1].", "This waiting period has not ended yet [D1-p2-1].",
                 "The 48-month period is counted from the start of the first policy [D1-p2-1]."):
        assert "advice" not in [f.check for f in checks.check_form(fine, ["D1-p2-1"], {"D1-p2-1"}, QUESTION)]


def test_every_model_that_answered_a_call_is_named(digit):
    import llm
    d2 = next(p.id for p in digit.passages if p.ref == "D.I.2")
    final = (f"Cataract has a waiting period of 24 months [{d2}].\n\n{checks.CONDITIONS_HEAD}\n- 24 months [{d2}].")

    class First:                      # answers the first call, then is "rate limited"
        calls = 0

        def invoke(self, messages):
            First.calls += 1
            if First.calls > 1:
                raise RuntimeError("429 Too Many Requests")
            return AIMessage(content="", tool_calls=[{"name": "search_document", "args": {"query": "cataract"},
                                                      "id": "c1"}])

    class Second:
        def invoke(self, messages):
            return AIMessage(content=final)
    chain = llm.chain_providers([("HF main", First()), ("Groq", Second())])
    state = agent.ask("When will cataract surgery be covered?", digit, chain, today=TODAY)
    assert state["provider"] == "HF main, Groq"     # before 2026-11-24 only the last one was named (w1)


def test_must_not_fails_a_misreading():
    import eval_answers
    q = {"q": "When is my diabetes covered?", "must": [["48 month"]], "must_not": ["contracted after"]}
    state = {"answer": "It is 48 months, even if contracted after the policy [x].", "calls": [], "context": [],
             "result": checks.check("It is 48 months [x].", {}, "")}
    assert eval_answers.score(q, state)["facts"] is False
    state["answer"] = "It is 48 months [x]."
    assert eval_answers.score(q, state)["facts"] is True


# ---------------- 2026-11-25: a "not given" statement about one plan is not contradicted by other plans

PLAN_PASSAGES = {"D1-p9-1": "Waiting Periods (Only Applicable for Gold & Senior Citizen Plans). Expenses related "
                            "to the treatment of a pre-existing disease shall be excluded until the expiry of 48 "
                            "months of continuous coverage."}


def test_not_given_for_another_plan_is_not_a_contradiction():
    u3 = ("For the Gold and Senior Citizen plans, a pre-existing disease waiting period of 48 months applies "
          "[D1-p9-1]. This 48-month pre-existing disease waiting period is given for the Gold and Senior Citizen "
          "plans; the document does not give a pre-existing disease waiting period for the Platinum plan "
          "[D1-p9-1].")
    r = checks.check(u3, PLAN_PASSAGES, "After how long will my existing diabetes be covered?")
    assert "self-contradiction" not in [f.check for f in r.findings], r.to_text()


def test_not_given_for_the_same_plan_is_still_a_contradiction():
    bad = ("The document does not give a pre-existing disease waiting period for the Gold plan. "
           "For the Gold plan, a pre-existing disease waiting period of 48 months applies [D1-p9-1].")
    r = checks.check(bad, PLAN_PASSAGES, "After how long will my existing diabetes be covered?")
    assert "self-contradiction" in [f.check for f in r.findings], r.to_text()
    plain = ("The document does not give a pre-existing disease waiting period. "
             "A pre-existing disease waiting period of 48 months applies [D1-p9-1].")
    assert "self-contradiction" in [f.check for f in checks.check(plain, PLAN_PASSAGES, "").findings]


def test_the_plans_a_sentence_names():
    assert checks._plans("For the Gold and Senior Citizen plans, and the Platinum plan.") == {
        "gold", "senior citizen", "platinum"}
    assert checks._plans("Gold / Senior Citizen plans") == {"gold", "senior citizen"}
    assert checks._plans("The plan pays 1% of the sum insured.") == set()


def test_the_conditions_rule_keeps_declared_and_accepted():
    assert '"declared at the time of application and accepted" is not "declared"' in " ".join(agent.SYSTEM.split())


# ---------------- 2026-11-26: the first held-out run (66 questions); each test is a sentence it produced

P = {"D1-p17-6": {"text": "7.11. Dietary supplements and substances that can be purchased without prescription.",
                  "clause": "", "ref": "7.11"},
     "D1-p9-1": {"text": "Cumulative Bonus will be increased by 5% in respect of each claim free policy year. If a "
                         "claim is made in any particular year, the cumulative bonus accrued shall be reduced.",
                 "clause": "", "ref": "C.II"},
     "D1-p32-2": {"text": "Policy can be availed by persons between the age of 18 years and 65years, as Proposer.",
                  "clause": "", "ref": ""}}
IDS = list(P)


def _form(answer, question="Is it covered?"):
    return [f.check for f in checks.check_form(answer, IDS, IDS, question)]


def test_a_bullet_is_cited_once_at_its_end():
    cited = ("The bonus grows [D1-p9-1].\n\nConditions and exclusions found:\n- Cumulative Bonus will be increased "
             "by 5% in respect of each claim free policy year. If a claim is made, it is reduced [D1-p9-1].")
    assert "uncited" not in _form(cited)
    uncited = cited.replace(" [D1-p9-1].", ".", 2)
    assert _form(uncited).count("uncited") == 3


def test_us_inside_a_quotation_is_the_documents_word():
    assert "wording" not in _form('It says "excluded until 36 months after the first policy with us" [D1-p9-1].')
    assert "wording" in _form("It is excluded until 36 months after the first policy with us [D1-p9-1].")


def test_the_persons_own_number_is_not_a_duration_to_find():
    x16 = "The document does not say that a 70-year-old can be covered as an insured person [D1-p32-2]."
    r = checks.check(x16, P, "My father is 70. Can he buy this policy as the proposer?")
    assert "duration" not in [f.check for f in r.findings], r.to_text()
    r = checks.check(x16, P, "Can my father buy this policy as the proposer?")
    assert {"duration", "number"} & {f.check for f in r.findings}     # not his number: still flagged


def test_signing_in_the_documents_procedure_is_not_advice():
    assert "advice" not in _form("At discharge, the insured person has to verify and sign the discharge papers "
                                 "[D1-p9-1].")
    for advice in ("Sign the settlement letter [D1-p9-1].", "You should sign the form today [D1-p9-1].",
                   "Do not sign the discharge papers [D1-p9-1]."):
        assert "advice" in _form(advice), advice


def test_the_cited_clauses_own_label_is_not_a_figure():
    p13i = ("Conditions and exclusions found:\n- 7.11. Dietary supplements and substances that can be purchased "
            "without prescription [D1-p17-6].")
    r = checks.check(p13i, P, "What are the permanent exclusions?")
    assert "number" not in [f.check for f in r.findings], r.to_text()
    r = checks.check("- 7.12. Dietary supplements [D1-p17-6].", P, "")
    assert "number" in [f.check for f in r.findings]                  # not the cited clause's label


def test_notes_to_itself_are_caught():
    for leak in ("Let me reconsider which passages apply.", "Rule 5 says list every condition [D1-p9-1].",
                 "Hmm, the grace period itself [D1-p9-1]."):
        assert "reasoning" in _form(leak), leak
    assert "reasoning" not in _form("If you tell me your sum insured, I can work out the amount.")


def test_the_first_answer_is_kept_when_the_repair_is_worse(digit):
    d2 = next(p.id for p in digit.passages if p.ref == "D.I.2")
    first = (f"Cataract has a waiting period of 24 months [{d2}]. It is a common condition.\n\n"
             f"{checks.CONDITIONS_HEAD}\n- 24 months [{d2}].")
    worse = ("Let me reconsider which passages apply. Rule 5 says list every condition. Hmm, which ones apply? "
             "The grace period is a condition about payment.")
    state = agent.ask("When will cataract surgery be covered?", digit, Scripted(first, worse), today=TODAY)
    assert state["repaired"] and state["kept_first"] and state["answer"] == first
    assert [f.check for f in state["result"].findings if f.severity == "high"] == ["uncited"]
    better = first.replace(" It is a common condition.", "")
    state = agent.ask("When will cataract surgery be covered?", digit, Scripted(first, better), today=TODAY)
    assert state["repaired"] and not state.get("kept_first") and state["answer"] == better


def test_the_scorer_counts_the_persons_own_details_not_in_the_document():
    p01d = "This document does not say your own Sum Insured or your basis, because those are in your Policy Schedule."
    assert checks.says_not_in_document(p01d, personal=True) and not checks.says_not_in_document(p01d)


# ---------------- 2026-11-26: the second held-out run; each test is a sentence it produced

Q2 = {"D1-p7-2": {"text": "1.1 Note\ni. All day care treatments as per definition in Clause II.A.8 are covered.",
                  "clause": "1", "ref": "III.A.1.1"},
      "D1-p14-2": {"text": "6.3. Specified Disease/Procedure waiting period\ni. 24 Months waiting period\n"
                           "8.Benign prostate hypertrophy\n9.Cataract and age related eye ailments\n10.Gastric/ Duodenal Ulcer",
                   "clause": "6", "ref": "6.3"},
      "D1-p8-1": {"text": "D. EXCLUSIONS\nThe Company shall not be liable to make any payment under the policy, in "
                          "respect of any expenses incurred in connection with or in respect of:", "clause": "", "ref": "D"}}


def test_a_quote_that_copies_a_clause_number():
    p04u = 'Clause III.A.1.1 says "All day care treatments as per definition in Clause II.A.8 are covered" [D1-p7-2].'
    r = checks.check(p04u, Q2, "Are Daycare Procedures covered without sub-limits?")
    assert "quote" not in [f.check for f in r.findings], r.to_text()
    wrong = p04u.replace("II.A.8", "II.A.9")
    assert "quote" in [f.check for f in checks.check(wrong, Q2, "").findings]


def test_item_9_of_a_numbered_list_is_not_a_clause():
    p09i = '"Cataract and age related eye ailments" is listed as item 9 under the 24 months waiting period in clause 6.3 [D1-p14-2].'
    assert "clause" not in [f.check for f in checks.check(p09i, Q2, "Are there sub-limits?").findings]
    wrong = p09i.replace("item 9", "item 12")
    assert "clause" in [f.check for f in checks.check(wrong, Q2, "").findings]


def test_a_sentence_does_not_end_inside_a_quotation():
    p13d = ('It lists exclusions under the heading "D. EXCLUSIONS", which says the Company shall not be liable to make '
            'any payment [D1-p8-1].')
    assert len(checks.sentence_spans(p13d)) == 1
    assert "uncited" not in [f.check for f in checks.check_form(p13d, Q2.keys(), Q2.keys(), "What is excluded?")]
    two = 'It says "no payment." It also says more [D1-p8-1].'
    assert len(checks.sentence_spans(two)) == 2                  # the quotation closes: two sentences


def test_does_not_use_the_word_says_the_document_lacks_it():
    p13d = 'The document does not use the word "permanent" and does not mark any exclusion as permanent.'
    assert "uncited" not in [f.check for f in checks.check_form(p13d, Q2.keys(), Q2.keys(), "permanent exclusions?")]
    assert checks.says_not_in_document(p13d)


def test_the_passages_i_have():
    p08u = "The document does not mention PPE kits or syringes anywhere in the passages I have [D1-p8-1]."
    [f] = [f for f in checks.check_form(p08u, Q2.keys(), Q2.keys(), "q") if f.check == "passages-word"]
    assert p08u[f.start:f.end] == "the passages"
    ok = "Sinusitis affects the nasal passages, and it is in the 24-month list [D1-p14-2]."
    assert "passages-word" not in [f.check for f in checks.check_form(ok, Q2.keys(), Q2.keys(), "q")]


# ---------------- 2026-11-26: the third held-out run; each test is a sentence it produced

def test_the_position_of_a_word_after_a_quotation():
    a = 'It says "excluded for 36 months" and no passage says more [D1-p8-1].'      # p12i: "no passage"
    [f] = [f for f in checks.check_form(a, Q2.keys(), Q2.keys(), "q") if f.check == "passages-word"]
    assert a[f.start:f.end] == "no passage"
    b = 'It says "first policy with us" and the cover is with us [D1-p8-1].'
    [f] = [f for f in checks.check_form(b, Q2.keys(), Q2.keys(), "q") if f.check == "wording"]
    assert f.start == b.rindex("us")


def test_a_quote_ending_in_a_comma():
    p04u = ('The document says "All day care treatments as per definition in Clause II.A.8 are covered," and more '
            '[D1-p7-2].')
    assert "quote" not in [f.check for f in checks.check(p04u, Q2, "Are Daycare Procedures covered?").findings]


def test_the_conditions_line_in_bold():
    p11d = (f"Every claim has a co-payment [D1-p8-1].\n\n**{checks.CONDITIONS_HEAD}**\n- 5% co-payment [D1-p8-1]")
    found = [f.check for f in checks.check_form(p11d, Q2.keys(), Q2.keys(), "Is it paid?")]
    assert "uncited" not in found and "conditions-part" not in found


def test_a_clause_number_and_its_heading():
    p13i = ("The document lists the permanent exclusions in Clause 7. EXCLUSIONS, which states the insurer shall not "
            "be liable to make any payment [D1-p8-1].")
    assert len(checks.sentence_spans(p13i)) == 1
    assert len(checks.sentence_spans("It is in clause 7. The next rule is clause 8 [D1-p8-1].")) == 2


def test_does_not_reconcile_says_what_the_document_lacks():
    x06 = "These two rules conflict, and the document does not reconcile them."
    assert "uncited" not in [f.check for f in checks.check_form(x06, Q2.keys(), Q2.keys(), "q")]


def test_a_bare_number_is_not_shown_as_a_working(digit):
    d2 = next(p.id for p in digit.passages if p.ref == "D.I.2")
    final = f"Cataract has a waiting period of 24 months [{d2}].\n\n{checks.CONDITIONS_HEAD}\n- 24 months [{d2}]."
    llm = Scripted({"name": "calculate", "args": {"expression": "1"}}, final)       # p13i: calculate(1)
    state = agent.ask("When will cataract surgery be covered?", digit, llm, today=TODAY)
    assert state["calls"][0]["result"].get("working")
    _md, sources = agent.render(state)
    assert "Worked out by the calculator" not in sources


def test_the_scorer_reads_does_not_answer_whether_as_no_conclusion():
    import eval_answers
    x17 = ("The document covers road ambulance up to Rs.2000 [D1-p1-1]. This document does not say anything about "
           "an air ambulance, so it does not answer whether an air ambulance is paid.")
    state = {"answer": x17, "context": [], "result": checks.check(x17, {}, "")}
    assert eval_answers.score({"not_in_document": True}, state)["says-not"]
    concludes = x17.replace("so it does not answer whether an air ambulance is paid", "so an air ambulance is not paid")
    state = {"answer": concludes, "context": [], "result": checks.check(concludes, {}, "")}
    assert not eval_answers.score({"not_in_document": True}, state)["says-not"]


# ---------------- 2026-11-26: the fourth held-out run

CO = {"D1-p1-1": {"text": "Each and every claim under the Policy shall be subject to a Co-payment of 5% applicable to "
                          "claim amount admissible.", "clause": "", "ref": "9.2"}}


def test_a_real_self_contradiction_is_still_found():
    a = "The document does not give the co-payment rate [D1-p1-1]. Every claim has a co-payment of 5% [D1-p1-1]."
    assert "self-contradiction" in [f.check for f in checks.check(a, CO, "Is there a co-payment?").findings]


def test_not_given_about_something_else_is_no_contradiction():
    other = "The document does not give any other co-payment [D1-p1-1]. Every claim has a co-payment of 5% [D1-p1-1]."
    assert "self-contradiction" not in [f.check for f in checks.check(other, CO, "q").findings]      # p09d, p09u
    f = type("F", (), {})()
    f.text = "The document does not mention a No Claim Bonus or a Super No Claim Bonus [D1-p14-6]."       # p14u
    f.message = ('The answer says the sources do not give this, then gives it from them: "It does speak of '
                 '"cumulative bonus" only as a continuity benefit [D1-p14-6]", which cites D1-p14-6.')
    assert checks._not_the_same(f)
    f.message = f.message.replace('"cumulative bonus"', 'a No Claim Bonus of 5%')
    assert not checks._not_the_same(f)
    f.text = "The document does not say in so many words that there is no sub-limit at all [D1-p6-13]."    # p04u
    f.message = ('The answer says the sources do not give this, then gives it from them: "The document does not '
                 'set out a separate sub-limit for day care [D1-p6-13]", which cites D1-p6-13.')
    assert checks._not_the_same(f)


def test_a_clause_too_long_for_one_answer_says_what_is_left(digit, monkeypatch):
    monkeypatch.setattr(agent, "MAX_TOOL_CHARS", 1)
    shown = agent.clause_passages(digit, "D")
    rest = agent.clause_rest(digit, "D", shown)
    assert len(shown) == 1 and rest and shown[0].ref not in rest
    d2 = next(p.id for p in digit.passages if p.ref == "D.I.2")
    final = f"Cataract has a waiting period of 24 months [{d2}].\n\n{checks.CONDITIONS_HEAD}\n- 24 months [{d2}]."
    state = agent.ask("What are all the exclusions?", digit, Scripted({"name": "read_clause", "args": {"ref": "D"}},
                                                                      final), today=TODAY)
    assert ", ".join(rest) in state["calls"][0]["result"]["more"]


def test_not_in_this_wording_says_the_document_lacks_it():
    p01d = "Your exact Sum Insured is set out in your own policy schedule, not in this wording [D1-p1-1]."
    assert checks.says_not_in_document(p01d, personal=True)


# ---------------- 2026-11-26: the fifth held-out run

from langchain_core.messages import AIMessage


def test_an_empty_repair_never_replaces_the_first_answer(digit):
    d2 = next(p.id for p in digit.passages if p.ref == "D.I.2")
    first = f"Cataract has a waiting period of 24 months [{d2}]. It is common.\n\n{checks.CONDITIONS_HEAD}\n- 24 months [{d2}]."
    state = agent.ask("When will cataract surgery be covered?", digit, Scripted(first, ""), today=TODAY)   # p13i
    assert state["repaired"] and state["kept_first"] and state["answer"] == first


def test_a_reply_cut_off_at_the_length_limit_is_caught(digit):
    d2 = next(p.id for p in digit.passages if p.ref == "D.I.2")
    cut = AIMessage(content=f"Cataract has a waiting period of 24 months [{d2}].\n\n{checks.CONDITIONS_HEAD}\n- \"",
                    response_metadata={"finish_reason": "length"})                                        # p13u
    whole = f"Cataract has a waiting period of 24 months [{d2}].\n\n{checks.CONDITIONS_HEAD}\n- 24 months [{d2}]."
    state = agent.ask("When will cataract surgery be covered?", digit, Scripted(cut, whole), today=TODAY)
    assert "cut-off" in [f.check for f in state["first_result"].findings]
    assert "Write it shorter" in state["messages"][-2].content and state["answer"] == whole
    assert agent.was_cut_off(AIMessage(content="<think>Let me list the exclusions one by one"))
    assert not agent.was_cut_off(AIMessage(content="<think>short</think>The answer."))


def test_a_cited_clauses_label_in_a_sentence_is_not_a_figure():
    p = {"D1-p15-3": {"text": "7.1. Investigation & Evaluation (Code- Excl04)\na) Expenses related to any admission "
                              "primarily for diagnostics and evaluation purposes.", "clause": "7", "ref": "7.1"}}
    a = "Clause 7.1, Investigation & Evaluation, excludes admissions mainly for diagnostics [D1-p15-3]."
    found = [f.check for f in checks.check(a, p, "What are the permanent exclusions?").findings]
    assert "number-not-in-cited" not in found and "number" not in found, found


def test_a_quote_of_table_cells_across_rows():
    text = ("Table A. 24 Months’ waiting period\nCataract | Piles, Fissures and Fistula-in-Ano\nBenign Prostatic "
            "Hypertrophy | Sinusitis and related disorders\nTreatment for Menorrhagia/ Fibromyoma, Myoma and Prolapse "
            "of Uterus | Gout and Rheumatism\nHernia of all types | Calculus diseases\nHydrocele | Congenital Internal "
            "diseases")
    table = {"D1-p9-5": {"text": text, "clause": "", "ref": "IV.A.2"}}
    cells = ("Cataract | Piles, Fissures and Fistula-in-Ano | Benign Prostatic Hypertrophy | Sinusitis and related "
             "disorders | Treatment for Menorrhagia/ Fibromyoma, Myoma and Prolapse of Uterus | Gout and Rheumatism | "
             "Hernia of all types | Calculus diseases | Hydrocele | Congenital Internal diseases")
    p02u = f'- "{cells}" — 24 months\' waiting period [D1-p9-5]'
    assert "quote" not in [f.check for f in checks.check(p02u, table, "What are the waiting periods?").findings]
    for wrong in (p02u.replace("Calculus diseases", "Kidney failure"), p02u.replace("Hydrocele | ", "")):
        assert "quote" in [f.check for f in checks.check(wrong, table, "").findings]


def test_a_bullet_copying_the_clause_keeps_its_us():
    texts = {"D1-p7-9": "iv. If a claim is made in the expiring Policy Year, and is notified to Us after the acceptance "
                        "of Renewal premium any awarded CB shall be withdrawn."}
    p14d = ("- If a claim is made in the expiring Policy Year, and is notified to Us after the acceptance of Renewal "
            "premium any awarded CB shall be withdrawn [D1-p7-9].")
    assert "wording" not in [f.check for f in checks.check_form(p14d, texts.keys(), texts.keys(), "q", texts)]
    own = "- A claim notified to Us late means the bonus is withdrawn [D1-p7-9]."
    assert "wording" in [f.check for f in checks.check_form(own, texts.keys(), texts.keys(), "q", texts)]


def test_a_plan_no_passage_names():
    x04 = ("For the Gold and Senior Citizen plans, the cumulative bonus increases by 5% for each claim-free "
           "policy year [D1-p7-1].")
    digit_text = "Cumulative Bonus will be increased by 5% in respect of each claim free policy year."
    assert [f.text for f in checks.check_plans(x04, digit_text)] == ["Gold", "Senior Citizen"]
    uiic_text = "A. Waiting Periods (Only Applicable for Gold & Senior Citizen Plans) ... Platinum Plan"
    assert checks.check_plans(x04, uiic_text) == []
    assert checks.check_plans("This applies to your plan and to all plans [D1-p7-1].", digit_text) == []


def test_hf_replies_may_be_4096_tokens_long(monkeypatch):
    import llm
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.delenv("HF_MAX_TOKENS", raising=False)
    assert llm.hf_chat_model("openai/gpt-oss-120b").max_tokens == 4096
    monkeypatch.setenv("HF_MAX_TOKENS", "3000")
    assert llm.hf_chat_model("openai/gpt-oss-120b").max_tokens == 3000
    assert llm.hf_chat_model("openai/gpt-oss-120b", max_tokens=300).max_tokens == 300


# ---------------- 2026-11-26: the sixth held-out run

def test_a_line_leading_into_a_cited_list():
    texts = {"D1-p8-2": "", "D1-p8-3": ""}
    p13d = ("The standard exclusions (Section D.I) are:\n- Change-of-Gender treatments [D1-p8-2].\n"
            "- Cosmetic or plastic Surgery [D1-p8-3].")
    assert "uncited" not in [f.check for f in checks.check_form(p13d, texts.keys(), texts.keys(), "q")]
    bare = p13d.replace(" [D1-p8-3]", "")
    assert [f.check for f in checks.check_form(bare, texts.keys(), texts.keys(), "q")].count("uncited") == 2


def test_does_not_apply_gives_nothing():
    f = type("F", (), {})()
    f.text = "The document does not say that the Platinum plan has a waiting period for cataract surgery [D1-p9-1]."
    f.message = ('The answer says the sources do not give this, then gives it from them: "The 24-month waiting '
                 'period that lists cataract is under that same section, so it does not apply to the Platinum plan '
                 '[D1-p9-5]", which cites D1-p9-5.')
    assert checks._not_the_same(f)                                                            # x12


# ---------------- 2026-11-27: the second held-out set (heldout_new.json); each test is a sentence it produced,
# and each has its counterpart that must still be caught

def test_a_quote_runs_over_a_lists_bullets():
    p = {"D1-p8-5": {"text": "Room Rent: 1% of base Sum Insured OR\n• Single private Air-Conditioned room OR\n"
                             "• At actuals up to Sum Insured", "clause": "", "ref": "C.1"}}
    n04b = 'The room rent limit is "1% of base Sum Insured OR Single private Air-Conditioned room OR At actuals" [D1-p8-5].'
    assert "quote" not in [f.check for f in checks.check(n04b, p, "Is there a room rent limit?").findings]
    wrong = n04b.replace("Single private", "Twin sharing")
    assert "quote" in [f.check for f in checks.check(wrong, p, "Is there a room rent limit?").findings]


def test_a_quote_over_the_two_parts_of_a_clause_split_by_a_page():
    p = {"D1-p11-3": {"text": "In case of admission to ICU / ICCU exceeding the limit, the proportionate deduction "
                              "shall only apply", "clause": "", "ref": "B.1.1.1"},
         "D1-p12-1": {"text": "on ICU / ICCU room charges for the days Insured Person was admitted in ICU / ICCU.",
                      "clause": "", "ref": "B.1.1.1"}}
    n01h = ('For ICU rooms, the deduction "shall only apply on ICU / ICCU room charges for the days Insured Person '
            'was admitted in ICU / ICCU" [D1-p12-1].')
    assert "quote" not in [f.check for f in checks.check(n01h, p, "Room rent?").findings]
    p["D1-p11-3"]["ref"] = "B.1.1.2"                                # another clause: not the clause cited
    assert "quote" in [f.check for f in checks.check(n01h, p, "Room rent?").findings]


def test_a_quote_of_the_cited_tables_heading():
    p = {"D1-p29-1": {"text": "56 | GLOVES\n57 | NEBULISATION KIT", "clause": "", "ref": "",
                      "heads": "Annexure I / List I - Items for which coverage is not available in the policy"}}
    n08s = 'The document\'s List I, headed "Items for which coverage is not available in the policy", lists GLOVES [D1-p29-1].'
    assert "quote" not in [f.check for f in checks.check(n08s, p, "Are gloves covered?").findings]
    wrong = n08s.replace("is not available", "is available")
    assert "quote" in [f.check for f in checks.check(wrong, p, "Are gloves covered?").findings]


def test_the_persons_words_in_a_sentence_saying_the_document_does_not_use_them():
    p = {"D1-p15-4": {"text": "B12. Consumables Benefit: We will pay for expenses incurred for specified consumables.",
                      "clause": "", "ref": "B12"}}
    q = "Is there a Non-Medical Expenses (Consumables) rider?"
    n08t = ('The document does not use the name "Non-Medical Expenses (Consumables) rider"; it calls the cover the '
            '"Consumables Benefit" [D1-p15-4].')
    assert "quote" not in [f.check for f in checks.check(n08t, p, q).findings]
    says_it = 'The "Non-Medical Expenses (Consumables) rider" pays for specified consumables [D1-p15-4].'
    assert "quote" in [f.check for f in checks.check(says_it, p, q).findings]


GRACE = {"D1-p18-2": "During such Grace Period, coverage will be available from the due date of instalment premium "
                     "till the date of receipt of premium by Company."}


def test_the_clauses_own_words_are_not_advice():
    n18b = ("If you pay in instalments, the document states that during the grace period coverage will be available "
            "from the due date of the instalment premium [D1-p18-2].")
    assert "advice" not in [f.check for f in checks.check_form(n18b, GRACE.keys(), GRACE.keys(), "q", GRACE)]
    own = "So coverage will be available for your claim in the grace period [D1-p18-2]."
    assert "advice" in [f.check for f in checks.check_form(own, GRACE.keys(), GRACE.keys(), "q", GRACE)]


def test_what_the_document_does_not_say_is_not_advice():
    n20s = 'The document does not use the term "lifelong renewability" and does not state that renewal is guaranteed for life [D1-p18-2].'
    assert "advice" not in [f.check for f in checks.check_form(n20s, GRACE.keys(), GRACE.keys(), "q", GRACE)]
    own = "Renewal is guaranteed for life [D1-p18-2]."
    assert "advice" in [f.check for f in checks.check_form(own, GRACE.keys(), GRACE.keys(), "q", GRACE)]


def _contradiction(denied: str, given: str):
    f = type("F", (), {})()
    f.text = denied
    f.message = f'The answer says the sources do not give this, then gives it from them: "{given}", which cites D1-p1-1.'
    return f


def test_a_not_given_statement_and_a_sentence_about_something_else():
    # n23t: the other sentence says itself that the document is silent
    assert checks._not_the_same(_contradiction(
        "The document does not say whether the organ donor's pre- and post-hospitalization care is covered.",
        "The Organ Donor benefit covers only the harvesting; it says nothing about pre- or post-hospitalization care [D1-p1-1]"))
    # n22s: ... or that it is not the thing denied
    assert checks._not_the_same(_contradiction(
        "The document does not mention emergency air ambulance evacuation.",
        "It reimburses air travel for a family member, but that is not an air ambulance for the patient [D1-p1-1]"))
    # n03t: ... or the denied part names a figure the other does not give
    assert checks._not_the_same(_contradiction(
        "The document does not give any 3-year waiting period for pre-existing diseases; the only one is 24 months [D1-p1-1].",
        "For a pre-existing disease, the waiting period is 24 months of continuous coverage [D1-p1-1]"))
    # the same thing, the same figure: still a contradiction
    assert not checks._not_the_same(_contradiction(
        "The document does not give the 24 months waiting period for cataract.",
        "Cataract has a waiting period of 24 months [D1-p1-1]"))
    assert not checks._not_the_same(_contradiction(
        "The document does not mention an air ambulance.",
        "An air ambulance is paid up to Rs. 5 lakh [D1-p1-1]"))


def test_an_exclusion_code_in_a_quote_is_not_a_figure():
    p = {"D1-p18-17": {"text": "xx. Existing disease/s, disclosed by the insured and mentioned in the policy schedule "
                               "under Permanent Exclusion - Code Excl 38.", "clause": "", "ref": "3.30"}}
    n13s = '- "Existing disease/s, disclosed by the insured and mentioned in the policy schedule under Permanent Exclusion - Code Excl 38." [D1-p18-17]'
    found = [f.check for f in checks.check(n13s, p, "What are the permanent exclusions?").findings]
    assert "number-not-in-cited" not in found and "number" not in found, found
    wrong = "- Existing diseases are excluded for 38 months [D1-p18-17]."
    found = [f.check for f in checks.check(wrong, p, "What are the permanent exclusions?").findings]
    assert {"number", "number-not-in-cited", "duration"} & set(found), found


def test_a_clause_number_for_an_item_of_the_cited_clause():
    p = {"D1-p35-1": {"text": "C.3 Specific exclusions\nk) Stem cell harvesting.\nl) Treatment taken on outpatient basis.",
                      "clause": "", "ref": "C.3"}}
    n04h = '- "Treatment taken on outpatient basis." (Clause C.3.l) [D1-p35-1].'
    assert "clause" not in [f.check for f in checks.check(n04h, p, "Is OPD covered?").findings]
    wrong = n04h.replace("C.3.l", "C.3.z")
    assert "clause" in [f.check for f in checks.check(wrong, p, "Is OPD covered?").findings]


def test_a_bullet_of_two_copied_sentences_cited_at_its_end_keeps_its_us():
    texts = {"D1-p15-3": "Expenses related to the treatment of listed Conditions shall be excluded until the expiry of "
                         "24 months of continuous coverage after the date of inception of the first policy with us. This "
                         "exclusion shall not be applicable for claims arising due to an accident."}
    n15s = ("- Expenses related to the treatment of listed Conditions shall be excluded until the expiry of 24 months of "
            "continuous coverage after the date of inception of the first policy with us. This exclusion shall not be "
            "applicable for claims arising due to an accident [D1-p15-3].")
    assert "wording" not in [f.check for f in checks.check_form(n15s, texts.keys(), texts.keys(), "q", texts)]
    own = ("- Listed conditions wait 24 months from the first policy with us. This exclusion shall not be applicable "
           "for claims arising due to an accident [D1-p15-3].")
    assert "wording" in [f.check for f in checks.check_form(own, texts.keys(), texts.keys(), "q", texts)]


def test_a_scale_word_after_two_amounts():
    import money
    [a, b] = money.find_amounts("up to Rs. 25,000 at Rs. 2 or 3 Crore")[1:]          # n24t
    assert (a.rupees, b.rupees) == (20_000_000, 30_000_000)
    assert [x.rupees for x in money.find_amounts("₹2-3 lakh")] == [200_000, 300_000]
    bare = money.find_amounts("Rs. 5,000 for 50 and 75 Lakhs")                       # n24h: unchanged
    assert [(x.rupees, x.marked) for x in bare][1:] == [(50, False), (7_500_000, True)]
    assert money.find_amounts("Rs. 2 or Rs. 3 Crore")[0].rupees == 2


# ---------------- 2026-11-27: the tuning run after the check's changes (g3)

TERRITORY = {"D1-p16-4": {"text": "21. Territorial Limit\nAll medical treatment for the purpose of this insurance will have "
                                  "to be taken in India only.", "clause": "", "ref": "E.II.21"},
             "D1-p11-4": {"text": "22. Treatment taken outside the geographical limits of India", "clause": "",
                          "ref": "D.II.22"}}


def test_a_citation_after_the_full_stop_belongs_to_the_sentence_before():
    g3 = ('It states that "all medical treatment for the purpose of this insurance will have to be taken in India '
          'only." [D1-p16-4] Treatment taken outside India is excluded [D1-p11-4].')
    spans = checks.sentence_spans(g3)
    assert [g3[a:b] for a, b in spans][0].endswith("[D1-p16-4]") and len(spans) == 2
    assert "uncited" not in [f.check for f in checks.check_form(g3, TERRITORY.keys(), TERRITORY.keys(), "Abroad?")]
    bare = 'It states that "all medical treatment will have to be taken in India only." Treatment abroad is excluded [D1-p11-4].'
    assert "uncited" in [f.check for f in checks.check_form(bare, TERRITORY.keys(), TERRITORY.keys(), "Abroad?")]


def test_does_not_cover_then_the_exclusion_is_no_contradiction():
    g3 = ('The document does not cover treatment taken abroad [D1-p16-4]. It states that "all medical treatment for '
          'the purpose of this insurance will have to be taken in India only." [D1-p16-4] Treatment taken outside the '
          'geographical limits of India is also listed among the specific exclusions of the policy [D1-p11-4].')
    r = checks.check(g3, TERRITORY, "Am I covered if I get treated abroad?")
    assert "self-contradiction" not in [f.check for f in r.findings], r.to_text()
    f = _contradiction("The document does not cover treatment taken abroad [D1-p1-1].",
                       "Treatment taken abroad is covered up to Rs. 5 lakh [D1-p1-1]")
    assert not checks._not_the_same(f)                  # a cover after "does not cover": still a contradiction


# ---------------- 2026-12-01: heldout_claude.json (questions written by Claude)

def test_a_sentence_that_says_it_gives_a_different_benefit_is_no_contradiction():
    # c12, Bajaj: the answer was right, and the check's warning was the run's only failure
    assert checks._not_the_same(_contradiction(
        "The document does not give a daily cash amount for each day you yourself are in hospital [D1-p1-1].",
        "The only daily cash benefit it has is a different one: if you are the parent or legal guardian staying "
        "with your minor insured child (under the age of 12), the insurer will pay ₹ 500 per day [D1-p1-1]"))
    assert not checks._not_the_same(_contradiction(                # the same benefit: still a contradiction
        "The document does not give a daily cash amount [D1-p1-1].",
        "The insurer will pay a daily cash benefit of ₹ 500 per day [D1-p1-1]"))


BAJAJ = {"D1-p13-4": {"text": "4. 30-day waiting period (Excl03): a. Expenses related to the treatment of any Illness "
                               "within 30 days from the first Policy commencement date shall be excluded except claims "
                               "arising due to an Accident.", "clause": "", "ref": "D.I.4"},
         "D1-p14-1": {"text": "2. Rest Cure, rehabilitation and respite care- (Excl05): Expenses related to any admission "
                               "primarily for enforced bed rest and not for receiving treatment.", "clause": "", "ref": "D.II.2"}}


def test_a_period_cited_to_a_passage_that_gives_none_is_found():
    # c12, Bajaj: the 30-day waiting period cited to the rest-cure exclusion passed, as the rest-cure passage
    # gives no period to compare with
    q = "Do I get a daily cash amount for each day I am in hospital?"
    wrong = "Expenses for any illness within 30 days of the start are excluded, except accidents [D1-p14-1]."
    found = [f for f in checks.check(wrong, BAJAJ, q).findings if f.check == "duration"]
    assert found and "D1-p13-4" in found[0].message
    right = wrong.replace("D1-p14-1", "D1-p13-4")
    assert not [f for f in checks.check(right, BAJAJ, q).findings if f.check == "duration"]


TATA = {"D1-p12-3": "B5. Organ Donor We will cover for Medical and surgical Expenses of the organ donor for harvesting "
                    "the organ where an Insured Person is the recipient provided that ... ii. We have accepted an "
                    "inpatient Hospitalization claim for the insured member under section B1 of this policy.",
        "D1-p14-5": "B9. Ambulance Cover We will cover for expenses incurred on transportation of Insured Person in a "
                    "registered ambulance to a Hospital. For this claim to be paid, the claim must be admissible under "
                    "section B1 or B4 of this policy.",
        "D1-p11-1": "B1. In-Patient Treatment We will cover for expenses for hospitalization due to disease."}


def test_a_sentence_citing_a_clause_about_something_else_is_found():
    # c09, Tata AIG: the organ donor's condition cited to the ambulance cover passed every check
    q = "I need a kidney transplant. Are the donor's hospital costs covered?"
    wrong = "- The donor’s costs are payable only when the claim is admissible under section B1 of the policy [D1-p14-5]."
    found = checks.check_topic(wrong, TATA, q)
    assert [f.check for f in found] == ["topic"] and "D1-p12-3" in found[0].message
    assert found[0].severity == "high"
    assert not checks.check_topic(wrong.replace("D1-p14-5", "D1-p12-3"), TATA, q)
    # a sentence that does not name the question's topic, or cites a passage that names one of its topics
    assert not checks.check_topic("A claim must be admissible under section B1 [D1-p14-5].", TATA, q)
    assert not checks.check_topic("The donor's costs need an accepted claim under B1 [D1-p14-5, D1-p12-3].", TATA, q)


def test_a_word_ending_in_s_keeps_its_topic():
    # 2026-12-02, an uploaded National Insurance wording: "bonus" was cut to "bonu" and dropped, so the clause
    # defining the cumulative bonus seemed to name nothing the question asked about
    q = ("My policy is due for renewal next month, and I haven't made any claims this year. How much No Claim Bonus "
         "(NCB) discount am I eligible for?")
    p = {"D1-p12-1": "7.12 Cumulative Bonus means any increase or addition in the Sum Insured granted by the Company "
                     "without an associated increase in premium.",
         "D1-p15-2": "Online Discount | 10% discount in premium (for new and Renewal, ONLY where no intermediary is involved)"}
    s = "The document's Cumulative Bonus is not a premium discount: it is an increase in the sum insured [D1-p12-1]."
    assert "bonus" in checks._topic_words(q) and "haven" not in checks._topic_words(q)
    assert not checks.check_topic(s, p, q)


def test_a_word_of_the_question_in_many_passages_is_no_topic():
    # "taken" (c16, "treatment taken abroad") is no topic, nor is a word that several passages give
    q = "Does the policy cover treatment taken abroad?"
    p = {"D1-p1-1": "Any treatment received outside India is not covered.", "D1-p1-2": "Medicines taken at home.",
         "D1-p1-3": "Tests taken before admission."}
    assert not checks.check_topic("Treatment taken abroad is not covered [D1-p1-1].", p, q)
    assert checks._topic_words(q) == {"abroad"}


def test_the_passages_of_one_clause_count_as_one_for_the_topic():
    # 2026-12-03, reading_questions.json r18i, National: 4.2 is two passages, "e. Hernia" in the second; a right
    # sentence on hernia and pre-existing diseases cited the first (and 4.1) and was flagged
    q = "How long must I wait before hernia surgery is covered?"
    p = {"D1-p8-3": "4.1. Pre-Existing Diseases (Excl 01) a) Expenses related to the treatment of a Pre-Existing "
                    "Disease shall be excluded until the expiry of thirty six (36) months of continuous coverage.",
         "D1-p8-4": "4.2. Specific disease/procedure Waiting Period (Excl 02) c) If any of the specified disease/"
                    "procedure falls under the waiting period specified for Pre-Existing Diseases, then the longer of "
                    "the two waiting periods shall apply.",
         "D1-p8-5": "iii. Two years Waiting Period a. Cataract and age related eye ailments e. Hernia f. Hydrocele"}
    s = ("If the hernia is a pre-existing disease, the 36-month waiting period for pre-existing diseases applies, and "
         "the longer of the two waiting periods governs [D1-p8-4, D1-p8-3].")
    clauses = {"D1-p8-3": ("D1", "4.1"), "D1-p8-4": ("D1", "4.2"), "D1-p8-5": ("D1", "4.2")}
    assert [f.check for f in checks.check_topic(s, p, q)] == ["topic"]          # as it was
    assert not checks.check_topic(s, p, q, clauses)
    # a passage of another clause still does not count: the sentence cites 4.1 alone
    assert [f.check for f in checks.check_topic(s.replace("D1-p8-4, ", ""), p, q, clauses)] == ["topic"]


NATIONAL_42 = {
    "D1-p8-4": {"text": "4.2. Specific disease/procedure Waiting Period (Excl 02)\na) Expenses related to the treatment "
                        "of the listed Conditions shall be excluded until the expiry of 90 days/ one year/ two year/ "
                        "three years.\nf) List of specific diseases/procedures:\ni. 90 Days Waiting Period (Life style "
                        "conditions namely)\na. Hypertension and related complications\nc. Cardiac conditions",
                "clause": "4.2", "ref": "4.2", "heads": ""},
    "D1-p8-5": {"text": "iii. Two years Waiting Period\ne. Hernia\nt. Congenital Internal Anomaly Above diseases/"
                        "treatments under 4.2.f).i, ii, iii shall be covered after the specified Waiting Period, "
                        "provided they are not Pre-\nExisting Diseases.",
                "clause": "", "ref": "4.2", "heads": ""}}


def test_national_42_labels_and_a_word_broken_before_a_capital():
    # 2026-12-03, reading_questions.json r17i: three warnings on right sentences
    q = "Is treatment for a heart condition covered from the first day of the policy?"
    a = ('- Cardiac conditions (in the list under 4.2.f.i) have a 90 Days Waiting Period, and "Above '
         'diseases/treatments under 4.2.f).i, ii, iii shall be covered after the specified Waiting Period, provided '
         'they are not Pre-Existing Diseases." [D1-p8-4]')
    r = checks.check(a, NATIONAL_42, q)
    # the quote ("Pre-\nExisting" in the passage), the clause "4.2.f.i" (f) then i. in clause 4.2) and the
    # number "4.2" in it (the cited clause's own number)
    assert not r.findings, r.to_text()
    assert checks._item_path("f.i", NATIONAL_42["D1-p8-4"]["text"])
    assert not checks._item_path("g.i", NATIONAL_42["D1-p8-4"]["text"])
    # still found: a label under a clause that has no such items
    r = checks.check("Cardiac conditions are in clause 4.2.k.v [D1-p8-4].", NATIONAL_42, q)
    assert "clause" in [f.check for f in r.findings]


def test_a_quotation_with_words_left_out():
    # 2026-12-03, National on the Space: "The Company shall indemnify the Medical Expenses ... incurred for ...
    # as per Section 4.2.f.iii" was flagged, its parts word for word in clause 3.9.8
    p = {"D1-p7-3": {"text": "3.9.8 Correction of Refractive Error\nThe Company shall indemnify the Medical Expenses "
                             "(including Pre and Post Hospitalisation Expenses) incurred for expenses related\nto the "
                             "treatment for correction of eye sight due to refractive error equal to or more than 7.5 "
                             "dioptres, subject to Waiting Period of\ntwo (02) years as per Section 4.2.f.iii.",
                     "clause": "3.9.8", "ref": "3.9.8", "heads": ""}}
    q = "Is cataract surgery covered in the first year?"
    a = ('- "The Company shall indemnify the Medical Expenses ... incurred for expenses related to the treatment '
         'for correction of eye sight due to refractive error equal to or more than 7.5 dioptres, subject to '
         'Waiting Period of two (02) years as per Section 4.2.f.iii" [D1-p7-3]')
    assert not checks.check(a, p, q).findings
    # a part that is not there is still found
    assert "quote" in [f.check for f in checks.check(a.replace("Expenses ...", "Expenses ... paid"), p, q).findings]
    assert not checks._quote_in_cited(a.replace("Expenses ...", "Expenses ... paid"),
                                      type("F", (), {"text": a[3:a.index('" [')].replace("Expenses ...", "Expenses ... paid"),
                                                     "start": 3})(), {k: v["text"] for k, v in p.items()}, p, q)
