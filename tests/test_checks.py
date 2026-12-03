"""checks.check: traceground plus this project's checks, on a synthetic policy (conftest.POLICY).
Each check has cases it must catch AND right answers it must leave alone (false alarms erode trust)."""
import pytest

from calculator import calculate
from checks import check


def calc(expr):
    return {"name": "calculate", "args": {"expression": expr}, "result": calculate(expr)}


def kinds(r, severity="high"):
    return [f.check for f in r.findings if f.severity == severity]


# ---------- right answers: no high finding ----------

@pytest.mark.parametrize("answer, question", [
    ("The sum insured is ₹5 lakh [D1-p2-1].", ""),
    ("For Plan A the co-payment is 10% of the admissible claim [D1-p3-1].", ""),
    ("For Plan B the co-payment is 20% [D1-p3-2].", ""),
    ("Cataract is not covered during the first 2 years [D1-p5-1].", ""),
    ("Cataract is not covered during the first two years [D1-p5-1].", ""),
    ("There is an initial waiting period of 30 days [D1-p5-1].", ""),
    ("Under clause 4.2, the co-payment for Plan A is 10% [D1-p3-1].", ""),
    ("Clause 4.2 is about the co-payment [D1-p3-1].", "What does clause 4.2 say?"),
    ("The waiting period does not apply to accidents [D1-p5-2].", ""),
    ("Under clause 9.9, see your schedule [D1-p5-2].", ""),           # cited passage shows no clause: silent
    ("The policy runs for 1 year [D1-p2-1].", ""),                     # no duration of that kind cited: silent
])
def test_right_answers_pass(policy, answer, question):
    r = check(answer, policy, question)
    assert kinds(r) == [], r.to_text()
    assert r.verdict == "ok"


def test_months_for_years_is_a_conversion_note_not_a_problem(policy):
    r = check("Cataract is not covered during the first 24 months [D1-p5-1].", policy)
    assert r.verdict == "ok", r.to_text()
    assert kinds(r, "low") == ["conversion"]
    assert "2 years" in r.findings[0].message
    assert r.stats["durations_converted"] == 1


def test_traceground_alone_flags_the_conversion(policy):
    from traceground import check_answer
    texts = {k: v["text"] for k, v in policy.items()}
    r = check_answer("Cataract is not covered during the first 24 months [D1-p5-1].", sources=texts)
    assert r.verdict == "problems"                  # the false alarm this project removes


# ---------- wrong answers: caught ----------

def test_number_of_another_plan(policy):
    r = check("For Plan A the co-payment is 20% [D1-p3-1].", policy)
    assert kinds(r) == ["number-not-in-cited"], r.to_text()
    assert "D1-p3-2" in r.findings[0].message


def test_wrong_small_duration(policy):
    r = check("Cataract is not covered during the first 3 years [D1-p5-1].", policy)
    assert kinds(r) == ["duration"], r.to_text()
    assert "two (2) years" in r.findings[0].message


def test_wrong_large_duration_is_reported_once(policy):
    r = check("Cataract is not covered during the first 18 months [D1-p5-1].", policy)
    assert len([f for f in r.findings if f.severity == "high"]) == 1, r.to_text()


def test_wrong_days(policy):
    r = check("There is an initial waiting period of 15 days [D1-p5-1].", policy)
    assert r.verdict == "problems", r.to_text()


def test_wrong_clause_number(policy):
    r = check("Under clause 4.3, the co-payment for Plan A is 10% [D1-p3-1].", policy)
    assert kinds(r) == ["clause"], r.to_text()
    assert r.findings[0].text == "4.3"


def test_clause_number_from_metadata(policy):
    # the passage text does not show "6.3"; its clause field says 6.2
    policy["D1-p5-2"]["clause"] = "6.2"
    r = check("Section 6.3 says the waiting period does not apply to accidents [D1-p5-2].", policy)
    assert kinds(r) == ["clause"], r.to_text()
    r = check("Section 6.2 says the waiting period does not apply to accidents [D1-p5-2].", policy)
    assert kinds(r) == [], r.to_text()


def test_wrong_amount_in_lakh(policy):
    # traceground alone passes it: "6 lakh" rounds to the clause number "6.2" of another passage
    r = check("The sum insured is ₹6 lakh [D1-p2-1].", policy)
    assert len(kinds(r)) == 1 and kinds(r)[0] in ("number", "amount"), r.to_text()
    assert "5,00,000" in r.findings[0].message and "D1-p5-1" not in r.findings[0].message
    assert "%" not in r.findings[0].message                   # no percentage offered as a close value
    assert '"₹6 lakh" (₹6,00,000)' in r.findings[0].message


def test_amounts_of_the_question_are_not_offered_as_the_policy_s(policy):
    r = check("Your sum insured is ₹6 lakh [D1-p2-1].", policy, "Is a ₹6,000-a-day room covered?")
    assert "₹6,000" not in r.findings[0].message, r.to_text()


def test_summary_counts_each_check(policy):
    r = check("Cataract is not covered in the first 24 months [D1-p5-1].", policy, "Is cataract covered?")
    assert r.to_text().splitlines()[0] == ("OK: no problems and 1 note. Checked 1 number, 1 duration "
                                          "against 6 passages and the question.")
    r = check("The waiting period does not apply to accidents [D1-p5-2].", policy)
    assert "Nothing to check" in r.summary
    r = check("Your rate is ₹5,000 a day [D1-p4-1].", policy)
    assert r.stats["durations_checked"] == 0                  # "a day" is a rate, not a duration


def test_amount_is_checked_when_traceground_rounds_it(policy):
    # "₹5 lakh" against 5,40,000: traceground accepts it at the precision written; an amount must be exact
    policy["D1-p2-1"]["text"] = "2.1 Sum Insured: Rs. 5,40,000 per policy year."
    r = check("The sum insured is ₹5 lakh [D1-p2-1].", policy)
    assert kinds(r) == ["amount"], r.to_text()
    assert kinds(check("The sum insured is about ₹5 lakh [D1-p2-1].", policy)) == []


def test_amount_must_be_exact_unless_hedged(policy):
    for wrong in ("₹5.5 lakh", "₹4.9 lakh", "₹50 lakh", "₹5 crore"):
        r = check(f"The sum insured is {wrong} [D1-p2-1].", policy)
        assert len(kinds(r)) == 1 and kinds(r)[0] in ("number", "amount"), (wrong, r.to_text())
    assert kinds(check("The sum insured is about ₹5 lakh [D1-p2-1].", policy)) == []
    assert kinds(check("The sum insured is ₹5,00,000 [D1-p2-1].", policy)) == []
    assert kinds(check("The sum insured is Rs. 500000 [D1-p2-1].", policy)) == []
    assert kinds(check("बीमा राशि ₹5 लाख है [D1-p2-1]।", policy)) == []
    assert kinds(check("বিমার পরিমাণ ₹5 লাখ [D1-p2-1]।", policy)) == []
    assert kinds(check("बीमा राशि ₹6 लाख है [D1-p2-1]।", policy)) != []


def test_amount_of_an_uncited_passage(policy):
    policy["D1-p9-1"] = {"text": "Plan B: Sum Insured Rs. 3,00,000."}
    r = check("The sum insured is ₹3 lakh [D1-p2-1].", policy)
    assert kinds(r) == ["amount"], r.to_text()
    assert "It also appears in D1-p9-1" in r.findings[0].message


def test_percentage_rounding_to_a_clause_number_is_caught(policy):
    # traceground alone passes "6%" on "6.2 Expenses ...": the clause numbers are masked for it
    r = check("The co-payment for Plan A is 6% [D1-p3-1][D1-p5-1].", policy)
    assert "number" in kinds(r) or "number-not-in-cited" in kinds(r), r.to_text()


def test_wrong_number_still_caught_by_traceground(policy):
    r = check("For Plan A the co-payment is 15% [D1-p3-1].", policy)
    assert "number" in kinds(r), r.to_text()


def test_changed_quote_still_caught(policy):
    r = check('The policy says "expenses for cataract are covered" [D1-p5-1].', policy)
    assert "quote" in kinds(r), r.to_text()


# ---------- the calculator ----------

ROOM_Q = "What is the room-rent limit, and how much would I pay myself for a ₹6,000-a-day room?"


def test_calculator_chain_passes(policy):
    calls = [calc("percent_of(1, 500000)"), calc("6000 - 5000")]
    answer = ("Room rent is paid up to 1% of the sum insured, that is ₹5,000 a day [D1-p4-1][D1-p2-1]. "
              "For a ₹6,000 room you would pay ₹1,000 a day yourself.")
    r = check(answer, policy, ROOM_Q, calls)
    assert kinds(r) == [], r.to_text()
    assert r.stats["calculator_inputs_checked"] == 4          # 1, 500000, 6000, and 5000 from the first call


def test_computed_amount_without_the_calculator_is_flagged(policy):
    r = check("Room rent is paid up to 1% of the sum insured, that is ₹5,000 a day [D1-p4-1][D1-p2-1].", policy)
    assert kinds(r) == ["amount"], r.to_text()                # worked out in the answer, not by the tool
    assert r.findings[0].message.startswith('"₹5,000" is not in the cited passages')
    r = check("The sum insured is ₹6 lakh [D1-p2-1].", policy)
    assert "the cited passage gives ₹5,00,000" in r.findings[0].message


def test_calculator_input_not_in_the_document(policy):
    calls = [calc("6000 - 4000")]
    r = check("You would pay ₹2,000 a day yourself.", policy, ROOM_Q, calls)
    assert kinds(r) == ["calculator-input"], r.to_text()
    f = r.findings[0]
    assert "4000" in f.message and f.text == "2,000"


def test_percent_constant_is_not_an_input(policy):
    calls = [calc("500000 * 1 / 100")]
    r = check("That is ₹5,000 a day [D1-p4-1][D1-p2-1].", policy, "", calls)
    assert kinds(r) == [], r.to_text()


def test_calculator_input_must_be_exact(policy):
    # 6 is not 6.2 (a clause number) and 5 is not 5.5: no rounding for the calculator's inputs
    for expr, bad in (("6 * 48000", "6"), ("percent_of(5, 48000)", "5")):
        r = check("See the working.", policy, "My bill is ₹48,000.", [calc(expr)])
        assert kinds(r) == ["calculator-input"], (expr, r.to_text())
        assert f"given {bad} (" in r.findings[0].message


def test_calculator_input_forms(policy):
    # a lakh amount, a percentage as a fraction, a number word, a value from the question
    q = "I have a ₹48,000 bill."
    for expr in ("500000 * 0.01", "percent_of(10, 48000)", "48000 * 0.1", "30 * 2"):
        r = check("See the working.", policy, q, [calc(expr)])
        assert kinds(r) == [], (expr, r.to_text())
    policy["D1-p2-1"]["text"] = "2.1 Sum Insured: Rs. 5 lakh per policy year."
    r = check("See the working.", policy, "", [calc("percent_of(1, 500000)")])
    assert kinds(r) == [], r.to_text()


def test_calculator_error_is_not_checked(policy):
    calls = [calc("5,00,000 * 2")]
    r = check("The calculator could not work this out.", policy, "", calls)
    assert r.stats["calculator_inputs_checked"] == 0


# ---------- input checks ----------

def test_id_with_a_decimal_point_is_refused(policy):
    with pytest.raises(ValueError, match="decimal point"):
        check("x [D1-p7-4.2].", {"D1-p7-4.2": "4.2 Co-payment: 10%."})


def test_plain_string_passages():
    r = check("The co-payment is 10% [D1-p1-1].", {"D1-p1-1": "Co-payment: 10% of admissible claim."})
    assert r.verdict == "ok", r.to_text()


# ---------- wording from the sample policies, as PyMuPDF reads it ----------

REAL = {
    "D1-p6-7": {"clause": "4.3", "text": "4.3. Cataract Treatment The Company shall indemnify medical expenses incurred "
                "for treatment of Cataract, subject to a limit of 25% of Sum Insured orRs.40,000/-, whichever is "
                "lower, per each eye in one policy year."},                                   # ICICI 4.3
    "D1-p8-4": {"clause": "3", "text": "3. Specific Waiting Period: (Code- Excl02) a) Expenses related to the "
                "treatment of the following listed conditions shall be excluded until the expiry of 24/36 months of "
                "continuous coverage."},                                                      # Go Digit D.I.3
    "D1-p9-4": {"clause": "2", "text": "2. Specified Disease/Procedure Waiting Period (Code - Excl02): i. Expenses "
                "as per Table A and Table B below shall be excluded until the expiry of 24 months and 48 months "
                "respectively of continuous coverage."},                                      # UIIC IV.A.2
}


@pytest.mark.parametrize("answer", [
    "Cataract is covered up to 25% of the sum insured or ₹40,000 per eye, whichever is lower [D1-p6-7].",
    "The specific waiting period is 24 months for some conditions and 36 months for others [D1-p8-4].",
    "Conditions in Table A have a 24-month waiting period [D1-p9-4].",
])
def test_real_wording_right_answers_pass(answer):
    r = check(answer, {k: dict(v) for k, v in REAL.items()})
    assert kinds(r) == [], r.to_text()


@pytest.mark.parametrize("answer", [
    "Cataract is covered up to ₹50,000 per eye [D1-p6-7].",
    "The specific waiting period is 12 months [D1-p8-4].",
])
def test_real_wording_wrong_answers_are_caught(answer):
    r = check(answer, {k: dict(v) for k, v in REAL.items()})
    assert kinds(r), r.to_text()


def test_a_question_number_next_to_a_shifted_input_is_not_a_misread_when_the_input_is_the_document_s(policy):
    # SBI Arogya Supreme, 2026-11-30: "1% of 10,00,000" (the room rent limit) was flagged as a misread of the
    # question's "10% co-payment", digits shifted by a power of ten; 1 (1%) is the document's own number
    q = "My sum insured is ₹5 lakh with a 10% co-payment. What is my room rent limit?"
    answer = "Room rent is payable up to ₹5,000 a day [D1-p4-1][D1-p2-1]."
    for calls in ([calc("percent_of(1, 500000)")],
                  [calc("500000 * 10 / 100"), calc("500000 * 1 / 100")],
                  [{"name": "date_after", "args": {}, "result": {"error": "no date"}}, calc("percent_of(1, 500000)")]):
        r = check(answer, policy, q, calls)
        assert kinds(r) == [], r.to_text()
    # a real misread still is one: asked 0.3, called with 0.03
    r = check("It is 15.", policy, "My bill is 0.3 of 500.", [calc("0.03 * 500")])
    assert kinds(r) == ["argument", "calculator-input"], r.to_text()
