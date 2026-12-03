"""What traceground 0.2.0 does on insurance wording, measured on 2026-11-22 and pinned here, so that a
change in traceground shows up as a failing test. The first five are the handoff's table (section 4); the
others are the gaps that checks.py closes."""
from importlib.metadata import version

from traceground import check_answer

SRC = ("Sum Insured: Rs. 5,00,000. Co-payment: 10% of admissible claim. "
       "Room rent: up to 1% of the Sum Insured per day. Waiting period: 2 years.")


def verdict(answer, sources=SRC, **kw):
    return check_answer(answer, sources=sources, **kw).verdict


def test_version():
    assert version("traceground") == "0.2.0"


def test_handoff_table():
    assert verdict("The sum insured is ₹5 lakh.") == "ok"
    assert verdict("बीमा राशि ₹5,00,000 है।") == "ok"
    assert verdict("The co-payment is 20%.") == "problems"
    assert verdict("Room rent is capped at 1% of the sum insured, that is ₹5,000 per day.") == "problems"
    assert verdict("The waiting period is 24 months.") == "problems"


def test_a_calculator_result_in_the_trace_clears_the_computed_amount():
    trace = [{"name": "calculate", "args": {"expression": "percent_of(1, 500000)"}, "result": {"value": 5000}}]
    assert verdict("Room rent is capped at 1% of the sum insured, that is ₹5,000 per day.", trace=trace) == "ok"
    assert verdict("Room rent is capped at 1% of the sum insured, that is ₹6,000 per day.", trace=trace) == "problems"


def test_gap_number_of_an_uncited_passage_passes():
    src = {"D1-p3-1": "Plan A: Co-payment 10%.", "D1-p3-2": "Plan B: Co-payment 20%."}
    assert verdict("For Plan A the co-payment is 20% [D1-p3-1].", sources=src) == "ok"


def test_gap_small_durations_are_not_checked():
    assert verdict("The waiting period is 3 years.") == "ok"


def test_gap_clause_numbers_are_not_checked():
    src = {"D1-p7-2": "4.2 Co-payment: 10% of admissible claim."}
    assert verdict("Under clause 4.3, the co-payment is 10% [D1-p7-2].", sources=src) == "ok"


def test_gap_months_and_years_even_in_brackets():
    assert verdict("The waiting period is 24 months (2 years).") == "problems"


def test_gap_a_decimal_point_in_a_citation_id_is_read_as_a_number():
    src = {"D1-p7-4.2": "Co-payment: 10% of admissible claim."}
    r = check_answer("The co-payment is 10% [D1-p7-4.2].", sources=src)
    assert r.verdict == "problems" and r.findings[0].text == "4.2"


def test_gap_a_scaled_amount_or_a_whole_number_rounds_to_a_clause_number():
    assert verdict("The sum insured is ₹6 lakh.", sources="6.2 Expenses for cataract.") == "ok"
    assert verdict("The sum insured is ₹2 crore.", sources="2.1 Sum insured.") == "ok"
    assert verdict("The co-payment is 6%.", sources="6.2 Expenses for cataract.") == "ok"
    assert verdict("The sum insured is ₹6 lakh.", sources="Sum insured Rs. 5,00,000.") == "problems"
