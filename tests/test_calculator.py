from decimal import Decimal

import pytest

from calculator import calculate, format_indian


@pytest.mark.parametrize("value, text", [
    (0, "0"), (999, "999"), (1000, "1,000"), (5000, "5,000"), (100000, "1,00,000"), (500000, "5,00,000"),
    (1234567, "12,34,567"), (10000000, "1,00,00,000"), (1234567.5, "12,34,567.50"), (-25000, "-25,000"),
    (Decimal("4800.005"), "4,800.01"), (0.1, "0.10"),
])
def test_format_indian(value, text):
    assert format_indian(value) == text


@pytest.mark.parametrize("expr, value", [
    ("6000 - 5000", 1000),
    ("percent_of(1, 500000)", 5000),
    ("percent_of(10, 48000)", 4800),
    ("500000 * 1 / 100", 5000),
    ("0.1 + 0.2", 0.3),                       # exact: not 0.30000000000000004
    ("max(6000 - 5000, 0)", 1000),
    ("min(48000, 500000)", 48000),
    ("round(1000 / 3, 2)", 333.33),
    ("round(2.5)", 3),                         # half up, not Python's half to even
    ("(6000 - 5000) * 5", 5000),
    ("6000 × 2 ÷ 4", 3000),
    ("-5 + 10", 5),
    ("1% of 500000", 5000),                    # as gpt-oss-120b wrote it
    ("10 % of 48000", 4800),
    ("10 percent of 48000", 4800),
    ("1.5% of (6000 - 5000)", 15),
])
def test_values(expr, value):
    r = calculate(expr)
    assert "error" not in r, r
    assert r["value"] == value
    assert isinstance(r["value"], int) == isinstance(value, int)


def test_result_shows_working_and_inputs():
    r = calculate("percent_of(1, 500000)")
    assert r["value_indian"] == "5,000"
    assert r["working"] == ["1% of 5,00,000 = 5,000"]
    assert r["inputs"] == [1, 500000]
    r = calculate("6000 - 5000")
    assert r["working"] == ["6,000 − 5,000 = 1,000"]


def test_round_digits_are_not_inputs():
    assert calculate("round(1000 / 3, 2)")["inputs"] == [1000, 3]


@pytest.mark.parametrize("expr, says", [
    ("", "empty"),
    ("5,00,000 * 2", "without commas"),
    ("₹6000 - 5000", "plain numbers"),
    ("10% of 48,000", "without commas"),
    ("6000 - 10%", "percent_of"),
    ("10% of 48000 + 5% of 1000", "percent_of"),
    ("2 ** 10", "powers"),
    ("sum_insured * 0.01", "write the number itself"),
    ("__import__('os')", "only numbers"),
    ("open('x')", "only numbers"),
    ("6000 / 0", "division by zero"),
    ("percent_of(10)", "two numbers"),
    ("round(2.5, 1 + 1)", "written as a number"),
    ("round(2.5, 9)", "0 to 4"),
    ("6000 -", "not an arithmetic expression"),
    ("'6000'", "only numbers"),
    ("True + 1", "only numbers"),
    ("1" * 201, "longer than"),
])
def test_errors_say_what_to_change(expr, says):
    r = calculate(expr)
    assert "value" not in r
    assert says in r["error"]


def test_percent_of_in_words_keeps_its_inputs():
    r = calculate("1% of 500000")
    assert r["inputs"] == [1, 500000] and r["working"] == ["1% of 5,00,000 = 5,000"]
    assert r["expression"] == "1% of 500000"             # shown as the model wrote it
