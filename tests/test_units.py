import pytest

from units import describe, equivalent, find_durations


def one(text):
    ds = find_durations(text)
    assert len(ds) == 1, ds
    return ds[0]


@pytest.mark.parametrize("text, group, amount, written", [
    ("24 months", "m", 24, "24 months"),
    ("2 years", "m", 24, "2 years"),
    ("a waiting period of 1 year", "m", 12, "1 year"),
    ("a 48-month waiting period", "m", 48, "48-month"),
    ("two (2) years", "m", 24, "two (2) years"),
    ("twenty four (24) months", "m", 24, "twenty four (24) months"),
    ("48 (forty eight) months", "m", 48, "48 (forty eight) months"),
    ("thirty-six months", "m", 36, "thirty-six months"),
    ("thirty days", "d", 30, "thirty days"),
    ("within 15 days of discharge", "d", 15, "15 days"),
    ("2 weeks", "d", 14, "2 weeks"),
    ("1.5 years", "m", 18, "1.5 years"),
    ("3 yrs", "m", 36, "3 yrs"),
])
def test_find(text, group, amount, written):
    d = one(text)
    assert (d.group, d.amount, d.text) == (group, amount, written)


def test_number_span_is_the_number_only():
    text = "after 24 months [D1-p5-1]"
    d = one(text)
    assert text[d.number_start:d.number_end] == "24"


@pytest.mark.parametrize("text", ["5 lakh", "₹5,000 per day", "₹5,000 a day", "a year", "age 61 and above",
                                  "Rs. 1,000", "a days",
                                  "Plan 2", "clause 4.2", "the first year", "D1-p5-1"])
def test_no_duration(text):
    assert find_durations(text) == []


def test_two_in_one_sentence():
    ds = find_durations("30 days for illness and 2 years for cataract")
    assert [(d.group, d.amount) for d in ds] == [("d", 30), ("m", 24)]


def test_equivalent():
    assert equivalent(one("24 months"), one("two (2) years"))
    assert equivalent(one("2 weeks"), one("14 days"))
    assert not equivalent(one("30 days"), one("1 month"))        # never compared across the groups
    assert not equivalent(one("365 days"), one("1 year"))
    assert not equivalent(one("18 months"), one("2 years"))


def test_describe():
    assert describe(one("2 years")) == "2 years (24 months)"
    assert describe(one("18 months")) == "18 months"
    assert describe(one("1 month")) == "1 month"
    assert describe(one("14 days")) == "2 weeks (14 days)"
    assert describe(one("1 day")) == "1 day"


def test_equation():
    from units import equation
    assert equation(one("24 months")) == "2 years = 24 months"
    assert equation(one("1 year")) == "1 year = 12 months"
    assert equation(one("18 months")) == ""
    assert equation(one("14 days")) == "2 weeks = 14 days"


@pytest.mark.parametrize("text, months_or_days", [
    ("excluded until the expiry of 24/36 months of continuous coverage", [24, 36]),     # Go Digit, Excl02
    ("24 months and 48 months respectively", [24, 48]),
    ("24 and 48 months respectively", [24, 48]),                                       # UIIC, Excl02
    ("15, 30 or 60 days", [15, 30, 60]),
    ("2 to 4 years", [24, 48]),
    ("under Clause 3 and 24 months", [24]),
    ("Rs. 500/30 days", [30]),
    ("(Code- Excl02) or 36 months", [36]),
])
def test_numbers_sharing_a_unit(text, months_or_days):
    assert [d.amount for d in find_durations(text)] == months_or_days
