"""
units.py - durations in an answer and in the document: "24 months", "2 years", "thirty (30) days",
"a 48-month waiting period".

traceground 0.2.0 does not convert months and years ("24 months" against "Waiting period: 2 years" is
reported as unsupported) and does not check whole numbers from 0 to 10 ("2 years" against "3 years" is
not checked at all). Waiting periods are where an insurance answer goes wrong most, so checks.py uses
this module to check every duration itself.

Two groups are compared, each in one unit:
    months and years  -> months   (1 year = 12 months)
    days and weeks    -> days     (1 week = 7 days)
Days are never compared with months or years (30 days is not "a month" in a policy; 365 days is not
always "a year"): such a pair is left unchecked.
"""
import re
from dataclasses import dataclass

FILES_VERSION = "2026-11-23a"

_UNITS = {"day": ("d", 1), "days": ("d", 1), "week": ("d", 7), "weeks": ("d", 7),
          "month": ("m", 1), "months": ("m", 1), "year": ("m", 12), "years": ("m", 12),
          "yr": ("m", 12), "yrs": ("m", 12)}
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
         "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
         "ninety": 90}
WORDS = {w: i for i, w in enumerate(_ONES)}
WORDS.update(_TENS)
for _t, _v in _TENS.items():
    for _i in range(1, 10):
        for _sep in (" ", "-"):
            WORDS[f"{_t}{_sep}{_ONES[_i]}"] = _v + _i
WORDS.update({"one hundred": 100, "hundred": 100})
# "a"/"an" are not read as 1: "₹5,000 a day" is a rate, not a duration of one day.

_WORD_ALT = "|".join(sorted((re.escape(w).replace(r"\ ", r"\s+") for w in WORDS), key=len, reverse=True))
_UNIT_ALT = r"days?|weeks?|months?|years?|yrs?"
# "24 months", "24-month", "thirty days", "twenty four (24) months", "48 (forty eight) months"
_DURATION = re.compile(
    rf"(?<![\w.,])(?:(?P<num>\d+(?:\.\d+)?)|(?P<word>{_WORD_ALT}))"
    rf"(?:\s*\((?:\d+|(?:{_WORD_ALT}))\))?"
    rf"[\s\-]*(?P<unit>{_UNIT_ALT})\b", re.I)


@dataclass
class Duration:
    start: int              # span in the text
    end: int
    text: str               # as written: "24 months"
    number_start: int       # span of the number alone ("24"), to match traceground's findings
    number_end: int
    group: str              # "m" (months and years) or "d" (days and weeks)
    amount: float           # in months for group "m", in days for group "d"


# numbers that share the unit of the duration after them: "24/36 months", "24 and 48 months respectively",
# "15, 30 or 60 days", "2 to 4 years"
_SHARED = re.compile(r"(?<![\w.,/])(\d+)\s*(?:/|,|\bor\b|\band\b|\bto\b|-|–)\s*$", re.I)
_NOT_SHARED = re.compile(r"(?:clause|section|code|excl|no\.?|page|item|list|table|point|₹|rs\.?|inr)\s*$", re.I)


def _shared(text, start, group, factor):
    """Durations for the numbers right before text[start:] that share its unit."""
    out = []
    while True:
        m = _SHARED.search(text[max(0, start - 24):start])
        if not m:
            return out
        offset = max(0, start - 24)
        ns, ne = offset + m.start(1), offset + m.end(1)
        if _NOT_SHARED.search(text[max(0, ns - 12):ns]):
            return out
        out.append((ns, ne, float(text[ns:ne]) * factor))
        start = ns


def find_durations(text: str) -> list:
    """Every duration in `text`, in order. In "24/36 months" both 24 and 36 are durations in months."""
    out = []
    for m in _DURATION.finditer(text):
        unit = m.group("unit").lower()
        group, factor = _UNITS[unit]
        if m.group("num"):
            value, ns, ne = float(m.group("num")), m.start("num"), m.end("num")
        else:
            word = re.sub(r"[\s\-]+", " ", m.group("word").lower())
            value = WORDS.get(word, WORDS.get(word.replace(" ", "-")))
            if value is None:
                continue
            ns, ne = m.start("word"), m.end("word")
        out.append(Duration(m.start(), m.end(), m.group(0), ns, ne, group, value * factor))
        if m.group("num"):
            for s0, e0, amount in _shared(text, m.start(), group, factor):
                out.append(Duration(s0, m.end(), text[s0:m.end()], s0, e0, group, amount))
    return sorted(out, key=lambda d: d.number_start)


def equivalent(a: Duration, b: Duration) -> bool:
    return a.group == b.group and abs(a.amount - b.amount) < 1e-9


def equation(d: Duration) -> str:
    """'2 years = 24 months', '2 weeks = 14 days'; '' when there is no other whole unit to give."""
    if d.group == "m" and d.amount >= 12 and d.amount % 12 == 0:
        y, m = int(d.amount // 12), int(d.amount)
        return f"{y} year{'s' if y != 1 else ''} = {m} months"
    if d.group == "d" and d.amount >= 7 and d.amount % 7 == 0:
        w, n = int(d.amount // 7), int(d.amount)
        return f"{w} week{'s' if w != 1 else ''} = {n} days"
    return ""


def describe(d: Duration) -> str:
    """'24 months' / '2 years (24 months)' style text for messages."""
    if d.group == "m":
        months = d.amount
        if months % 12 == 0 and months >= 12:
            y = int(months // 12)
            return f"{y} year{'s' if y != 1 else ''} ({int(months)} months)"
        return f"{months:g} month{'s' if months != 1 else ''}"
    days = d.amount
    if days % 7 == 0 and days >= 7:
        w = int(days // 7)
        return f"{w} week{'s' if w != 1 else ''} ({int(days)} days)"
    return f"{days:g} day{'s' if days != 1 else ''}"
