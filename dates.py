"""
dates.py - dates: the date tool (when a waiting period ends) and the dates written in an answer.

The model never works out a date, as it never works out an amount (calculator.py). It calls

    waiting_period_end(start_date="2025-03-01", months=24)

with the date from which the person's cover has been continuous (they give it) and the period exactly as
the document gives it (months, years or days), and quotes the result:

    {"start": "1 March 2025", "period": "24 months", "ends_on": "28 February 2027",
     "first_day_after": "1 March 2027", "on": "24 November 2026", "ended": false, ...}

How a period is counted: the start date is day 1, so 24 months from 1 March 2025 are 1 March 2025 to
28 February 2027, as a policy year from 1 March runs to the last day of February. Months are added to the
start date and the period ends the day before; where the month has no such day, its last day is taken
(31 January + 1 month is 28 February, so that month ends on 27 February). The document's wording
("until the expiry of 24 months of continuous coverage after the date of inception of the first policy")
is the rule; the exact last day is for the insurer to confirm. That is said under every answer that uses
the tool (agent.DATE_NOTE).

find_dates() reads the dates an answer writes ("28 February 2027", "February 28, 2027", "28/02/2027",
"2027-02-28"; a date written with slashes or dots is read day first, as in India), so that checks.py can
test that each one is the person's own date, a date in the document, or a result of this tool.
"""
import calendar
import datetime
import re
from dataclasses import dataclass

NAME = "waiting_period_end"
TOOL_DESCRIPTION = (
    "Work out the date a waiting period ends; never work out a date yourself. start_date: the date from which "
    "the person's cover has been continuous, as YYYY-MM-DD (from 'Covered continuously since' or the "
    "question). The period exactly as the passage gives it: months (24), years (3) or days (30), one of them. "
    "on_date (optional, YYYY-MM-DD): the date to compare with, for example a treatment date the person gives; "
    "today if empty. Returns the last day of the period (ends_on), the day after it (first_day_after), and "
    "whether the period has ended by on_date.")
MAX_MONTHS = 120
MAX_DAYS = 3660

_MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
_MONTHS["sept"] = 9
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DAY = r"(?P<d>\d{1,2})(?:st|nd|rd|th)?"
_PATTERNS = [
    re.compile(rf"(?<![\w/.-]){_DAY}\s+(?:of\s+)?(?P<m>{_MONTH_ALT})\.?,?\s+(?P<y>\d{{4}})(?!\d)", re.I),
    re.compile(rf"(?<![\w/.-])(?P<m>{_MONTH_ALT})\.?\s+{_DAY},?\s+(?P<y>\d{{4}})(?!\d)", re.I),
    re.compile(r"(?<![\w/.-])(?P<y>\d{4})-(?P<mn>\d{1,2})-(?P<d>\d{1,2})(?![\w/-])"),
    re.compile(r"(?<![\w/.-])(?P<d>\d{1,2})[/.\-](?P<mn>\d{1,2})[/.\-](?P<y>\d{4})(?![\w/.-]|\.\d)"),
]


class DateError(ValueError):
    """An input the date tool does not accept; the message is written for the model."""


@dataclass
class FoundDate:
    start: int
    end: int
    text: str
    value: datetime.date


def _make(y, m, d):
    try:
        return datetime.date(int(y), int(m), int(d))
    except (TypeError, ValueError):
        return None


def find_dates(text: str) -> list:
    """Every whole date (day, month and year) in text, in order, without overlaps."""
    found = []
    for pat in _PATTERNS:
        for m in pat.finditer(text or ""):
            g = m.groupdict()
            month = _MONTHS.get(g["m"].lower().rstrip(".")) if g.get("m") else g.get("mn")
            value = _make(g["y"], month, g["d"])
            if value and not any(f.start < m.end() and m.start() < f.end for f in found):
                found.append(FoundDate(m.start(), m.end(), m.group(0), value))
    return sorted(found, key=lambda f: f.start)


def parse_date(text: str):
    """A date written alone ('1 March 2025', '01/03/2025', '2025-03-01'), or None."""
    text = (text or "").strip()
    ds = find_dates(text)
    return ds[0].value if len(ds) == 1 and ds[0].start == 0 and ds[0].end == len(text.rstrip(".")) else None


def format_date(d: datetime.date) -> str:
    return f"{d.day} {calendar.month_name[d.month]} {d.year}"


def add_months(d: datetime.date, months: int) -> datetime.date:
    """d plus whole months; the 31st of a month with fewer days becomes its last day."""
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    return datetime.date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def _whole(value, name: str) -> int:
    if value in (None, ""):
        return 0
    try:
        f = float(str(value).strip())
    except ValueError:
        raise DateError(f"{name} must be a whole number, as the passage gives it (got {value!r}).") from None
    if f != int(f) or f < 0:
        raise DateError(f"{name} must be a whole number of 0 or more (got {value!r}).")
    return int(f)


def waiting_period_end(start_date: str, months: int = 0, years: int = 0, days: int = 0, on_date: str = "",
                       today: datetime.date | None = None) -> dict:
    """The tool. Returns a dict, with "error" (and no dates) when an input is not accepted."""
    try:
        start = parse_date(str(start_date or ""))
        if start is None:
            raise DateError(f"start_date must be one date, as YYYY-MM-DD (got {start_date!r}).")
        m, y, n = _whole(months, "months"), _whole(years, "years"), _whole(days, "days")
        if sum(bool(v) for v in (m, y, n)) != 1:
            raise DateError("Give the period in one unit only, exactly as the passage gives it: months, years "
                            "or days.")
        today = today or datetime.date.today()
        on = parse_date(str(on_date)) if on_date else today
        if on is None:
            raise DateError(f"on_date must be one date, as YYYY-MM-DD, or empty for today (got {on_date!r}).")
        if m or y:
            total = m or 12 * y
            if total > MAX_MONTHS:
                raise DateError(f"A period of more than {MAX_MONTHS} months is not accepted.")
            first_after = add_months(start, total)
            period = f"{m} month{'s' if m != 1 else ''}" if m else f"{y} year{'s' if y != 1 else ''}"
        else:
            if n > MAX_DAYS:
                raise DateError(f"A period of more than {MAX_DAYS} days is not accepted.")
            first_after = start + datetime.timedelta(days=n)
            period = f"{n} day{'s' if n != 1 else ''}"
    except DateError as e:
        return {"error": str(e)}
    ends = first_after - datetime.timedelta(days=1)
    ended = on > ends
    return {"start": format_date(start), "period": period, "ends_on": format_date(ends),
            "first_day_after": format_date(first_after), "on": format_date(on), "ended": ended,
            "working": f"{period} counted from {format_date(start)} (as day 1) end on {format_date(ends)}; "
                       f"on {format_date(on)} {'they have ended' if ended else 'they have not ended yet'}"}
