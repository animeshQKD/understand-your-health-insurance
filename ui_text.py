"""
ui_text.py - the app's own words in each language: labels, messages, the warning after a sentence that failed a
check, and the notes under an answer (ui_text.json). The answers themselves are translated by a model
(translate.py); these words are written once and read, so that a warning never depends on a model.

    t("type_question", "hi")                      -> "कोई प्रश्न लिखें।"
    t("shorter_question", "bn", n=500)
    warning("amount", "mr")                       -> the warning for a sentence whose amount failed the check
    summary(result, "te")                         -> what was checked, as the line under the answer says it

The English of every entry is the English that app.py and agent.py show (tests/test_ui_text.py), so that a
change to the English cannot leave an old translation behind. A key or a language that is missing falls back
to English.
"""
import json
import os
import string

FILE = "ui_text.json"
_TEXT = {}


def _entries() -> dict:
    if not _TEXT:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), FILE)
        with open(path, encoding="utf-8") as f:
            _TEXT.update(json.load(f)["text"])
    return _TEXT


def has(key: str) -> bool:
    return key in _entries()


def t(key: str, language: str = "en", **values) -> str:
    entry = _entries()[key]
    text = entry.get(language) or entry["en"]
    return text.format(**values) if values else text


def fields(text: str) -> set:
    """The {names} a text is filled in with."""
    return {name for _lit, name, _spec, _conv in string.Formatter().parse(text) if name}


def warning(check: str, language: str) -> str:
    """agent.person_warning in the language: 'Not confirmed by the check: <what>; check it in the document.'"""
    key = "warn_" + check
    what = t(key if has(key) else "warn_default", language)
    return t("warning", language, what=what)


_COUNTS = (("numbers_checked", "count_numbers"), ("quotes_checked", "count_quotes"),
           ("durations_checked", "count_durations"), ("clauses_checked", "count_clauses"),
           ("amounts_checked", "count_amounts"), ("calculator_inputs_checked", "count_calculator"),
           ("dates_checked", "count_dates"))


def summary(result, language: str) -> str:
    """checks._summary in the language, from the same counts; each count as "numbers: 3", so that no noun has
    to agree with its number in any of the languages."""
    stats = getattr(result, "stats", None) or {}
    what = ", ".join(t(key, language, n=stats[name]) for name, key in _COUNTS if stats.get(name))
    if not what:
        return t("nothing_to_check", language)
    high = stats.get("problems_shown", sum(f.severity == "high" for f in result.findings))   # agent.py
    low = sum(f.severity != "high" for f in result.findings)
    head = t("summary_problems", language, n=high) if high else t("summary_no_problems", language)
    if low:
        head += " " + t("summary_notes", language, n=low)
    against = [t("count_passages", language, n=stats.get("sources", 0))]
    if stats.get("tool_calls"):
        against.append(t("count_tool_calls", language, n=stats["tool_calls"]))
    against.append(t("the_question", language))
    return f"{head} {t('summary_checked', language, what=what)} {t('summary_against', language, what=', '.join(against))}"
