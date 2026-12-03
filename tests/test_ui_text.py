"""ui_text.json: every entry in every language, with the same {fields} and numbers as its English, in the
language's script; and the English of every entry is the English the app shows."""
import json
import os
import types

import pytest

import agent
import app
import checks
import translate
import ui_text

ENTRIES = json.load(open(os.path.join(os.path.dirname(ui_text.__file__), ui_text.FILE), encoding="utf-8"))["text"]
OTHERS = [code for code in translate.LANGUAGES if code != "en"]


def test_every_entry_is_in_every_language_with_the_same_fields_and_numbers():
    for key, entry in ENTRIES.items():
        assert set(entry) == set(translate.LANGUAGES), key
        for code in OTHERS:
            assert entry[code].strip(), (key, code)
            assert ui_text.fields(entry[code]) == ui_text.fields(entry["en"]), (key, code)
            assert translate.numbers(entry[code]) == translate.numbers(entry["en"]), (key, code)


def test_every_translation_is_in_its_script():
    for key, entry in ENTRIES.items():
        if key == "language":                    # the menu's label: one line in all the scripts
            continue
        for code in OTHERS:
            text = entry[code].replace("{", " ").replace("}", " ")
            for name in ui_text.fields(entry[code]):
                text = text.replace(name, " ")
            if any(c.isalpha() for c in text):
                assert translate._in_script(text, code), (key, code)


def test_the_english_is_what_the_app_shows():
    # the warnings after a sentence (agent.person_warning)
    for check, what in agent._FOR_THE_PERSON.items():
        assert ENTRIES["warn_" + check]["en"] == what, check
        f = types.SimpleNamespace(check=check)
        assert ui_text.warning(check, "en") == agent.person_warning(f)
    assert ui_text.warning("no-such-check", "en") == agent.person_warning(types.SimpleNamespace(check="x"))
    assert ENTRIES["disclaimer"]["en"] == agent.DISCLAIMER and ENTRIES["date_note"]["en"] == agent.DATE_NOTE
    # the app's own sentences in an answer (translate._fixed)
    assert ENTRIES["conditions_head"]["en"] == checks.CONDITIONS_HEAD
    assert ENTRIES["nothing_found_1"]["en"] + " " + ENTRIES["nothing_found_2"]["en"] == agent.NOTHING_FOUND
    assert agent.NOT_CHECKED == "Not confirmed by the check"
    # the messages of app.py, as they were before the languages
    assert app.limit_message(60, "session") == ("The limit of questions per hour for this page is reached (to share "
                                                "the free models fairly). Please try again in about 1 minute.")
    assert app.limit_message(600, "address") == ("The limit of questions per hour for your network address is "
                                                 "reached (to share the free models fairly). Please try again in "
                                                 "about 10 minutes.")
    assert app.SINCE_FORMAT == "Please write the date like 01/03/2025 (day/month/year) or 1 March 2025."
    empty = {"durations_checked": 0, "clauses_checked": 0, "amounts_checked": 0, "calculator_inputs_checked": 0}
    assert checks._summary("ok", 0, 0, empty, "q") == ENTRIES["nothing_to_check"]["en"]


def test_a_missing_language_falls_back_to_english():
    assert ui_text.t("type_question", "xx") == "Type a question."
    assert ui_text.t("shorter_question", "hi", n=500) == "कृपया छोटा प्रश्न पूछें (अधिकतम 500 अक्षर)।"


def test_the_summary_in_a_language_has_the_counts_of_the_english_one():
    finding = types.SimpleNamespace(severity="high")
    note = types.SimpleNamespace(severity="low")
    stats = {"numbers_checked": 3, "quotes_checked": 1, "durations_checked": 0, "clauses_checked": 2,
             "amounts_checked": 0, "calculator_inputs_checked": 0, "sources": 5, "tool_calls": 2}
    result = types.SimpleNamespace(stats=stats, findings=[finding, note])
    english = checks._summary("problems", 1, 1, stats, "q")
    assert english == ("1 problem and 1 note. Checked 3 numbers, 1 quote, 2 clause numbers against 5 passages, "
                       "2 tool calls and the question.")
    assert ui_text.summary(result, "en") == ("Problems: 1. Notes: 1. Checked: numbers: 3, quotes: 1, clause numbers: "
                                             "2. Against: passages of the document: 5, tool calls: 2, the question.")
    hindi = ui_text.summary(result, "hi")
    assert hindi == ("समस्याएँ: 1। टिप्पणियाँ: 1। जाँचे गए: संख्याएँ: 3, उद्धरण: 1, खंड संख्याएँ: 2। "
                     "इनसे मिलाकर: दस्तावेज़ के अंश: 5, टूल कॉल: 2, प्रश्न।")
    nothing = types.SimpleNamespace(stats={"sources": 4}, findings=[])
    assert ui_text.summary(nothing, "te") == ENTRIES["nothing_to_check"]["te"]


@pytest.mark.parametrize("code", OTHERS)
def test_the_insurance_words_are_the_glossary_words(code):
    words = translate.glossary(code)
    for key in ("since_info", "warn_conditions-part"):
        text = ENTRIES[key][code]
        assert words["waiting period"].split()[0] in text, (key, code)
