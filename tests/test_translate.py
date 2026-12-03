"""translate.py, offline: a stand-in model 'translates' each word into a Devanagari word and keeps numbers,
citations, quotation markers and clause numbers, unless told to break one."""
import json
import re

import checks
import translate

KEEP = re.compile(r"\[(?:\s*D\d+-p\d+-\d+\s*,?)+\]|<q\d+/>|[A-Z]\.[A-Z0-9.]+|Excl\d+|\d[\d,.%]*")


def fake_hindi(text: str) -> str:
    out, last = [], 0
    for m in KEEP.finditer(text):
        out.append(re.sub(r"[A-Za-z]+", "शब्द", text[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(re.sub(r"[A-Za-z]+", "शब्द", text[last:]))
    return "".join(out)


class Reply:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    """Translates with fake_hindi; break_ids: {id: how many calls still break it} (a number is changed)."""

    def __init__(self, break_ids=None, question=None):
        self.break_ids, self.calls, self.question = dict(break_ids or {}), [], question

    def invoke(self, messages):
        payload = messages[-1].content
        self.calls.append(payload)
        if self.question is not None:
            return Reply(self.question.pop(0))
        items = json.loads(payload)["items"]
        out = []
        for it in items:
            t = fake_hindi(it["text"])
            if self.break_ids.get(it["id"], 0) > 0:
                self.break_ids[it["id"]] -= 1
                t = t.replace("5,000", "50,000")
            out.append({"id": it["id"], "text": t})
        return Reply("```json\n" + json.dumps({"items": out}, ensure_ascii=False) + "\n```")


def test_numbers_are_read_whatever_the_digits_and_commas():
    assert translate.numbers("Rs. 5,00,000 or ₹500,000 [x]") == {"500000"}
    assert translate.numbers("५,००,००० रुपये, ৩০ দিন, ౨ సంవత్సరాలు") == {"500000", "30", "2"}
    assert translate.numbers("1.50% and 2%") == {"1.5", "2"}
    assert translate.numbers("two years") == set()


def test_a_faithful_translation_passes():
    en = "Room rent is covered up to Rs. 5,000 per day under clause C.I.2 [D1-p8-5]."
    assert translate.check(en, fake_hindi(en), "hi") == []


def test_each_kind_of_fault_is_found():
    en = "Room rent is covered up to Rs. 5,000 per day under clause C.I.2 (Excl02), as <q1/> says [D1-p8-5]."
    good = fake_hindi(en)
    assert translate.check(en, good.replace("[D1-p8-5]", ""), "hi") == ["the citation [D1-p8-5] is missing"]
    assert translate.check(en, good.replace("C.I.2", "C.I.21"), "hi") == [
        "the clause number C.I.2 is missing", "a number is missing: 2", "a number was added: 21"]
    assert translate.check(en, good.replace("Excl02", "Excl03"), "hi") == [
        "the clause number Excl02 is missing", "a number is missing: 02", "a number was added: 03"]
    assert translate.check(en, good.replace("<q1/>", ""), "hi") == ["the quotation <q1/> is missing or repeated"]
    assert translate.check(en, good.replace("5,000", "50,000"), "hi") == [
        "a number is missing: 5000", "a number was added: 50000"]
    assert translate.check(en, en, "hi") == ["it is not in Hindi script", "it was not translated"]
    assert translate.check(en, good.replace("शब्द", "শব্দ"), "hi") == ["it is not in Hindi script"]
    assert translate.check(en, good.replace("5,000", "५,०००"), "hi") == []        # Devanagari digits


def test_quotations_stay_in_english_with_their_translation():
    answer = ('The policy pays "up to Rs. 5,000 per day" for room rent [D1-p8-5]. '
              'Treatment abroad is not covered [D1-p11-4].')
    t = translate.from_english(answer, "hi", FakeLLM())
    assert t.left_in_english == 0
    assert '“शब्द शब्द शब्द. 5,000 शब्द शब्द” (मूल: "up to Rs. 5,000 per day")' in t.text
    assert t.text.endswith("[D1-p11-4]।") and t.text.count("[D1-p8-5]") == 1
    assert [e for e, _t, _p in t.sentences] == ['The policy pays "up to Rs. 5,000 per day" for room rent [D1-p8-5].',
                                                "Treatment abroad is not covered [D1-p11-4]."]


def test_a_sentence_that_fails_twice_is_left_in_english_with_the_reason():
    answer = "Room rent is paid up to Rs. 5,000 per day [D1-p8-5]. ICU is paid at actuals [D1-p8-5]."
    once = FakeLLM(break_ids={1: 1})                       # breaks sentence 1 once: the second call is right
    t = translate.from_english(answer, "hi", once)
    assert t.left_in_english == 0 and len(once.calls) == 2
    assert json.loads(once.calls[1])["items"] == [{"id": 1, "text": answer.split(" ICU")[0]}]   # only the one
    twice = FakeLLM(break_ids={1: 2})
    t = translate.from_english(answer, "hi", twice)
    assert t.left_in_english == 1 and len(twice.calls) == 2
    assert t.sentences[0] == ("Room rent is paid up to Rs. 5,000 per day [D1-p8-5].", None,
                              ["a number is missing: 5000", "a number was added: 50000"])
    assert t.text.startswith("Room rent is paid up to Rs. 5,000 per day [D1-p8-5]. शब्द")
    assert t.rejected == {0: "शब्द शब्द शब्द शब्द शब्द शब्द शब्द. 50,000 शब्द शब्द [D1-p8-5]."}


def test_english_is_left_as_it_is():
    llm = FakeLLM()
    t = translate.from_english("Covered [D1-p1-1].", "en", llm)
    assert t.text == "Covered [D1-p1-1]." and llm.calls == []


def test_a_question_whose_numbers_change_is_translated_again():
    llm = FakeLLM(question=["Is room rent covered up to Rs. 50,000?", "Is room rent covered up to Rs. 5,000?"])
    assert translate.to_english("क्या कमरे का किराया ५,००० रुपये तक मिलता है?", "hi", llm) == (
        "Is room rent covered up to Rs. 5,000?", [])
    bad = FakeLLM(question=["Rs. 50,000?", "Rs. 50,000?"])
    assert translate.to_english("५,००० रुपये?", "hi", bad) == ("Rs. 50,000?", ["the numbers differ"])


def test_a_line_that_is_only_a_quotation_needs_no_call_for_itself():
    answer = 'The policy says:\n- "Coverage is not available during the grace period." [D1-p43-3]'
    llm = FakeLLM()
    t = translate.from_english(answer, "hi", llm)
    assert t.left_in_english == 0 and len(llm.calls) == 1
    assert [i["text"] for i in json.loads(llm.calls[0])["items"]] == [
        "The policy says:", "Coverage is not available during the grace period."]
    assert t.text.endswith('- “शब्द शब्द शब्द शब्द शब्द शब्द शब्द शब्द.” (मूल: '
                           '"Coverage is not available during the grace period.") [D1-p43-3]')


def test_the_complete_items_of_a_cut_off_reply_are_kept():
    cut = '{"items": [{"id": 1, "text": "पहला \\"वाक्य\\" [D1-p1-1]."}, {"id": 2, "text": "दूसरा अधूरा'
    assert translate._parse(cut) == {1: 'पहला "वाक्य" [D1-p1-1].'}


class CutOff(FakeLLM):
    """Replies cut off after item 1, as a model stopped at its token limit: no other item comes back."""

    def invoke(self, messages):
        items = json.loads(super().invoke(messages).content.strip("`json\n"))["items"]
        first = json.dumps([i for i in items if i["id"] == 1], ensure_ascii=False)[1:-1]
        reply = Reply('{"items": [' + first + (", " if first else "") + '{"id": 2, "text": "कटा')
        reply.response_metadata = {"finish_reason": "length"}
        return reply


def test_a_sentence_lost_in_a_cut_off_reply_says_so():
    answer = "Room rent is paid [D1-p8-5]. ICU is paid at actuals [D1-p8-6]."
    t = translate.from_english(answer, "hi", CutOff())
    assert t.sentences[0][1] is not None
    assert t.sentences[1] == ("ICU is paid at actuals [D1-p8-6].", None,
                              ["no translation came back (the reply was cut off at its token limit)"])


def test_batches_go_out_together_each_in_the_callers_session():
    import session
    seen = []

    class Watch(FakeLLM):
        def invoke(self, messages):
            seen.append(session.current().id)
            return super().invoke(messages)

    sentences = [f"Clause {n} pays up to Rs. {n},000 for item number {n} of the list [D1-p{n}-1]." for n in range(1, 21)]
    me = session.get("translate-test")
    token = session._CURRENT.set(me)
    try:
        t = translate.from_english(" ".join(sentences), "hi", Watch())
    finally:
        session._CURRENT.reset(token)
    assert t.left_in_english == 0 and len(seen) == len(translate._batches(
        {i: s for i, s in enumerate(sentences, 1)})) > 1
    assert set(seen) == {"translate-test"}


def test_vowel_signs_count_and_english_in_brackets_does_not():
    assert translate.check("- AYUSH claims <q1/> [D1-p14-2].", "- AYUSH দাবিগুলি <q1/> [D1-p14-2]।", "bn") == []
    assert translate.check("Conditions and exclusions found:",
                           "শর্ত ও বর্জন (Conditions and exclusions) পাওয়া গেছে:", "bn") == []
    assert translate.check("Conditions and exclusions found:", "Conditions and exclusions (শর্ত) found:",
                           "bn") == ["it is not in Bengali script", "English words were left: and, exclusions, found"]


def test_the_listed_words_reach_the_prompt_and_are_counted():
    assert len(translate.glossary("bn")) == len(translate.glossary("te")) == 33
    assert "Sum Insured = বিমা রাশি" in translate._prompt("bn") and "digits 0-9" in translate._prompt("bn")
    en = "Pre-hospitalization expenses up to the Sum Insured; a co payment of 10% after hospitalisation."
    assert translate.terms_used(en, "ভর্তির আগের খরচ বিমা রাশি পর্যন্ত; 10% কো-পেমেন্ট হাসপাতালে ভর্তির পরে।", "bn") == (4, 4)
    assert translate.terms_used(en, "ভর্তির আগের খরচ বীমাকৃত অর্থ পর্যন্ত; 10% কো-পেমেন্ট।", "bn") == (4, 2)


def test_a_number_in_words_may_come_back_in_digits():
    assert translate.word_numbers("three days, sixty continuous months, twenty-four hours") == {"3", "60", "24"}
    en = "It is covered only if the treatment exceeds three days [D1-p13-1]."
    assert translate.check(en, "उपचार 3 दिन से अधिक हो तभी कवर है [D1-p13-1]।", "hi") == []
    assert translate.check(en, "उपचार 4 दिन से अधिक हो तभी कवर है [D1-p13-1]।", "hi") == [
        "a number written in words is missing (write it in digits): 3", "a number was added: 4"]
    assert translate.check(en, "उपचार तीन दिन से अधिक हो तभी कवर है [D1-p13-1]।", "hi") == []    # its own word


def test_a_number_in_words_that_comes_back_wrong_is_found():
    # eval_translate.py, 2026-11-30, gpt-oss-120b: "sixty" came back as ছয়টি (six) and passed
    en = ("Wherever, the Sum Insured is enhanced, completion of sixty continuous months would be applicable from the "
          "date of enhancement of Sum Insured only on the enhanced limits [D1-p18-1].")
    six = "যেখানে, বিমা রাশি বৃদ্ধি পায়, তখন ছয়টি ধারাবাহিক মাসের সমাপ্তি শুধুমাত্র বৃদ্ধি করা সীমার উপর প্রযোজ্য হবে [D1-p18-1]।"
    assert translate.check(en, six, "bn") == ["a number written in words is missing (write it in digits): 60"]
    assert translate.check(en, six.replace("ছয়টি", "60টি"), "bn") == []
    # up to 12, the language's word is enough; "one" is not checked ("from one insurer to another")
    assert translate.word_numbers_lost("notified three months before", "তিন মাস আগে জানানো হবে", "bn") == []
    assert translate.word_numbers_lost("twelve (12) months", "বারো (12) মাস", "bn") == []
    assert translate.word_numbers_lost("from one insurer to another", "অন্য বিমা কোম্পানিতে", "bn") == []
    assert translate.word_numbers_lost("within seven days", "সাত দিনের মধ্যে", "bn") == []
    assert translate.word_numbers_lost("within seven days", "सात दिनों के भीतर", "hi") == []
    assert translate.word_numbers_lost("within seven days", "ఏడు రోజుల్లో", "te") == []
    assert translate.word_numbers_lost("within seven days", "सात दिवसांत", "mr") == []
    assert translate.word_numbers_lost("within seven days", "আট দিনের মধ্যে", "bn") == ["7"]


def test_english_words_left_in_a_translation_are_found():
    en = "This policy would however be subject to all limits [D1-p18-1]."
    assert translate.check(en, "ఈ పాలసీ nevertheless అన్ని పరిమితులకు subject ఉంటుంది [D1-p18-1].", "te") == [
        "English words were left: nevertheless, subject"]
    assert translate.english_left('AYUSH ও GST, "not covered" (Sum Insured) [D1-p1-1] https://nppa.gov.in/x') == []


class NoMarks(FakeLLM):
    """Drops a list item's "- " from its translation, as DeepSeek did (2026-11-29, the app, Bengali)."""

    def invoke(self, messages):
        reply = super().invoke(messages)
        items = json.loads(reply.content.strip("`json\n"))["items"]
        return Reply(json.dumps({"items": [dict(i, text=i["text"].lstrip("-* ")) for i in items]},
                                ensure_ascii=False))


def test_the_items_of_a_list_keep_their_marks():
    answer = ("Conditions and exclusions found:\n- Cataract has a sub-limit of 25% [D1-p7-1]\n"
              "* A waiting period of 24 months applies [D1-p9-2]\n2. Accidents are excepted [D1-p9-3]")
    llm = NoMarks()
    t = translate.from_english(answer, "hi", llm)
    sent = [i["text"] for i in json.loads(llm.calls[0])["items"]]
    # the heading is the app's own sentence: from ui_text.json, not sent to the model
    assert sent[0] == "Cataract has a sub-limit of 25% [D1-p7-1]" and sent[2] == "Accidents are excepted [D1-p9-3]"
    lines = t.text.split("\n")
    assert lines[0] == "पाई गई शर्तें और अपवर्जन:" and len(sent) == 3
    assert [line[:3] for line in lines[1:]] == ["- श", "* श", "2. "] and t.left_in_english == 0
    assert t.sentences[1][0] == "- Cataract has a sub-limit of 25% [D1-p7-1]" and t.sentences[1][1].startswith("- श")


class ScriptDigits(FakeLLM):
    """Writes the numbers in Bengali digits, as DeepSeek did in one sentence (2026-11-29, the app)."""

    def invoke(self, messages):
        reply = super().invoke(messages)
        to = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
        items = json.loads(reply.content.strip("`json\n"))["items"]
        def bengali(text):          # the digits of the words, not of a citation or a quotation marker
            return re.sub(r"\[[^\]]*\]|<q\d+/>|[^\[<]+", lambda m: m.group(0) if m.group(0)[0] in "[<"
                          else m.group(0).translate(to), text.replace("शब्द", "শব্দ"))
        return Reply(json.dumps({"items": [dict(i, text=bengali(i["text"])) for i in items]}, ensure_ascii=False))


def test_the_digits_of_a_translation_are_0_to_9():
    answer = 'Cataract is paid up to 25% or Rs. 40,000 per eye: "Up to 25% of Sum Insured" [D1-p7-1].'
    t = translate.from_english(answer, "bn", ScriptDigits())
    assert t.left_in_english == 0 and " 25% " in t.text and ". 40,000 " in t.text and "[D1-p7-1]" in t.text
    assert not any("০" <= c <= "৯" for c in t.text)


class Sloppy(FakeLLM):
    """Puts a "- " before every translation and its citation after its full stop, as DeepSeek did in the
    app (2026-11-29): "- শব্দ শব্দ। [D1-p7-1]"."""

    def invoke(self, messages):
        reply = super().invoke(messages)
        items = json.loads(reply.content.strip("`json\n"))["items"]
        out = []
        for i in items:
            t = i["text"].replace("शब्द", "শব্দ")
            m = re.search(r"\s*(\[[^\]]+\])\s*\.?$", t)
            if m:
                t = t[:m.start()] + "। " + m.group(1)
            out.append(dict(i, text="- " + t))
        return Reply(json.dumps({"items": out}, ensure_ascii=False))


def test_the_app_s_own_sentences_come_from_the_table_and_a_model_s_slips_are_undone():
    answer = (f"Cataract is covered [D1-p7-1].\n\n**{checks.CONDITIONS_HEAD}**\n"
              f"- {checks.NONE_FOUND}")
    llm = Sloppy()
    t = translate.from_english(answer, "bn", llm)
    assert [i["text"] for i in json.loads(llm.calls[0])["items"]] == ["Cataract is covered [D1-p7-1]."]
    assert t.text == ("শব্দ শব্দ শব্দ [D1-p7-1]।\n\n**যে শর্ত ও বর্জন পাওয়া গেছে:**\n"
                      "- এই প্রশ্নের জন্য খোঁজা ক্লজগুলিতে কিছু পাওয়া যায়নি।")
    assert t.left_in_english == 0


def test_the_answer_when_nothing_matches_is_translated_without_a_model():
    import agent
    llm = FakeLLM()
    t = translate.from_english(agent.NOTHING_FOUND, "te", llm)
    assert not llm.calls and t.text == ("ఈ పత్రం దీని గురించి ఏమీ చెప్పదు: దానిలోని ఏ భాగమూ ప్రశ్నకు సరిపోలదు. "
                                        "మీ పాలసీలో వాడిన పదాలతో అడగండి, లేదా నిబంధన పేరు చెప్పండి.")


def test_the_question_s_money_is_rupees():
    llm = FakeLLM()
    llm.invoke = lambda messages: (llm.calls.append(messages[0].content), Reply("Is 5 lakh rupees covered?"))[1]
    translate.to_english("৫ লাখ টাকা কি কভার হয়?", "bn", llm)
    assert "write rupees, never taka" in llm.calls[0]


def test_rupees_and_document_are_plain_words_of_the_glossary():
    prompt = translate._prompt("bn")
    head, plain = prompt.split("Always write these words too, with no English in brackets: ")
    assert "rupees = টাকা; document = নথি; covered = কভার" in plain and "rupees" not in head and "clause = ক্লজ" in head


class HalfBold(FakeLLM):
    """Keeps one of the two "**" of a bold phrase."""

    def invoke(self, messages):
        reply = super().invoke(messages)
        items = json.loads(reply.content.strip("`json\n"))["items"]
        out = [dict(i, text=i["text"].replace("** ", " ", 1) if "**" in i["text"] else i["text"]) for i in items]
        return Reply(json.dumps({"items": out}, ensure_ascii=False))


def test_bold_and_dashes_inside_a_sentence_are_kept():
    # "**36 মাস** শেষ" lost the "* " of its closing "**" and showed as "*36 মাসশেষ" (2026-11-30, Bengali)
    answer = "The waiting period is **36 months** of cover [D1-p7-1]. It is Rs. 5,000 - 10,000 a day [D1-p7-2]."
    t = translate.from_english(answer, "hi", FakeLLM())
    assert t.text == "शब्द शब्द शब्द शब्द **36 शब्द** शब्द शब्द [D1-p7-1]। शब्द शब्द शब्द. 5,000 - 10,000 शब्द शब्द [D1-p7-2]।"


def test_bold_that_a_translation_does_not_keep_whole_is_dropped():
    answer = "The waiting period is **3 years** [D1-p7-1]. Cataract is **covered** after it [D1-p7-2]."
    t = translate.from_english(answer, "hi", HalfBold())
    assert "*" not in t.text and t.text.count("शब्द") == 10 and "3" in t.text and t.left_in_english == 0


def test_translations_can_put_another_model_first(monkeypatch):
    # TRANSLATE_HF_MODEL: for translations only (2026-11-30: DeepSeek took up to 67 s a call); unset, the chain
    # is the answering one
    import llm
    seen = {}
    monkeypatch.setattr(llm, "text_llm", lambda max_tokens=None, timeout=None, hf_models=None, deadline=None:
                        seen.update(m=hf_models))
    monkeypatch.delenv("TRANSLATE_HF_MODEL", raising=False)
    translate.translator()
    assert seen["m"] is None
    monkeypatch.setenv("TRANSLATE_HF_MODEL", "openai/gpt-oss-120b:deepinfra")
    translate.translator()
    assert seen["m"] == ("openai/gpt-oss-120b:deepinfra", llm.DEFAULT_HF_MODEL)


def test_the_hugging_face_models_can_be_given(monkeypatch):
    import llm
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("USE_HF", "1")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    names = [n for n, _ in llm.build_providers(None, hf_models=("openai/gpt-oss-120b:deepinfra", llm.DEFAULT_HF_MODEL))]
    assert names[:2] == ["HF gpt-oss-120b:deepinfra", "HF backup DeepSeek-V4-Flash-0731:deepinfra"], names


class FullStop(FakeLLM):
    """Ends each sentence with "." instead of "।", as gpt-oss-120b did in Bengali (2026-11-30)."""

    def invoke(self, messages):
        reply = super().invoke(messages)
        items = json.loads(reply.content.strip("`json\n"))["items"]
        bengali = '"bn"' in str(messages[0].content) or "Bengali" in str(messages[0].content)
        return Reply(json.dumps({"items": [dict(i, text=(i["text"].replace("शब्द", "শব্দ") if bengali else i["text"])
                                                .replace("।", ".")) for i in items]}, ensure_ascii=False))


def test_a_bengali_or_hindi_sentence_ends_with_a_danda():
    answer = "It covers 60 days before admission [D1-p8-2]. It pays 2.5% of the bill [D1-p8-3]."
    for lang in ("bn", "hi"):
        t = translate.from_english(answer, lang, FullStop())
        assert t.text.endswith("[D1-p8-3]।") and "[D1-p8-2]। " in t.text and "2.5%" in t.text, t.text
    t = translate.from_english(answer, "mr", FullStop())                   # Marathi keeps its full stop
    assert t.text.endswith("[D1-p8-3].")


def test_discharged_and_contestable_have_their_words():
    g = translate.glossary("bn")
    assert g["discharged"] == "হাসপাতাল থেকে ছুটি" and g["contestable"] == "প্রশ্ন তোলা"
    assert "discharged = হাসপাতাল থেকে ছুটি" in translate._prompt("bn")


def test_batches_at_a_time_can_be_set(monkeypatch):
    monkeypatch.delenv("TRANSLATE_WORKERS", raising=False)
    assert translate.workers() == translate.WORKERS == 8
    monkeypatch.setenv("TRANSLATE_WORKERS", "3")
    assert translate.workers() == 3
    monkeypatch.setenv("TRANSLATE_WORKERS", "many")
    assert translate.workers() == 8


def test_the_long_samples_make_more_than_three_batches():
    # translation_samples_long.json is for measuring TRANSLATE_WORKERS: each answer must make more batches than
    # the default works on at once, or more workers could not be quicker
    import os
    samples = json.load(open(os.path.join(os.path.dirname(__file__), "..", "translation_samples_long.json"),
                             encoding="utf-8"))["answers"]
    assert len(samples) == 6
    for s in samples:
        quotes, items = [], {}
        spans = checks.sentence_spans(s["answer"])
        for i, (a, b) in enumerate(spans, 1):
            m = translate._LIST_MARK.match(s["answer"], a, b)
            text = s["answer"][a + (len(m.group(0)) if m else 0):b]
            if translate._fixed_translation(text, "bn") is None:
                items[i] = translate._protect(text, quotes)
        items.update({len(spans) + j: q for j, q in enumerate(quotes, 1)})
        assert len(translate._batches(items)) == s["batches_bn"] > 3, s["id"]      # 3: the default when picked
        assert translate.citations(s["answer"]), s["id"]
