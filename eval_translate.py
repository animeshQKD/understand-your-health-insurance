"""
eval_translate.py - translate checked English answers into Hindi, Bengali, Marathi and Telugu with the
model chain of llm.py (.env), check every translation (translate.check), and write a sheet for a person who
reads the language to judge them.

    python eval_translate.py                         # the 12 answers of translation_samples.json, 4 languages
    python eval_translate.py --languages hi bn       # only these languages
    python eval_translate.py --ids n18t n06t         # only these answers
    python eval_translate.py --languages bn --samples translation_samples_long.json --workers 8
                                                     # 6 long answers, 8 batches at a time
    python eval_translate.py --hf-model openai/gpt-oss-120b:deepinfra   # another model first

For each language it reports: how many sentences and quotations passed the check, how many sentences were
left in English and why, the time, and the calls and tokens of each provider. The check catches a changed
or lost number, citation, clause number or quotation, a sentence not translated or in another script; it
cannot catch a word translated wrongly ("covered" for "not covered"): that is what the sheet is for.

Writes results/translations_<time>.md (each answer in English, then in each language, sentence by sentence,
to read and mark) and .json; results/ is never committed. The answers are about public sample wordings; they
go to the model provider.
"""
import argparse
import datetime
import json
import os
import re
import sys
import time

SAMPLES = "translation_samples.json"
TO_MARK = 20           # sentences a language, to mark first: those whose meaning hangs on one word
_RISKY = re.compile(r"\b(?:not|no|only|except|exclud\w*|unless|without|limit\w*|up to|maximum|minimum|"
                    r"waiting|before|after|within)\b", re.I)
REVIEW = """How to read this sheet: in the part "To mark", compare each translation with the English above it and mark
  OK     the same meaning, in words an ordinary reader understands
  WRONG  the meaning changed: a "not", "only", "except", a limit, a period or an amount is lost, added or
         turned round; or the sentence says something the English does not  (write what)
  ODD    the meaning is the same, but a word is wrong, too technical or unnatural  (write which word)
A sentence marked [left in English] failed the automatic check twice and would be shown in English."""


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Translate checked answers and check the translations.")
    ap.add_argument("--languages", nargs="*", default=["hi", "bn", "mr", "te"], choices=["hi", "bn", "mr", "te"])
    ap.add_argument("--ids", nargs="*", help="only these answers of translation_samples.json")
    ap.add_argument("--hf-model", help="the Hugging Face model to translate with first (TRANSLATE_HF_MODEL), "
                                       "e.g. openai/gpt-oss-120b:deepinfra; the answering model is its backup")
    ap.add_argument("--samples", default=SAMPLES, help="the answers to translate (default: %(default)s; "
                                                       "translation_samples_long.json has 6 long ones)")
    ap.add_argument("--workers", type=int, help="batches translated at a time (TRANSLATE_WORKERS; default 8)")
    a = ap.parse_args(argv)
    from dotenv import load_dotenv
    load_dotenv()
    if a.hf_model:
        os.environ["TRANSLATE_HF_MODEL"] = a.hf_model
    if a.workers:
        os.environ["TRANSLATE_WORKERS"] = str(a.workers)
    import llm
    import translate
    samples = json.load(open(a.samples, encoding="utf-8"))["answers"]
    if a.ids:
        samples = [s for s in samples if s["id"] in a.ids]
    model = translate.translator()
    print(f"{len(samples)} answers, languages {', '.join(a.languages)}; models: {llm.USAGE.get('order')}; {translate.workers()} batches at a time")
    results, lines = {s["id"]: {"sample": s, "by_language": {}} for s in samples}, []
    for lang in a.languages:
        name = translate.LANGUAGES[lang][0]
        before = {k: v for k, v in llm.USAGE["by_provider"].items()}
        tin, tout = llm.USAGE.get("input_tokens", 0), llm.USAGE.get("output_tokens", 0)
        t0 = time.perf_counter()
        total = kept = quotes = listed = used = 0
        why = {}
        for s in samples:
            t1 = time.perf_counter()
            try:
                t = translate.from_english(s["answer"], lang, model)
            except Exception as e:  # noqa: BLE001 - every provider failed: record it, go on
                print(f"  {s['id']} {name}: failed ({type(e).__name__}: {str(e)[:120]})")
                results[s["id"]]["by_language"][lang] = {"error": f"{type(e).__name__}: {e}"}
                continue
            total += len(t.sentences)
            kept += t.left_in_english
            quotes += t.text.count(f"({translate.ORIGINAL_WORD[lang]}:")
            for e, tr, problems in t.sentences:
                if tr is not None:
                    f, u = translate.terms_used(e, tr, lang)
                    listed, used = listed + f, used + u
                if tr is None:
                    for p in problems:
                        key = p.split(":")[0].split(" [")[0]
                        why[key] = why.get(key, 0) + 1
            results[s["id"]]["by_language"][lang] = {
                "text": t.text, "seconds": round(time.perf_counter() - t1, 1),
                "sentences": [{"english": e, "translated": tr, "problems": p, "rejected": t.rejected.get(i)}
                              for i, (e, tr, p) in enumerate(t.sentences)]}
        secs = time.perf_counter() - t0
        calls = {k: v - before.get(k, 0) for k, v in llm.USAGE["by_provider"].items() if v - before.get(k, 0)}
        line = (f"{name}: {total - kept} of {total} sentences translated and passed the check, {kept} left in "
                f"English{(' (' + ', '.join(f'{v} × {k}' for k, v in sorted(why.items())) + ')') if why else ''}; "
                f"{quotes} quotations translated; the listed word, letter for letter, for {used} of {listed} "
                f"insurance terms (glossary.json; a form changed by grammar is not counted); {secs:.0f} s ({secs / max(len(samples), 1):.0f} s an answer); "
                f"calls: {', '.join(f'{n} {c}' for n, c in sorted(calls.items())) or 'none'}; tokens in "
                f"{llm.USAGE.get('input_tokens', 0) - tin:,}, out {llm.USAGE.get('output_tokens', 0) - tout:,}")
        print(line)
        lines.append(line)
    os.makedirs("results", exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    base = os.path.join("results", f"translations_{stamp}")
    json.dump({"summary": lines, "answers": results}, open(base + ".json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    md = [f"# Translations {stamp}", "", REVIEW, "", *[f"* {x}" for x in lines], "",
          f"## To mark: {TO_MARK} sentences in each language", "",
          "These are the first two sentences of each answer with a word the meaning hangs on (not, only, "
          "except, excluded, unless, without, limit, up to, waiting, within ...).", ""]
    for lang in a.languages:
        md += [f"### {translate.LANGUAGES[lang][0]}", ""]
        n = 0
        for r in results.values():
            t = r["by_language"].get(lang) or {}
            per = 0
            for x in t.get("sentences", []):
                if n < TO_MARK and per < 2 and _RISKY.search(x["english"]) and x["translated"] is not None:
                    n, per = n + 1, per + 1
                    md += [f"{n}. ({r['sample']['id']}) EN: {x['english']}", f"   {lang.upper()}: {x['translated']}",
                           "   Mark: ", ""]
    md += ["## All translations (to read if you wish)", ""]
    for r in results.values():
        s = r["sample"]
        md += [f"### {s['id']} · {s['doc']}", "", f"**Question:** {s['question']}", ""]
        for lang, t in r["by_language"].items():
            md += [f"#### {translate.LANGUAGES[lang][0]}", ""]
            if "error" in t:
                md += [f"*Failed: {t['error']}*", ""]
                continue
            for n, x in enumerate(t["sentences"], 1):
                md += [f"{n}. EN: {x['english']}",
                       f"   {lang.upper()}: " + (x["translated"] if x["translated"] is not None else
                                                 "[left in English: " + "; ".join(x["problems"]) + "]"),
                       *([f"   (turned down: {x['rejected']})"] if x.get("rejected") else []),
                       ""]
    open(base + ".md", "w", encoding="utf-8").write("\n".join(md))
    print(f"Wrote {base}.md (to read and mark) and {base}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
