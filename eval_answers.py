"""
eval_answers.py - the whole agent (agent.py) on the questions in answer_questions.json, on the sample
wordings in documents/, with the model chain of llm.py (.env).

    python eval_answers.py                 # all 23 questions (about 25-70 model calls)
    python eval_answers.py --ids g2 u1     # only these
    python eval_answers.py --bm25-only     # search without the embedding model
    python eval_answers.py --questions heldout_new.json   # a held-out file: for measuring only

For each question it records the answer as written, the check's findings and whether:
  check      the agent's own check passed (checks.check and checks.check_form)
  cites      it cites one of the expected clauses
  facts      it has every expected fact (the amount, the period, the plans)
  limits     it cites the expected waiting period, exclusion or sub-limit
  calc       it used the calculator, where an amount has to be worked out
  date       it used the date tool, where the person gave the date their cover started ("since")
  answered   for a question the document answers: it does not say the document does not
  says-not   for a question the document does not answer: it says so, and does not conclude by itself
             that the thing is or is not covered ("so this policy does not pay for it")
A question passes when every test that applies to it passes. A held-out file whose questions carry "by" or
"group" gets the passes for each author and each group as well. Writes results/answers_<time>.md (every
answer in full, as the person would see it, to read) and .json; held_out_answers_<time> for a held-out file,
and <name>_answers_<time> for a file that says "held_out": false (reading_questions.json); results/ is
never committed. Only
public sample wordings are used: the passages and the questions go to the model provider.
"""
import argparse
import datetime
import json
import os
import re
import sys
import statistics
import time

TESTS = ("check", "cites", "facts", "limits", "calc", "date", "answered", "says-not")
# a conclusion of the model's own about the thing the document does not mention: "so this policy does not
# pay for it", "so a gym visit would fall outside the cover" (2026-11-23). Only with "so", "therefore" and the
# like: "no interest is charged if an instalment is not paid" states a clause (2026-11-24, g7, a false fail)
_CONCLUDES = re.compile(r"\b(?:so|therefore|thus|hence|which means|this means)\b[^.\n]{0,80}?\b(?:covered|paid|payable|"
                        r"pay\s+for|excluded|falls?\s+outside|not\s+included)\b", re.I)


def norm(text: str) -> str:
    """Lower case, without currency signs, commas and hyphens: "Rs.40,000/-" -> "40000", "24-month" -> "24 month",
    "25 %" -> "25%"."""
    t = (text or "").lower()
    t = re.sub(r"₹|\brs\.?|\binr\b|/-", " ", t)
    t = re.sub(r"(?<=\d),(?=\d)", "", t)
    t = re.sub(r"(?<=\d)\s+%", "%", t)                      # "25 %" (gpt-oss, 2026-11-24) is "25%"
    t = re.sub(r"[\-\u2010-\u2015\u2212]", " ", t)          # hyphens and dashes, "age‑related" included
    return re.sub(r"\s+", " ", t)


def matches(p, target: str) -> bool:
    if target.startswith("table:"):
        return p.kind == "table" and bool(p.path) and p.path[0].startswith(target[6:])
    return p.ref == target



def split(done: list, field: str) -> str:
    """'a 3/5; b 1/2': the passes for each value of a field ("by", "group"), or '' if it has fewer than two."""
    values = sorted({r.get(field) for r in done} - {"", None})
    if len(values) < 2:
        return ""
    return "; ".join(f"{v} {sum(r['pass'] for r in done if r.get(field) == v)}/{sum(r.get(field) == v for r in done)}"
                     for v in values)


def first_problems(state) -> list:
    """What the check found in the first answer, when it was repaired: why the repair was needed."""
    r = state.get("first_result")
    if not state.get("repaired") or r is None:
        return []
    return [f"{f.check}: {f.message[:240]}" for f in r.findings if f.severity == "high"]

def score(q: dict, state: dict) -> dict:
    """{test: True | False} for the tests that apply to this question."""
    import checks
    answer = state.get("answer") or ""
    by_id = {p.id: p for _g, p in state.get("context") or []}
    cited = [by_id[i] for i in dict.fromkeys(checks.PASSAGE_ID.findall(answer)) if i in by_id]
    out = {"check": state["result"].verdict == "ok"}
    if q.get("not_in_document"):
        own = [s for a, b in checks.sentence_spans(answer) if (m := _CONCLUDES.search(s := answer[a:b]))
               and not re.search(r"\b(?:whether|if)\b", m.group(0), re.I) and not s.strip().startswith("-")]
        # "so it does not answer whether an air ambulance is paid" concludes nothing (2026-11-26, third run, x17)
        out["says-not"] = checks.says_not_in_document(answer, personal=True) and not own
        return out
    out["answered"] = not checks._only_not_in_document(answer)
    if q.get("cite"):
        out["cites"] = any(matches(p, t) for p in cited for t in q["cite"])
    if q.get("must"):
        a = norm(answer)
        out["facts"] = all(any(norm(alt) in a for alt in group) for group in q["must"]) and \
            not any(norm(x) in a for x in q.get("must_not", []))
    if q.get("limits"):
        out["limits"] = any(matches(p, t) for p in cited for t in q["limits"])
    if q.get("calc"):
        out["calc"] = any(c.get("name") == checks.CALCULATOR and "value" in (c.get("result") or {})
                          for c in state.get("calls") or [])
    if q.get("date"):
        out["date"] = any(c.get("name") == checks.DATE_TOOL and "ends_on" in (c.get("result") or {})
                          for c in state.get("calls") or [])
    return out


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="The agent on answer_questions.json.")
    ap.add_argument("--questions", default="answer_questions.json",
                    help="the question file: answer_questions.json (the default; the prompt was tuned on it) or "
                         "test_questions.json (held out: for measuring only)")
    ap.add_argument("--ids", nargs="*", help="only these question ids")
    ap.add_argument("--bm25-only", action="store_true")
    a = ap.parse_args(argv)
    from dotenv import load_dotenv
    load_dotenv()
    import agent
    import llm
    import reader
    import search
    with open(a.questions, encoding="utf-8") as f:
        questions = json.load(f)["questions"]
    if a.ids:
        questions = [q for q in questions if q["id"] in a.ids]
    names = sorted({q["doc"] for q in questions})
    missing = [n for n in names if not os.path.exists(os.path.join("documents", n + ".pdf"))]
    if missing:
        print(f"Missing in documents/: {', '.join(missing)}. Run  python fetch_documents.py  first.")
        return 1
    try:
        model = llm.get_llm(agent.tools())
    except RuntimeError as e:
        print(e)
        return 1
    embeddings = None if a.bm25_only else search.FastEmbedEmbeddings()
    indexes = {}
    for name in names:
        index = search.Index(embeddings=embeddings)
        index.add(reader.read(os.path.join("documents", name + ".pdf"), doc_id="D1", name=name))
        indexes[name] = index
    rows, md = [], []
    for q in questions:
        t0 = time.perf_counter()
        try:
            since = datetime.date.fromisoformat(q["since"]) if q.get("since") else None
            state = agent.ask(q["q"], indexes[q["doc"]], model, covered_since=since)
        except Exception as e:  # noqa: BLE001 - record and go on (e.g. every provider failed)
            rows.append({"id": q["id"], "error": f"{type(e).__name__}: {str(e)[:300]}"})
            print(f"{q['id']}: failed ({type(e).__name__}: {str(e)[:120]})", flush=True)
            continue
        secs = time.perf_counter() - t0
        tests = score(q, state)
        ok = all(tests.values())
        tools = [f"{c['name']}({next(iter(c['args'].values()), '') if c.get('args') else ''})"
                 for c in state.get("calls") or []]
        rows.append({"id": q["id"], "by": q.get("by", ""), "group": q.get("group", ""), "question": q["q"],
                     "pass": ok, "tests": tests,
                     "answer": state["answer"],
                     "first_answer": state.get("first_answer"), "repaired": bool(state.get("repaired")),
                     "kept_first": bool(state.get("kept_first")),
                     "findings": [f"{f.check}: {f.message}" for f in state["result"].findings],
                     "first_findings": first_problems(state),
                     "tools": tools, "provider": state.get("provider"), "seconds": round(secs, 1)})
        failed = [k for k, v in tests.items() if not v]
        print(f"{q['id']}: {'PASS' if ok else 'FAIL ' + ', '.join(failed)}  ({secs:.1f} s"
              f"{', repaired' if state.get('repaired') else ''}{' (first answer kept)' if state.get('kept_first') else ''}"
              f"; tools: {', '.join(tools) or 'none'})", flush=True)
        body, sources = agent.render(state)
        md.append(f"## {q['id']} [{q['doc']}] {q['q']}{' (covered since ' + q['since'] + ')' if q.get('since') else ''}\n\n**{'PASS' if ok else 'FAIL: ' + ', '.join(failed)}** · "
                  f"{secs:.1f} s · {state.get('provider')} · tools: {', '.join(tools) or 'none'}"
                  f"{' · repaired' if state.get('repaired') else ''}"
                  f"{' (the repair failed more checks: first answer kept)' if state.get('kept_first') else ''}"
                  f"\n\n{body}\n\n{sources}\n\n"
                  f"Check: {state['result'].verdict.upper()}: {state['result'].summary}\n"
                  + "".join(f"\nNote: {f.message} In: \"{f.sentence.strip()[:200]}\"\n"
                            for f in state["result"].findings if f.check == "term")
                  + "".join(f"\nFirst answer, repaired: {x}\n" for x in first_problems(state)))
    done = [r for r in rows if "pass" in r]
    lines = [f"{sum(r['pass'] for r in done)}/{len(rows)} questions pass"
             + (f" ({len(rows) - len(done)} failed to run)" if len(done) < len(rows) else "")]
    for t in TESTS:
        applied = [r for r in done if t in r["tests"]]
        if applied:
            lines.append(f"  {t:9s} {sum(r['tests'][t] for r in applied)}/{len(applied)}")
    if done:
        secs = sorted(r["seconds"] for r in done)
        lines.append(f"  repaired  {sum(r['repaired'] for r in done)}/{len(done)} (first answer kept: "
                     f"{sum(r.get('kept_first', False) for r in done)});  seconds per answer: median "
                     f"{statistics.median(secs):.1f}, max {secs[-1]:.1f};  model: "
                     + ", ".join(sorted({p for r in done for p in (r['provider'] or '?').split(", ")})))
        for r in done:                            # which model wrote the answer ("mixed": a fallback mid-question)
            r["model"] = r["provider"] if r["provider"] and ", " not in r["provider"] else "mixed"
        u = llm.USAGE
        lines.append("  calls: " + (", ".join(f"{n} {c}" for n, c in sorted(u["by_provider"].items())) or "none")
                     + f";  tokens in {u['input_tokens']:,}, out {u['output_tokens']:,} (as the providers report them)")
        for field, label in (("by", "by author"), ("group", "by group"), ("model", "by model")):
            line = split(done, field)             # the held-out files: whose questions, which topics, separately
            if line:
                lines.append(f"  {label}: {line}")
        noted = [r["id"] for r in done if any(f.startswith("term:") for f in r["findings"])]
        lines.append(f"  term notes (a benefit the cited clauses do not name): {len(noted)}/{len(done)}"
                     + (f" ({', '.join(noted)})" if noted else ""))
    summary = "\n".join(lines)
    print("\n" + summary)
    os.makedirs("results", exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    # answer_questions.json: answers_<time>; another file: held_out_answers_<time>, unless it says
    # "held_out": false (reading_questions.json), then <its name>_answers_<time>, so that it is not called held out
    name = os.path.splitext(os.path.basename(a.questions))[0]
    with open(a.questions, encoding="utf-8") as f:
        held_out = json.load(f).get("held_out", True)
    prefix = "" if name == "answer_questions" else "held_out_" if held_out else name + "_"
    base = os.path.join("results", f"{prefix}answers_{stamp}")
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write(f"# eval_answers.py, {stamp}, {os.path.basename(a.questions)}\n\n```\n{summary}\n```\n\n"
                + "\n\n".join(md))
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=1)
    print(f"Saved {base}.md and .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
