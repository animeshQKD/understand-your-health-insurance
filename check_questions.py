"""
check_questions.py - checks the right answers of a question file against the wordings themselves, before
any model is asked (needs the PDFs in documents/: fetch_documents.py).

    python check_questions.py                              # test_questions.json
    python check_questions.py --questions answer_questions.json
    python check_questions.py --sheet results/review_sheet.md   # also a sheet for checking by a person

The sheet quotes the insurers' wordings, so it goes in results/, which is never committed.

For each question:
  basis   every sentence it rests on is in the document (whitespace and case ignored), and in which clause
          (passage) the reader put it; a cited clause should be among them;
  work    the working of an amount is recomputed by the calculator, of a date by the date tool, and must
          give the value in the line;
  cite    each clause it cites exists in the document as the reader reads it.

The review sheet lists, for each question, the question, what a right answer must and must not say, and
the full text of each basis sentence's clause; review.txt next to it has one line per question for the
person's verdict (OK, WRONG: ..., UNFAIR: ...). An existing review.txt is never overwritten.
"""
import argparse
import json
import os
import re
import sys


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def find(doc, sentence: str) -> list:
    """The passages (ids and refs) whose text contains the sentence; across two passages if it is split."""
    want = _flat(sentence)
    hits = [p for p in doc.passages if want in _flat(p.text)]
    if hits:
        return hits
    whole = " ".join(_flat(p.text) for p in doc.passages)
    return ["(across passages)"] if want in whole else []


def check_work(work: str, today=None) -> str:
    """'' if the working gives its value, else what is wrong."""
    import calculator
    import dates
    m = re.match(r"\s*waiting_period_end\s+(\S+)\s+(months|years|days)=(\d+)\s*->\s*(.+)$", work)
    if m:
        r = dates.waiting_period_end(m.group(1), **{m.group(2): int(m.group(3))}, today=today)
        return "" if r.get("ends_on") == m.group(4).strip() else f"the date tool gives {r.get('ends_on') or r}"
    expr, _, value = work.rpartition("=")
    r = calculator.calculate(expr.strip())
    if "error" in r:
        return f"the calculator refuses it: {r['error']}"
    got, want = float(r["value"]), float(value.replace(",", ""))
    return "" if abs(got - want) < 0.005 else f"the calculator gives {r['value']}"


def check(questions: list, docs: dict) -> list:
    """[(question id, problem)]."""
    import eval_answers
    problems = []
    for q in questions:
        doc = docs[q["doc"]]
        for c in q.get("cite", []):           # by the rule eval_answers.py scores with, so the two agree
            if not any(eval_answers.matches(p, c) for p in doc.passages):
                problems.append((q["id"], f"no table headed {c[6:]!r}" if c.startswith("table:")
                                 else f"no clause {c} in the document"))
        for s in q.get("basis", []):
            if not find(doc, s):
                problems.append((q["id"], f"basis not found: {s[:70]!r}"))
        if q.get("work"):
            why = check_work(q["work"])
            if why:
                problems.append((q["id"], f"work {q['work']!r}: {why}"))
    return problems


def sheet(questions: list, docs: dict) -> str:
    import agent
    out = ["# Review sheet: the answer key of the held-out questions\n",
           "**The app has not answered these questions yet.** Below each question is its *answer key*: the "
           "facts that the app's answer, a full reply in sentences written later, will be checked for "
           "(eval_answers.py). These lines are not a reply to a customer; they are what any correct reply must "
           "contain, and must not contain. Your check makes sure the key itself is right before the app is "
           "measured against it.\n",
           "For each question below: read the question, then the answer key, then the clause it comes from. "
           "Then write your verdict for it in **review.txt** (one line per question, already listed there):\n",
           "- `x01 = OK` if the answer key is what the clause says;",
           "- `x01 = WRONG: ...` with what is wrong, if it is not (for example `WRONG: the clause says 15 days`);",
           "- `x01 = UNFAIR: ...` if the question cannot be answered from the clause.\n",
           "You do not need to know insurance: only whether the lines under *Answer key* match the clause "
           "text under them. The questions marked *by Claude* were written by the app's author, so they need "
           "this check most.\n"]
    for q in questions:
        doc = docs[q["doc"]]
        out.append(f"## {q['id']} · {q['doc']} · by {q.get('by', 'Claude')}"
                   f"{' · ' + q['group'] if q.get('group') else ''} · {q.get('kind', '')}\n\n"
                   f"**Question:** {q['q']}" + (f" *(covered since {q['since']})*" if q.get("since") else "") + "\n")
        out.append("**Answer key** (what the app's reply will be checked for):\n")
        if q.get("not_in_document"):
            out.append("- says that the document does not answer this")
        if q.get("cite"):
            out.append(f"- cites {' or '.join(_where(c) for c in q['cite'][:6])}"
                       f"{' (or another clause of that part)' if len(q['cite']) > 6 else ''}")
        if q.get("limits"):
            out.append(f"- cites the condition in {' or '.join(_where(c) for c in q['limits'])}")
        for group in q.get("must", []):
            out.append(f"- says {' or '.join(repr(x) for x in group[:6])}{' (or another of these)' if len(group) > 6 else ''}")
        for x in q.get("must_not", []):
            out.append(f"- does not say {x!r}")
        if q.get("work"):
            out.append(f"- works it out as `{q['work']}`")
        out.append("")
        seen = set()
        for s in q.get("basis", []):
            for p in find(doc, s):
                if isinstance(p, str) or p.id in seen:
                    continue
                seen.add(p.id)
                where = f"Clause {p.ref}" if p.ref else f"A {p.kind} with no clause number"   # not "**clause**"
                out.append(f"**{where}**, p. {p.page} ({p.path[-1][:60] if p.path else ''}):\n\n"
                           f"{agent.passage_markdown(p)}\n")
            out.append(f"*The sentence it rests on:* \"{s}\"\n")
        if not q.get("basis"):
            out.append("*No clause: the document has no clause on this (Claude searched it for the question's "
                       "terms). If you know one, write WRONG and its number.*\n")
    return "\n".join(out)


def _where(cite: str) -> str:
    return f"the table '{cite[6:]}'" if cite.startswith("table:") else f"clause {cite}"


def review_template(questions: list) -> str:
    return ("# One line per question: OK, WRONG: what is wrong, or UNFAIR: why. See review_sheet.md.\n"
            "# These are verdicts on the answer key (what the app's reply will be checked for), not on a reply.\n"
            + "".join(f"{q['id']} = \n" for q in questions))


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Check the right answers of a question file against the wordings.")
    ap.add_argument("--questions", default="test_questions.json")
    ap.add_argument("--sheet", help="also write a review sheet (Markdown) to this file")
    a = ap.parse_args(argv)
    import reader
    with open(a.questions, encoding="utf-8") as f:
        questions = json.load(f)["questions"]
    names = sorted({q["doc"] for q in questions})
    missing = [n for n in names if not os.path.exists(os.path.join("documents", n + ".pdf"))]
    if missing:
        print(f"Missing in documents/: {', '.join(missing)}. Run  python fetch_documents.py  first.")
        return 1
    docs = {n: reader.read(os.path.join("documents", n + ".pdf"), doc_id="D1", name=n) for n in names}
    problems = check(questions, docs)
    for qid, why in problems:
        print(f"{qid}: {why}")
    n_basis = sum(len(q.get("basis", [])) for q in questions)
    n_work = sum(bool(q.get("work")) for q in questions)
    print(f"{len(questions)} questions, {n_basis} basis sentences, {n_work} workings: "
          f"{'all found and right' if not problems else str(len(problems)) + ' problems'}")
    if a.sheet:
        folder = os.path.dirname(a.sheet) or "."
        os.makedirs(folder, exist_ok=True)
        with open(a.sheet, "w", encoding="utf-8") as f:
            f.write(sheet(questions, docs))
        review = os.path.join(folder, "review.txt")
        if os.path.exists(review):
            with open(review, encoding="utf-8") as f:
                listed = set(re.findall(r"^(\S+) =", f.read(), re.M))
            missing = [q["id"] for q in questions if q["id"] not in listed]
            # 2026-12-01: a review.txt of another question file was kept, and the sheet said its questions
            # were "already listed there"
            print(f"Wrote {a.sheet} ({review} is kept as it is" + (
                f"; it does not list {len(missing)} of these questions: rename it and run again for a new one)"
                if missing else ")"))
        else:
            with open(review, "w", encoding="utf-8") as f:
                f.write(review_template(questions))
            print(f"Wrote {a.sheet} and {review}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
