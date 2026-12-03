"""
eval_search.py - how often the search finds the passage that answers (search_questions.json), on the
sample wordings in documents/ (python fetch_documents.py).

    python eval_search.py                 # BM25, and hybrid and dense if fastembed can load its model
    python eval_search.py --bm25-only     # no model download

For each question: hit@1, hit@3, hit@6 of search() (6 = the passages the agent will read), and for the
questions with "limits", whether limits(k=4) shows the exclusion, waiting period or sub-limit. The misses
are listed, so that a change to the search can be judged question by question. Nothing is sent anywhere:
the embedding model runs on this computer.
"""
import argparse
import json
import os
import sys
import time

import reader
import search

K = 6


def matches(p, target: str) -> bool:
    if target.startswith("table:"):
        return p.kind == "table" and bool(p.path) and p.path[0].startswith(target[6:])
    return p.ref == target


def first_rank(hits, targets) -> int:
    """1-based rank of the first hit that is one of the targets; 0 when none is."""
    for r, h in enumerate(hits, 1):
        if any(matches(h.passage, t) for t in targets):
            return r
    return 0


def run(index, questions, docs_by_name, mode):
    rows = []
    for q in questions:
        doc = docs_by_name[q["doc"]]
        hits = index.search(q["q"], k=K, docs=[doc.doc_id], mode=mode)
        rank = first_rank(hits, q["expect"])
        lim = None
        if q.get("limits"):
            lhits = index.limits(q["q"], k=4, docs=[doc.doc_id], mode=mode)
            lim = first_rank(lhits, q["limits"]) > 0
        rows.append((q, rank, lim, hits))
    return rows


def summary(rows, mode) -> list:
    n = len(rows)
    at = lambda k: sum(1 for _q, r, _l, _h in rows if 0 < r <= k)
    lim = [x for _q, _r, x, _h in rows if x is not None]
    out = [f"{mode:7s} hit@1 {at(1)}/{n}  hit@3 {at(3)}/{n}  hit@{K} {at(K)}/{n}   "
           f"limits shown {sum(lim)}/{len(lim)}"]
    for q, r, lm, hits in rows:
        if r == 0 or lm is False:
            got = ", ".join((h.passage.ref or ("table " + (h.passage.path[0][:20] if h.passage.path else "")))
                            for h in hits[:K])
            what = [] if r else [f"answer not in top {K}"]
            what += ["limit not shown"] if lm is False else []
            out.append(f"   miss ({'; '.join(what)}): [{q['doc'][:5]}] {q['q']}  expected {q['expect']}"
                       + (f" / limits {q['limits']}" if lm is False else "") + f"  got: {got}")
    return out


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--bm25-only", action="store_true", help="do not load an embedding model")
    ap.add_argument("--model", default=search.DEFAULT_MODEL)
    a = ap.parse_args(argv)
    with open("search_questions.json", encoding="utf-8") as f:
        questions = json.load(f)["questions"]
    names = sorted({q["doc"] for q in questions})
    missing = [n for n in names if not os.path.exists(os.path.join("documents", n + ".pdf"))]
    if missing:
        print(f"Missing in documents/: {', '.join(missing)}. Run  python fetch_documents.py  first.")
        return 1
    embeddings = None
    if not a.bm25_only:
        try:
            embeddings = search.FastEmbedEmbeddings(a.model)
            embeddings.embed_query("test")
        except Exception as e:  # noqa: BLE001 - report and go on with BM25
            print(f"Embedding model {a.model} not available ({type(e).__name__}: {e}); BM25 only.")
            embeddings = None
    index = search.Index(embeddings=embeddings)
    docs_by_name = {}
    t0 = time.perf_counter()
    for i, name in enumerate(names, 1):
        doc = reader.read(os.path.join("documents", name + ".pdf"), doc_id=f"D{i}", name=name)
        docs_by_name[name] = doc
        index.add(doc)
    built = time.perf_counter() - t0
    lines = [f"{len(questions)} questions on {len(names)} documents; {len(index.passages)} passages; "
             f"read and indexed in {built:.1f} s" + (f" (embeddings: {a.model})" if embeddings else " (no embeddings)")]
    for mode in (("bm25", "dense", "hybrid") if embeddings else ("bm25",)):
        t0 = time.perf_counter()
        rows = run(index, questions, docs_by_name, mode)
        lines += summary(rows, mode)
        lines.append(f"   ({time.perf_counter() - t0:.1f} s for the questions)")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join("documents", "search_eval.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\nSaved documents/search_eval.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
