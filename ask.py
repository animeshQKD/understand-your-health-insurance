"""
ask.py - ask one question about a policy PDF from the terminal: the whole agent, with the model chain of
llm.py (.env), before there is an app.

    python ask.py documents\\icici-arogya-sanjeevani.pdf "Is cataract surgery covered?"
    python ask.py documents\\uiic-individual-health.pdf "How much room rent is paid?" --out answers.txt

--out appends the output to a UTF-8 file (PowerShell's "| Out-File" garbles ₹, · and ⚠️: it reads the
program's output in the console's code page).

Use it on the public sample wordings only (documents/), never on a personal policy while developing:
the passages and the question go to the model provider (llm.py says which, and their data policies).
Nothing is written to disk but the file named with --out.
"""
import argparse
import os
import sys
import time


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Ask one question about a policy PDF.")
    ap.add_argument("pdf")
    ap.add_argument("question")
    ap.add_argument("--bm25-only", action="store_true", help="search without the embedding model")
    ap.add_argument("--show-context", action="store_true", help="also print the passages given to the model")
    ap.add_argument("--out", help="append the output to this file (UTF-8) instead of printing it")
    ap.add_argument("--since", help="the date the cover has been continuous since, e.g. 01/03/2025")
    a = ap.parse_args(argv)
    if not os.path.exists(a.pdf):
        print(f"No such file: {a.pdf}")
        return 1
    since = None
    if a.since:
        import dates
        since = dates.parse_date(a.since)
        if since is None:
            print(f"--since: {a.since!r} is not a date; write it like 01/03/2025 or 1 March 2025.")
            return 1
    from dotenv import load_dotenv
    load_dotenv()
    import agent
    import llm
    import reader
    import search

    t0 = time.perf_counter()
    doc = reader.read(a.pdf, doc_id="D1")
    index = search.Index(embeddings=None if a.bm25_only else search.FastEmbedEmbeddings())
    index.add(doc)
    t_index = time.perf_counter() - t0
    try:
        model = llm.get_llm(agent.tools())
    except RuntimeError as e:
        print(e)
        return 1
    t1 = time.perf_counter()
    state = agent.ask(a.question, index, model, covered_since=since)
    t_answer = time.perf_counter() - t1
    lines = [f"### {doc.name}: {a.question}"]
    say = lines.append            # everything below goes to the screen or to --out
    if a.show_context:
        say("=== passages given to the model")
        say(agent.context_text(state["context"], {}))
        say("")
    md, sources = agent.render(state)
    if state.get("repaired"):
        say("=== first answer (before the repair)")
        say(state["first_answer"])
        say(f"--- its check: {state['first_result'].summary}")
        for line in agent.findings_text(state["first_result"]).splitlines():
            say("    " + line)
        say("")
    say("=== answer")
    say(md)
    say("")
    say("=== sources")
    say(sources)
    say("")
    say(f"=== check: {state['result'].verdict.upper()}: {state['result'].summary}")
    for f in state["result"].findings:
        say(f"    [{f.severity}] {f.check}: {f.message}")
    say(f"=== {doc.name}: {len(doc.passages)} passages, read and indexed in {t_index:.1f} s; answered by "
          f"{state.get('provider') or 'no model'} in {t_answer:.1f} s"
          f"{' (with one repair)' if state.get('repaired') else ''}; tool calls: "
          + (", ".join(f"{c['name']}({next(iter(c['args'].values()), '') if c.get('args') else ''})"
                       for c in state.get("calls") or []) or "none"))
    text = "\n".join(lines) + "\n"
    if a.out:
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"Appended to {a.out}: {state['result'].verdict.upper()}, "
                       f"{'repaired, ' if state.get('repaired') else ''}{t_answer:.1f} s")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
