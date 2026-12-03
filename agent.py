"""
agent.py - a question about the user's document -> an answer in which every sentence cites the passage it
comes from, every amount is worked out by the calculator, and everything is checked by checks.py.

A LangGraph graph of four steps (project 2's agent, without its background papers and follow-ups):

    retrieve -> answer -> check --(a problem, first time)--> repair -> check -> END
                               \\--(no problem, or already repaired)-------------> END

retrieve  search.Index: the hybrid search (6 passages, a clause the question names first), the
          definitions of the words the question uses, and, every time, the exclusions, waiting periods,
          sub-limits and co-payments closest to the question (Index.limits), so that an answer that says
          "covered" sees what limits the cover. A clause split into several passages comes whole.
answer    the language model, with four tools and up to MAX_TOOL_ROUNDS rounds of tool calls:
            calculate        all arithmetic (calculator.py);
            waiting_period_end  the date a waiting period ends, from the date the person's cover has been
                             continuous since (dates.py): the model never works out a date;
            search_document  search the document again in other words ("outside India" for "abroad");
            read_clause      read a clause that a passage refers to ("as per Clause III.A.1.i").
          The passages the tools return are given passages from then on: they may be cited.
check     checks.check (traceground and this project's checks of numbers, amounts, durations, clause
          references and calculator inputs, against the passages given) and checks.check_form (every
          sentence cites a given passage, no advice, the part "Conditions and exclusions found:" in an
          answer about cover; before saying "the document does not say", a search_document or read_clause
          call).
repair    at most once: the model gets the findings and writes the answer again.

The final answer is never changed by code, but for its citation marks (tidy_citations: a citation written
after the full stop is moved before it, and an empty "[no id]" is removed): a sentence that still fails a
check is shown with its warning (render). Nothing is logged or stored: the question, the passages and the answer live in the returned
state only.
"""
from __future__ import annotations

import dataclasses
import json
import re
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

import calculator
import checks
import dates
import ui_text

K_HITS = 10                # search hits (a clause the question names comes first); MAX_CONTEXT_CHARS
                           # is the real limit (6 left III.A.1 out of "My sum insured is Rs. 5,00,000. How
                           # much room rent is paid per day?", with 3,724 characters given, 2026-11-23)
K_LIMITS = 4               # exclusions, waiting periods, sub-limits, co-payments
K_DEFINITIONS = 2
MAX_CONTEXT_CHARS = 14000  # passages beyond this are left out (the least relevant first)
MAX_TOOL_ROUNDS = 4
DISCLAIMER = "Explains what your document says. Not legal or financial advice."
DATE_NOTE = ("The dates count from the date you gave, as day 1, and assume your cover has been continuous since "
             "then. What your document says about a break in cover, porting or migrating from another policy, an "
             "increase in the sum insured and pre-existing diseases can change them, and the exact last day is "
             "for the insurer to confirm.")
NOTHING_FOUND = ("This document does not say: no passage of it matches the question. Try the words your "
                 "policy uses, or name the clause.")

SYSTEM = f"""You explain a person's insurance document to them, using ONLY the passages given to you.

Rules:
1. End every sentence with the id(s) of the passage(s) it comes from, in square brackets and before the
   full stop: "... per eye [D1-p6-7]." or "... [D1-p6-7, D1-p19-2]." Use no other kind of bracket.
2. Copy every number, amount, percentage and period exactly as the passage writes it. Never do arithmetic
   in your head: for any amount that has to be worked out (for example 1% of the person's sum insured, or
   what is left after a co-payment), call the tool `calculate` with numbers copied from the passages or the
   question, and give its result as it returns it, saying it was worked out ("1% of ₹5,00,000 is ₹5,000").
   When a table gives more than one limit for the case asked (a limit per person and a limit per policy
   period, for example), give every one, each with what its column says it limits.
3. If the passages given do not answer, look before you give up: call `search_document` with the words an
   insurance policy would use for what is asked, and call `read_clause` when a passage refers to another
   clause ("as per Clause III.A.1.i") that you need. Only if they still do not answer, say so in one
   sentence that starts "This document does not say", with no brackets at all. If the passages answer part
   of the question, answer that part first, then say what the document does not give.
4. A passage marked "applies to plans: ..." holds only for those plans: say so, naming them as the passage
   does. Read the headings a passage is under: they can limit it (a heading such as "Only Applicable for
   ... Plans"). Never apply one plan's limit to another plan, and never name a plan that no passage names.
5. If the question is about whether something is covered or paid, or how much, end with a part that starts
   with the line "{checks.CONDITIONS_HEAD}" and lists, one per line starting with "- ", every waiting period,
   exclusion, sub-limit, co-payment or condition in the passages that applies to what is asked, each with
   its id. The passages under CONDITIONS AND EXCLUSIONS are given for this; leave out the ones that do not
   apply. If none applies, write "- {checks.NONE_FOUND}" Give each condition whole, as the clause
   sets it: "declared at the time of application and accepted" is not "declared". A part of the same clause
   that shortens, lifts or ends its waiting period or limit is part of it, and is said too: a waiting
   period reduced by earlier cover moved under portability, an exclusion that stops after some months of
   continuous cover, a waiting period that does not apply to some illnesses, with what the clause says
   applies to them instead (their own waiting periods, in another clause it names).
6. Explain; do not advise. Never tell the person what they should do, whether a claim will be paid,
   whether to buy, sign or go to court. Say what the document says, and which clause says it.
7. Plain, short words for someone who is not an expert: two to five sentences before the conditions part.
   Explain a technical term in a few words when you use it. Speak of "the document" (never "the passages")
   and of "the insurer" (never "we" or "us", even where the document does). Inside quotation marks, copy
   the document's words exactly, "we" and "us" included. No headings other than the conditions line, no
   bold, no tables. Begin with the first fact, cited; not with a sentence that only announces what follows
   ("The document sets out several rules.").
8. You may name a clause as its label gives it ("clause C.I.3").
9. Say only what the passages state. Do not add your own conclusions, and do not join two items into a
   statement that no passage makes (that a cover also applies to day care, say, when no passage says so).
   Name a benefit, treatment or condition only if a passage you cite for that sentence names it. A clause
   applies to what it is about: the sentences of a clause on listed (specified) conditions apply only to
   the conditions in its list, never to pre-existing diseases or to a condition the list does not name.
   If the document does not mention the thing asked about, say so once ("This document does not mention
   gym membership."). Do not then list or sum up what the document does cover, do not conclude yourself
   that the thing is or is not covered, and do not stretch an exclusion to something it does not name.
10. The person's own sum insured, plan, premium and dates are in their policy schedule, not in this
   wording. If the answer needs one that the question does not give, do not say the document does not
   give it: give the rule, then end with one sentence that asks for it, without brackets ("If you tell me
   your sum insured, I can work out the amount.").
11. Never work out a date yourself. When the answer gives a waiting period and the person has given the
   date from which their cover has been continuous (the line "Covered continuously since", or a date in
   the question), call `{dates.NAME}` with that date and the period exactly as the passage gives it
   (months=24, years=3 or days=30), and give the date it returns, as depending on that date: "If your cover
   has been continuous since 1 March 2025, the 24-month waiting period for cataract ends on 28 February 2027
   [D1-p6-7]." You may say whether it has ended by today, as the tool returns it ("ended"). Say only when the
   waiting period ends: never that cover begins or that a claim will be paid then, because other conditions
   of the document can still apply. If the answer gives a waiting period that applies to the person and they
   have given no such date, give the period, and end with one sentence, without brackets: "If you give the
   date your cover started, I can work out when this waiting period ends." Never offer this when no waiting
   period applies.
12. When the question asks for a whole list (all the exclusions, all the waiting periods), read the clause
   that holds it with `read_clause` (the reference of the heading the list is under) and give every item it has. If you give
   only some, say that the document lists more; never call a part of a list the whole of it.
"""


class State(TypedDict, total=False):
    question: str
    covered_since: object      # datetime.date the person's cover has been continuous since, or None
    today: object              # datetime.date for the date tool (the tests fix it), or None for today
    docs: list | None          # restrict to these document ids, or None for all
    hits: list                 # search.Hit, in the order found
    context: list              # [(group, passage)] given to the model; group: "found" | "definition" | "limit"
    messages: list             # the conversation with the model (for the repair)
    calls: list                # tool calls: [{"name", "args", "result"}] (calculate, search_document, read_clause)
    answer: str
    result: object             # traceground Result with the findings of checks.check and checks.check_form
    repaired: bool
    first_answer: str
    first_result: object
    kept_first: bool           # the repaired answer failed more checks, so the first one was kept
    provider: str


GROUPS = (("found", "PASSAGES FOUND FOR THE QUESTION"), ("definition", "DEFINITIONS IN THE DOCUMENT"),
          ("limit", "CONDITIONS AND EXCLUSIONS (check these for every answer about cover)"))


def label(p, names: dict) -> str:
    """'Clause C.I.3 · Cataract Treatment · p. 6 · applies to plans: Gold, Senior Citizen' (+ the document's
    name when there are several)."""
    out = p.label
    if p.plans and p.plans != ["ALL"]:
        out += " · applies to plans: " + ", ".join(p.plans)
    if len(names) > 1 and names.get(p.doc):
        out += f" · {names[p.doc]}"
    return out


def model_label(p, names: dict) -> str:
    """label() and the headings the passage is under, for the model: a heading can limit a clause
    ("A. Waiting Periods (Only Applicable for Gold & Senior Citizen Plans)")."""
    above = [h for h in p.path[:-1] if h]
    return label(p, names) + (f" · under: {' > '.join(above)}" if above else "")


def _whole_clauses(index, passages: list) -> list:
    """Each passage with the other passages of the same clause (a long clause is split, reader.MAX_CHARS),
    in reading order, without repeats."""
    out, seen = [], set()
    for p in passages:
        same = [q for q in index.passages if q.doc == p.doc and q.ref and q.ref == p.ref and q.kind == p.kind
                and abs(q.page - p.page) <= 2] if p.ref else [p]
        for q in same or [p]:
            if q.id not in seen:
                seen.add(q.id)
                out.append(q)
    return out


def _clause_pieces(passages: list) -> dict:
    """{passage id: the passages of its clause among these, in reading order} for a clause split into several
    passages (reader.MAX_CHARS). SBI's C.1 is pages 8 and 9: an answer cited the first passage for a condition
    in the second, which the person could not then find under [1] (2026-11-30)."""
    groups = {}
    for p in passages:
        if p.ref and p.kind == "clause":
            groups.setdefault((p.doc, p.ref), []).append(p)
    out = {}
    for same in groups.values():
        same.sort(key=lambda q: (q.page, int(q.id.rsplit("-", 1)[1])))
        # pieces of one clause are next to each other; a clause number used again far away is another clause
        runs = [[same[0]]]
        for q in same[1:]:
            if q.page - runs[-1][-1].last_page <= 1:
                runs[-1].append(q)
            else:
                runs.append([q])
        for run in runs:
            if len(run) > 1:
                out.update({q.id: run for q in run})
    return out


_EMPTY_CONDITIONS = re.compile(rf"\n\s*\**{re.escape(checks.CONDITIONS_HEAD)}\**\s*\n\s*[-•]\s*none found\b[^\n]*\s*$",
                               re.I)


def without_empty_conditions(answer: str, question: str) -> str:
    """The answer without a conditions part that only says none was found, for a question that is not about
    cover (checks.is_cover_question), where the part is not asked for: under "How do I port this policy?" it
    said "None found ..." below an answer that gave the conditions of porting (2026-11-30, SBI)."""
    if checks.is_cover_question(question):
        return answer
    m = _EMPTY_CONDITIONS.search(answer or "")
    return answer[:m.start()].rstrip() if m else answer


def retrieve_context(index, question: str, docs=None) -> tuple:
    """(hits, [(group, passage)]): what the model is given, within MAX_CONTEXT_CHARS."""
    hits = index.search(question, k=K_HITS, docs=docs)
    asked = _asked(question)
    if asked != question:
        # "My sum insured is Rs. 5,00,000. How much room rent is paid per day?": the facts about the person
        # pull the search away from the clause (2026-11-23: III.A.1 was missed); the asking part alone too
        more = index.search(asked, k=K_HITS, docs=docs)
        merged = hits[:K_HITS // 2] + more[:K_HITS // 2] + hits[K_HITS // 2:] + more[K_HITS // 2:]
        hits = list({h.id: h for h in merged}.values())[:K_HITS + 2]
    defs = [h.passage for h in index.definitions(question, docs=docs, limit=K_DEFINITIONS)]
    limits = _whole_clauses(index, [h.passage for h in index.limits(question, k=K_LIMITS, docs=docs)])
    # a search hit that is also among the limits is given as a limit, under the heading that tells the
    # model to list it in the conditions part
    limit_ids = {p.id for p in limits}
    found = [p for p in _whole_clauses(index, [h.passage for h in hits]) if p.id not in limit_ids]
    context, seen, size = [], set(), 0
    # the first search hits, then the definitions and the limits, then the rest of the hits
    order = [("found", p) for p in found[:3]] + [("definition", p) for p in defs] + \
            [("limit", p) for p in limits] + [("found", p) for p in found[3:]]
    for group, p in order:
        if p.id in seen:
            continue
        if size + len(p.text) > MAX_CONTEXT_CHARS and context:
            continue
        seen.add(p.id)
        context.append((group, p))
        size += len(p.text)
    return hits, context


def _asked(question: str) -> str:
    """The sentences of the question that ask (end with "?"), or the question itself."""
    parts = [question[a:b].strip() for a, b in checks.sentence_spans(question)]
    asked = [x for x in parts if x.endswith("?")]
    return " ".join(asked) if asked and len(asked) < len(parts) else question


def context_text(context: list, names: dict) -> str:
    parts = []
    for group, title in GROUPS:
        ps = [p for g, p in context if g == group]
        if ps:
            parts.append(f"{title}:\n\n" + "\n\n".join(f"[{p.id}] ({model_label(p, names)})\n{p.text}" for p in ps))
    return "\n\n".join(parts)


def was_cut_off(message) -> bool:
    """Did the model stop at its length limit (finish_reason "length"), or inside its reasoning?"""
    meta = getattr(message, "response_metadata", None) or {}
    if str(meta.get("finish_reason") or meta.get("stop_reason") or "").lower() in ("length", "max_tokens"):
        return True
    content = getattr(message, "content", "") or ""
    return isinstance(content, str) and bool(re.search(r"<think>(?!.*</think>)", content, re.S | re.I))


def _text(message) -> str:
    content = getattr(message, "content", "") or ""
    if not isinstance(content, str):
        content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return re.sub(r"<think>.*?(?:</think>|$)", "", content, flags=re.S | re.I).strip()


_LATE_CITATION = re.compile(r"([.!?])([ \t]*)(\[\s*D\d+-p\d+-\d+(?:\s*,\s*D\d+-p\d+-\d+)*\s*\])")
_EMPTY_CITATION = re.compile(r"\s*\[\s*(?:no\s+ids?|none|no\s+citation|n/?a|-)\s*\]", re.I)


_MIXED_CITATION = re.compile(r"\[([^\[\]]*\bD\d+-p\d+-\d+\b[^\[\]]*)\]")


def _ids_only(m) -> str:
    """A mark with passage ids and other words, "[D1-p23-2, calculation]" (2026-11-24, i3 and w1): the ids."""
    ids = re.findall(r"\bD\d+-p\d+-\d+\b", m.group(1))
    rest = re.sub(r"\bD\d+-p\d+-\d+\b", "", m.group(1))
    return "[" + ", ".join(ids) + "]" if re.search(r"[A-Za-z0-9]", rest) else m.group(0)


def tidy_citations(answer: str) -> str:
    """The citation marks only: "... per eye. [D1-p6-7] The ..." -> "... per eye [D1-p6-7]. The ..." (the
    sentence the citation belongs to is the one before it; 2026-11-23, DeepSeek-V4-Flash wrote them after
    the full stop); an empty mark "[no id]" is removed; and in a mark with ids and other words
    ("[D1-p23-2, calculation]") only the ids are kept. No word outside the marks is changed."""
    answer = _EMPTY_CITATION.sub("", answer)
    answer = _MIXED_CITATION.sub(_ids_only, answer)
    return _LATE_CITATION.sub(lambda m: f" {m.group(3)}{m.group(1)}", answer)


# ---------------------------------------------------------------- tools

SEARCH = "search_document"
CLAUSE = "read_clause"
SEARCH_DESCRIPTION = ("Search the person's document again, with other words: the words an insurance policy "
                      "would use for what is asked (for example 'pre-existing disease' for an illness the person "
                      "already has). Returns up to 4 passages that were not given yet, with their ids.")
CLAUSE_DESCRIPTION = ("Read a clause of the document by its reference as the document prints it, when a passage "
                      "refers to a clause that is not among the passages given (for 'Clause III.A.1.i', give "
                      "'III.A.1'), or to read a whole section with everything under it, such as a list of "
                      "exclusions. Returns its passages, with their ids; 'more' names the parts that did not fit.")
K_TOOL_PASSAGES = 4
MAX_TOOL_CHARS = 5000


def tools() -> list:
    """The three tools, for binding to the model (llm.get_llm(agent.tools())). Their work is done in
    _run_tools, which knows the session's index."""
    from langchain_core.tools import StructuredTool

    def search_document(query: str) -> dict:
        """(run by the agent)"""

    def read_clause(ref: str) -> dict:
        """(run by the agent)"""
    def waiting_period_end(start_date: str, months: int = 0, years: int = 0, days: int = 0,
                           on_date: str = "") -> dict:
        """(run by the agent)"""
    return [StructuredTool.from_function(calculator.calculate, name=checks.CALCULATOR,
                                         description=calculator.TOOL_DESCRIPTION),
            StructuredTool.from_function(waiting_period_end, name=dates.NAME, description=dates.TOOL_DESCRIPTION),
            StructuredTool.from_function(search_document, name=SEARCH, description=SEARCH_DESCRIPTION),
            StructuredTool.from_function(read_clause, name=CLAUSE, description=CLAUSE_DESCRIPTION)]


def clause_passages(index, ref: str, docs=None) -> list:
    """The passages of a clause by its reference: "III.A.1" -> III.A.1 and what is under it; "III.A.1.i"
    (an item of III.A.1, which is not a clause of its own) -> III.A.1."""
    out, size = [], 0
    for p in _clause_all(index, ref, docs):
        if size + len(p.text) > MAX_TOOL_CHARS and out:
            break
        out.append(p)
        size += len(p.text)
    return out


def _clause_all(index, ref: str, docs=None) -> list:
    """Every passage of the clause `ref` and under it (see clause_passages), however long."""
    ref = (ref or "").strip().strip(".").replace(" ", "")
    ref = re.sub(r"^(?:clause|section)\s*", "", ref, flags=re.I)
    while ref:
        found = [p for p in index.passages if (not docs or p.doc in docs) and p.ref
                 and (p.ref == ref or p.ref.startswith(ref + "."))]
        if found:
            return found
        if "." not in ref:
            return []
        ref = ref.rsplit(".", 1)[0]
    return []
    return []


def clause_rest(index, ref: str, shown: list, docs=None) -> list:
    """The references under `ref` that clause_passages left out because they did not fit (in order, once each)."""
    ids = {p.id for p in shown}
    return list(dict.fromkeys(p.ref for p in _clause_all(index, ref, docs) if p.id not in ids))


def _passages_result(passages: list, names: dict, empty: str) -> dict:
    if not passages:
        return {"passages": [], "note": empty}
    return {"passages": [{"id": p.id, "label": model_label(p, names), "text": p.text} for p in passages]}


def _run_tools(llm, messages: list, calls: list, run_tool) -> tuple:
    """Call the model; run its tool calls (run_tool(name, args) -> result dict) and call it again, up to
    MAX_TOOL_ROUNDS times. Returns (answer text, messages with the model's turns and the tool results)."""
    messages = list(messages)
    for _round in range(MAX_TOOL_ROUNDS + 1):
        reply = llm.invoke(messages)
        tool_calls = getattr(reply, "tool_calls", None) or []
        if not tool_calls:
            return tidy_citations(_text(reply)), messages + [reply]
        messages.append(reply)
        for tc in tool_calls:
            args = tc.get("args") or {}
            result = run_tool(tc.get("name"), args)
            calls.append({"name": tc.get("name"), "args": args, "result": result})
            messages.append(ToolMessage(content=json.dumps(result, ensure_ascii=False, default=str),
                                        tool_call_id=tc.get("id") or "call"))
    messages.append(HumanMessage("Write the answer now, without further tool calls."))
    reply = llm.invoke(messages)
    return tidy_citations(_text(reply)), messages + [reply]


def _provider() -> str:
    """Every model that answered a call of this question, in order: a run makes several calls (tool rounds,
    a repair), and one of them can fall back to another provider (2026-11-24, w1: one call went to Groq,
    yet only the last provider was named)."""
    try:
        import session
        used = session.current().providers_used
        if used:
            return ", ".join(dict.fromkeys(used))
        import llm as llm_module
        return llm_module.USAGE.get("last_provider") or ""
    except Exception:  # noqa: BLE001
        return ""


def _start_providers():
    try:
        import session
        session.current().providers_used.clear()
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------- the check

def check_answer(answer: str, context: list, known_ids, question: str, calls: list, cut: bool = False):
    """checks.check against the passages given (with the calculator's calls as its trace), plus
    checks.check_form, plus: an answer that says the document does not give something must have looked
    again first (search_document or read_clause). One traceground Result."""
    from traceground.result import Result
    passages = {p.id: {"text": p.text, "clause": p.clause, "ref": p.ref, "heads": " / ".join(h for h in p.path if h)}
                for _g, p in context}
    calc = [c for c in calls if c.get("name") in (checks.CALCULATOR, checks.DATE_TOOL)]
    r = checks.check(answer, passages, question, calc)
    extra = checks.check_form(answer, passages.keys(), known_ids, question,
                              {pid: p["text"] for pid, p in passages.items()})
    extra += checks.check_terms(answer, {p.id: " ".join(p.path + [p.text]) for _g, p in context}, question)
    extra += checks.check_topic(answer, {p.id: " ".join(p.path + [p.text]) for _g, p in context}, question,
                                {p.id: (p.id.split("-")[0], p.ref) if p.ref else None for _g, p in context})
    extra += checks.check_plans(answer, " ".join([question] + [" ".join(p.path + list(p.plans or []) + [p.text])
                                                               for _g, p in context]))
    if not answer.strip():
        extra.append(checks._finding("empty", "high", 0, 0, answer, "",
                                     "The answer is empty. Write the answer for the person."))
    elif cut:
        extra.append(checks._finding(
            "cut-off", "high", 0, 0, answer, "",
            "The answer was cut off at the length limit. Write it shorter: each item in a few words, fewer "
            "quotations, and in the conditions part only the items that apply."))
    looked = any(c.get("name") in (SEARCH, CLAUSE) for c in calls)
    if not looked and checks.says_not_in_document(answer):
        extra.append(checks._finding(
            "looked-again", "high", 0, 0, answer, "",
            "The answer says the document does not give something, without looking again. Call "
            f"{SEARCH} with the words a policy would use for it, or {CLAUSE} for a clause a passage refers to; "
            "say that the document does not give it only if they find nothing."))
    findings = sorted(r.findings + extra, key=lambda f: (f.start, f.check))
    # the problems a person is told of: one warning per sentence and wording, as render() shows them; "3
    # problems" under two warnings had two amounts of one sentence counted apart (2026-11-30, SBI)
    high = len({(f.sentence or "", person_warning(f)) for f in findings if f.severity == "high"})
    low = sum(f.severity != "high" for f in findings)
    verdict = "problems" if high else r.verdict
    m = re.match(r"(?:no problems|\d+ problems?)(?: and \d+ notes?)?\.\s*(.*)$", r.summary, re.S)
    checked = m.group(1) if m else r.summary
    head = (f"{high} problem{'s' if high != 1 else ''}" if high else "no problems") + \
        (f" and {low} note{'s' if low != 1 else ''}" if low else "")
    summary = f"{head}. {checked}".strip()
    return Result(verdict=verdict, findings=findings, summary=summary, stats={**r.stats, "problems_shown": high})


def findings_text(result) -> str:
    lines = []
    for f in result.findings:
        if f.severity != "high":
            continue
        where = f"\"{f.sentence.strip()[:160]}\": " if f.sentence else ""
        lines.append(f"- {where}{f.message}")
    return "\n".join(lines)


# ---------------------------------------------------------------- the graph

def _high(result) -> int:
    return sum(f.severity == "high" for f in result.findings)


def build(index, llm, names: dict | None = None):
    """The compiled graph for one session's index. llm: .invoke(messages) -> AIMessage, with tools()
    bound (llm.get_llm(agent.tools())), or a scripted stand-in in the tests. names: {document id: name
    shown to the model when there are several documents}."""
    names = names or {}
    known = {p.id for p in index.passages}

    def runner(state, context):
        """run_tool for _run_tools: the tools' passages are added to `context` (they may then be cited)."""
        given = {p.id for _g, p in context}

        def run(name, args):
            if name == checks.CALCULATOR:
                return calculator.calculate(str(args.get("expression", "")))
            if name == dates.NAME:
                keep = {k: args[k] for k in ("start_date", "months", "years", "days", "on_date") if k in args}
                try:
                    return dates.waiting_period_end(**keep, today=state.get("today"))
                except TypeError:
                    return {"error": "give start_date, and months, years or days"}
            if name == SEARCH:
                hits = index.search(str(args.get("query", "")), k=K_TOOL_PASSAGES + len(given),
                                    docs=state.get("docs"))
                new = [h.passage for h in hits if h.passage.id not in given][:K_TOOL_PASSAGES]
                found = new
                note = "no other passages match; the closest ones were already given"
            elif name == CLAUSE:
                found = clause_passages(index, str(args.get("ref", "")), state.get("docs"))
                new = [p for p in found if p.id not in given]
                note = "no clause with that reference in this document"
                rest = clause_rest(index, str(args.get("ref", "")), found, state.get("docs"))
                if rest:          # 2026-11-26: section D of Go Digit (9,757 characters) was cut at 5,000, unsaid
                    for p in new:
                        given.add(p.id)
                        context.append(("found", p))
                    out = _passages_result(found, names, note)
                    out["more"] = (f"The clause goes on beyond what fits here: {', '.join(rest)}. Read them with "
                                   f"{CLAUSE} before you give the whole list.")
                    return out
            else:
                return {"error": f"there is no tool {name!r}; the tools are {checks.CALCULATOR}, {dates.NAME}, "
                                 f"{SEARCH}, {CLAUSE}"}
            for p in new:
                given.add(p.id)
                context.append(("found", p))
            return _passages_result(found, names, note)
        return run

    def retrieve(state: State) -> State:
        hits, context = retrieve_context(index, state["question"], state.get("docs"))
        return {"hits": hits, "context": context}

    def answer(state: State) -> State:
        if not state["context"]:
            return {"answer": NOTHING_FOUND, "messages": [], "calls": [], "provider": ""}
        context = list(state["context"])
        _start_providers()
        messages = [SystemMessage(SYSTEM), HumanMessage(
            f"{context_text(context, names)}\n\nQuestion: {state['question']}{person_facts(state)}")]
        calls = []
        text, messages = _run_tools(llm, messages, calls, runner(state, context))
        return {"answer": without_empty_conditions(text, state["question"]), "messages": messages, "calls": calls,
                "context": context, "provider": _provider()}

    def check(state: State) -> State:
        messages = state.get("messages") or []
        cut = bool(messages) and was_cut_off(messages[-1])
        return {"result": check_answer(state["answer"], state["context"], known,
                                       state["question"] + person_facts(state), state.get("calls") or [], cut)}

    def repair(state: State) -> State:
        messages = list(state.get("messages") or []) + [HumanMessage(
            "An automatic check of your answer against the passages found these problems:\n"
            f"{findings_text(state['result'])}\n\nWrite the whole answer again, following the rules. Keep "
            "the sentences that were not flagged. Correct a flagged sentence rather than drop it: copy the "
            "number exactly from the passage that has it, cite that passage, or use a tool; a working-out "
            "from the calculator stays, cited with the passage its numbers come from (not \"[calculated]\"); "
            "remove only what no passage supports. Do not add a sentence saying that the document does not "
            f"give something unless you call {SEARCH} for it first.")]   # 2026-11-26: x06, x18, p12u
        calls = list(state.get("calls") or [])
        context = list(state["context"])
        text, messages = _run_tools(llm, messages, calls, runner(state, context))
        text = without_empty_conditions(text, state["question"])
        return {"answer": text, "messages": messages, "calls": calls, "context": context, "repaired": True,
                "provider": _provider(), "first_answer": state["answer"], "first_result": state["result"]}

    def choose(state: State) -> State:
        """After a repair: keep the first answer if the repaired one fails more checks (2026-11-26, x06: the
        repair was the model's reasoning, 26,000 characters, with 207 problems against the first answer's 2)."""
        first, now = state.get("first_result"), state["result"]
        empty = not (state.get("answer") or "").strip()     # 2026-11-26, p13i: an empty repair failed 1 check
        if first is not None and (state.get("first_answer") or "").strip() and (empty or _high(now) > _high(first)):
            return {"answer": state["first_answer"], "result": first, "kept_first": True}
        return {}

    def after_check(state: State) -> str:
        if state.get("repaired"):
            return "choose"
        bad = any(f.severity == "high" for f in state["result"].findings)
        return "repair" if bad and state.get("messages") else END

    g = StateGraph(State)
    g.add_node("retrieve", retrieve)
    g.add_node("answer", answer)
    g.add_node("check", check)
    g.add_node("repair", repair)
    g.add_node("choose", choose)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "answer")
    g.add_edge("answer", "check")
    g.add_conditional_edges("check", after_check, {"repair": "repair", "choose": "choose", END: END})
    g.add_edge("repair", "check")
    g.add_edge("choose", END)
    return g.compile()


def ask(question: str, index, llm, docs=None, names: dict | None = None, covered_since=None,
        today=None) -> State:
    """covered_since: the datetime.date the person's cover has been continuous since (they give it), or
    None. today: the date the date tool compares with (None: today)."""
    return build(index, llm, names).invoke({"question": question, "docs": docs, "repaired": False,
                                            "covered_since": covered_since, "today": today})


def person_facts(state) -> str:
    """What the person gave besides the question, as the model and the checks read it."""
    d = state.get("covered_since")
    return f"\n\nCovered continuously since: {dates.format_date(d)} ({d.isoformat()})." if d else ""


# ---------------------------------------------------------------- what the person sees

_ID_GROUP = re.compile(r"\s*\[((?:\s*D\d+-p\d+-\d+\s*,?)+)\]")

# what the person reads after a sentence that failed a check: the findings' own messages are written for
# the model's repair (they name passage ids and tools), so the person gets a plain version
_FOR_THE_PERSON = {
    "number": "this number is not in the clause cited", "cited-number": "this number is not in the clause cited",
    "number-not-in-cited": "this number is not in the clause cited",
    "conversion": "this period is given in other units than the clause; check that it is the same",
    "amount": "this amount is not in the clause cited and was not worked out by the calculator",
    "duration": "this period is not the one in the clause cited",
    "clause": "this clause number is not the one cited",
    "calculator-input": "this working-out uses a number that is not in the document or your question",
    "quote": "these words are not in the clause cited",
    "uncited": "this sentence cites no clause",
    "citation": "this sentence cites a clause that was not checked for this question",
    "citation-form": "this sentence's reference to the document is not in the right form",
    "advice": "this sentence goes beyond explaining the document",
    "wording": "this sentence is worded as if the insurer were speaking",
    "passages-word": "this sentence speaks of what the explanation was given, not of the document",
    "empty": "no explanation was written for this question; please ask again",
    "plan": "this sentence names a plan that the document's clauses given here do not name",
    "cut-off": "this explanation was cut off before its end, so part of it is missing",
    "looked-again": "the document was not searched again before saying it does not give this",
    "conditions-part": "the answer does not list the waiting periods, exclusions and limits that may apply",
    "self-contradiction": "this sentence says the document does not give something that the answer then gives",
    "date": "this date was not worked out by the date tool from the date you gave",
    "date-input": "this date was worked out from a date or a period that is not in the document or what you gave",
    "term": "this sentence names something that the clauses it cites do not mention",   # a note: not shown
    "reasoning": "this sentence is not part of the explanation; ignore it",
    # the checks of traceground on the calls to the calculator and the date tool; until 2026-11-29 they had no
    # words here and a person read only "this sentence did not pass the check" (the app, Bengali, room rent)
    "argument": "this working-out uses a number that is not in the document or your question",
    "value-to-field": "this amount is not the one the calculator worked out for it",
    "failed-call": "this sentence relies on a working-out that failed",
    "tool-not-called": "this sentence speaks of a working-out that was not made",
    "self-talk": "this sentence is not part of the explanation; ignore it",
    # 2026-11-30 (SBI, "will the policy cover 100% of a 4 lakh bill?")
    "payment": "this sentence says how much will be paid; only the insurer decides what a claim gets",
    "whichever": "the clause cited does not say \"whichever is less\" or \"whichever is higher\"",
    # 2026-12-01 (heldout_claude.json c09: the organ donor's condition cited to the ambulance cover)
    "topic": "this sentence cites a clause about something else",
}
NOT_CHECKED = "Not confirmed by the check"


def person_warning(f, language: str = "en") -> str:
    """'Not confirmed by the check: this amount is not in the clause cited ...; check it in the document.'
    In another language, the same warning from ui_text.json (written once, never by a model)."""
    if language != "en":
        return ui_text.warning(f.check, language)
    what = _FOR_THE_PERSON.get(f.check, "this sentence did not pass the check")
    return f"{NOT_CHECKED}: {what}; check it in the document."


# ---------------------------------------------------------------- a cited passage, as the person reads it

_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|#~$])")
# a line that starts an item of a list: "a)", "(b)", "ii.", "15.Piles", "3.37.", "6.2 Expenses", "•"
_ITEM = re.compile(r"^(?:\(?[a-zA-Z][.)]\s|\(?[ivxlIVXL]{1,6}[.)]\s|\(\w{1,4}\)\s"
                   r"|\d{1,3}(?:\.\d{1,3})*[.)](?=\s|[A-Za-z])|\d{1,3}(?:\.\d{1,3})+(?=\s)|[•▪●◦■\-–]\s)")
_LIST_START = re.compile(r"^(\d+)([.)])|^([+\-])(?=\s)")


_PRIVATE_GLYPH = re.compile("[\ue000-\uf8ff]")    # a PDF's bullet from a symbol font, shown as a box


def _md_line(text: str) -> str:
    """One line of a document as Markdown that shows it as it is: no emphasis, no link, no heading and
    no list numbering made out of its characters ("37. Room Rent" stays "37. Room Rent"). A symbol-font
    bullet (ICICI's claim procedure, 2026-11-24) is shown as "•"."""
    text = _PRIVATE_GLYPH.sub("•", text)
    text = _MD_SPECIAL.sub(r"\\\1", text.strip())
    return _LIST_START.sub(lambda m: f"{m.group(1)}\\{m.group(2)}" if m.group(1) else f"\\{m.group(3)}", text)


def _reflow(p) -> list:
    """The passage's lines as the document means them: the lines of a paragraph that the PDF wrapped
    are joined again; a heading, each item of a list and a line ending with ':' stay on their own."""
    lines = [ln.strip() for ln in _join_urls(p.text).splitlines() if ln.strip()]
    out = []
    for i, ln in enumerate(lines):
        if not out:
            out.append(ln)
            continue
        prev = out[-1]
        heading = (i == 1 and p.path and prev == p.path[-1].strip() and len(prev.split()) <= 8
                   and ln[:1].isupper())
        if heading or _ITEM.match(ln) or prev.endswith(":"):
            out.append(ln)
        elif re.search(r"[A-Za-z]-$", prev) and ln[:1].islower():
            out[-1] = prev + ln                     # "non-" | "disclosure": one word, as printed
        else:
            out[-1] = prev + " " + ln
    return out


# a web address the PDF breaks over two lines: "...uploads/c6a2844dd65446" | "019b130ffbae1fa20f.pdf" (SBI
# Arogya Supreme H.D.2 and H.D.3, 2026-11-30: only the first half was a link, to a page that does not exist),
# "OMBUDSMAN-" | "ADDRESS.pdf" (Bajaj), "https://www.manipalcigna." | "com/downloads/claims"; never a list
# item or a word after a whole address ("https://bimabharosa.irdai.gov.in/" | "E.1.9.", "...com." | "16.")
_URL_BROKEN = re.compile(r"((?:https?://|www\.)[^\s]+)\n(?=([\w%~/=&?#.-]+))")
_FILE_END = re.compile(r"\.(?:pdf|html?|aspx|php|jsp)$", re.I)


def _join_urls(text: str) -> str:
    def join(m):
        url, rest = m.group(1), m.group(2)
        if _FILE_END.search(rest.rstrip(".")) or (url[-1] in ".-" and len(rest) >= 4 and
                                                    re.search(r"[a-z]{2}[./]", rest, re.I)):
            return url
        return m.group(0)
    return _URL_BROKEN.sub(join, text)


def passage_markdown(p) -> str:
    """A cited passage, readable: a clause as a quote with its own line breaks (one heading, one list
    item per line), a table as a table; a web address broken over two lines is joined."""
    lines = [ln for ln in _join_urls(p.text).splitlines() if ln.strip()]
    if p.kind == "table" and any(" | " in ln for ln in lines):
        head, rows = [], []
        for ln in lines:
            if " | " in ln:
                rows.append([_md_line(c) or " " for c in ln.split(" | ")])
            elif not rows:
                head.append(_md_line(ln))           # a caption above the table
            else:
                rows.append([_md_line(ln)])         # a line of one cell: kept, never dropped
        n = max(len(r) for r in rows)
        rows = [r + [" "] * (n - len(r)) for r in rows]
        table = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * n] + ["| " + " | ".join(r) + " |" for r in rows[1:]]
        return ("**" + " ".join(head) + "**\n\n" if head else "") + "\n".join(table)
    out = _reflow(p)
    if len(out) > 1 and p.path and out[0] == p.path[-1].strip() and len(out[0].split()) <= 8:
        first = "**" + _md_line(out[0]) + "**"
    else:
        first = _md_line(out[0]) if out else ""
    return "> " + "  \n> ".join([first] + [_md_line(ln) for ln in out[1:]])


def render(state: State, names: dict | None = None, numbers: dict | None = None, disclaimer: bool = True,
           translation=None, language: str = "en") -> tuple:
    """(the answer as Markdown, with numbered sources [1], [2] in place of the ids and a plain warning
    (person_warning) right after each sentence that failed a check; the sources: label and full text of each passage cited, the
    calculator's working, and the note that this is not advice).
    translation (translate.Translation of state["answer"]) and language: the answer in that language, sentence
    by sentence, each warning after the sentence it is about and a note after a sentence left in English; the
    warnings and notes in the language (ui_text.json); the passages cited stay as the document writes them."""
    names = names or {}
    answer = state.get("answer") or ""
    result = state.get("result")
    by_id = {p.id: p for _g, p in state.get("context") or []}
    pieces_of = _clause_pieces(list(by_id.values()))
    numbers = {} if numbers is None else numbers           # shared by the answers of several documents
    first = len(numbers)

    def chips(m):
        out = []
        for pid in re.findall(r"D\d+-p\d+-\d+", m.group(1)):
            pid = pieces_of[pid][0].id if pid in pieces_of else pid          # one clause, one number
            if pid not in numbers:
                numbers[pid] = len(numbers) + 1
            out.append(str(numbers[pid]))
        return " [" + ", ".join(dict.fromkeys(out)) + "]"

    # warnings by sentence span; a finding without a sentence (the whole answer) goes below it
    at, general = {}, []
    if result is not None:
        for f in result.findings:
            if f.severity != "high":
                continue
            if not f.sentence:
                general.append(person_warning(f, language))
                continue
            pos = answer.find(f.sentence)
            end = pos + len(f.sentence) if pos >= 0 else len(answer)
            at.setdefault(end, []).append(person_warning(f, language))
    spans = checks.sentence_spans(answer) if translation is not None and language != "en" else None
    if spans and len(spans) == len(translation.sentences):
        md = _translated(answer, spans, translation, at, chips, language)
    else:
        pieces, last = [], 0
        for end in sorted(at):
            pieces.append(_ID_GROUP.sub(chips, answer[last:end]))
            pieces.append(" ⚠️ *" + " ".join(dict.fromkeys(at[end])) + "*")
            last = end
        pieces.append(_ID_GROUP.sub(chips, answer[last:]))
        md = "".join(pieces)
    md = re.sub(r" \[(\d+)\](?: \[\1\])+", r" [\1]", md)     # "[D1-p8-5][D1-p9-1]": two pieces, one clause
    if general:
        md += "\n\n" + "\n".join(f"⚠️ *{m}*" for m in dict.fromkeys(general))
    src = []
    for pid, n in list(numbers.items())[first:]:
        p = by_id.get(pid)
        if p is None:
            src.append(f"**[{n}]** `{pid}`: {ui_text.t('not_among', language)}")
            continue
        whole = pieces_of.get(pid, [p])
        if len(whole) > 1:                                    # a clause split over passages, shown whole
            p = dataclasses.replace(p, text="\n".join(q.text for q in whole),
                                    last_page=max(q.last_page for q in whole))
        src.append(f"**[{n}]** {label(p, names)}\n\n{passage_markdown(p)}")
    workings = []
    for c in state.get("calls") or []:
        if c.get("name") != checks.CALCULATOR or not isinstance(c.get("result"), dict):
            continue
        w = c["result"].get("working")
        w = w if isinstance(w, list) else [w] if w else []
        workings += [x for x in w if not re.fullmatch(r"[\d,.\s]+", str(x))]   # calculate(1): "1" is no working
    if workings:
        src.append(f"**{ui_text.t('worked_calculator', language)}** " + "; ".join(dict.fromkeys(workings)))
    days = [c["result"]["working"] for c in state.get("calls") or [] if c.get("name") == dates.NAME
            and isinstance(c.get("result"), dict) and c["result"].get("working")]
    if days:
        note = DATE_NOTE if language == "en" else ui_text.t("date_note", language)
        src.append(f"**{ui_text.t('worked_dates', language)}** " + "; ".join(dict.fromkeys(days)) + f". *{note}*")
    if disclaimer:
        src.append(f"*{disclaimer_text(language)}*")
    return md, "\n\n".join(src)


def disclaimer_text(language: str = "en") -> str:
    return DISCLAIMER if language == "en" else ui_text.t("disclaimer", language)


_WORDS = re.compile(r"[^\W\d_]{2,}")


def _translated(answer: str, spans: list, translation, at: dict, chips, language: str) -> str:
    """The translated answer: the text between sentences (line breaks, "- ") as in the English, each sentence
    translated or, where no translation passed the check, in English with a note; each warning after the
    sentence its English ends in. If no sentence could be translated, one note above the English answer."""
    worded = {i for i, (english, _t, _p) in enumerate(translation.sentences) if _WORDS.search(english)}
    all_english = bool(worded) and all(translation.sentences[i][1] is None for i in worded)
    warnings = {}
    for end, found in at.items():
        i = next((k for k, (_a, b) in enumerate(spans) if b >= end), len(spans) - 1)
        warnings.setdefault(i, []).extend(found)
    pieces, last = [], 0
    for i, (a, b) in enumerate(spans):
        english, translated, _problems = translation.sentences[i]
        pieces.append(_ID_GROUP.sub(chips, answer[last:a]))
        pieces.append(_ID_GROUP.sub(chips, english if translated is None else translated))
        if i in warnings:
            pieces.append(" ⚠️ *" + " ".join(dict.fromkeys(warnings[i])) + "*")
        if translated is None and i in worded and not all_english:
            pieces.append(" ℹ️ *" + ui_text.t("sentence_in_english", language) + "*")
        last = b
    pieces.append(_ID_GROUP.sub(chips, answer[last:]))
    md = "".join(pieces)
    return ("ℹ️ *" + ui_text.t("answer_in_english", language) + "*\n\n" + md) if all_english else md
