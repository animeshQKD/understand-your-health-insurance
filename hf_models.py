"""
hf_models.py - which open models on the Hugging Face router can drive this agent, and what they cost.

    python hf_models.py                     list chat models whose provider supports TOOL CALLING,
                                            cheapest first, with the cost of one agent question
    python hf_models.py --search qwen       only models whose name contains 'qwen'
    python hf_models.py --test openai/gpt-oss-120b
    python hf_models.py --test openai/gpt-oss-120b:deepinfra Qwen/Qwen3-32B:nscale
                                            several models; ':provider' pins the provider (and its price)
                                            one tiny tool-calling request through the router
                                            (costs a fraction of a cent of your credits)

The agent needs a model that calls tools reliably (every amount is worked out by the calculator
tool), so only providers with supports_tools are listed. The cost per question is an ESTIMATE until
Phase 1 measures it: about 6,000 input and 600 output tokens (instructions plus about 14 retrieved
passages, a short answer); change it with --tokens-in/--tokens-out.
Needs HF_TOKEN in .env only for --test (the list itself is public).
"""
import argparse
import json
import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()
ROUTER = os.getenv("HF_BASE_URL", "https://router.huggingface.co/v1")
# cheap tool callers worth comparing in Phase 1 (Gemma 4 also for Hindi and Bengali in Phase 4)
SHORTLIST = ("deepseek-ai/DeepSeek-V4-Flash-0731", "deepseek-ai/DeepSeek-V4.1-Flash-1017",
             "openai/gpt-oss-120b", "openai/gpt-oss-20b",
             "google/gemma-4-26B-A4B-it", "google/gemma-4-31B-it", "zai-org/GLM-5.3-Flash")


def fetch_models() -> list[dict]:
    import requests
    headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.getenv("HF_TOKEN") else {}
    r = requests.get(f"{ROUTER}/models", headers=headers, timeout=30)
    r.raise_for_status()
    return r.json().get("data", [])


def tool_capable(models: list[dict], tokens_in: int, tokens_out: int, search: str = "") -> list[dict]:
    """One row per model: its cheapest LIVE provider that supports tool calling (prices in USD per
    million tokens; cost of one agent question in USD; None when the provider gives no price)."""
    rows = []
    for m in models:
        mid = m.get("id", "")
        if search and search.lower() not in mid.lower():
            continue
        best = None
        for p in m.get("providers") or []:
            if not p.get("supports_tools") or p.get("status", "live") != "live":
                continue
            price = p.get("pricing") or {}
            pin, pout = price.get("input"), price.get("output")
            cost = (pin * tokens_in + pout * tokens_out) / 1e6 if pin is not None and pout is not None else None
            row = {"model": mid, "provider": p.get("provider", "?"), "context": p.get("context_length"),
                   "price_in": pin, "price_out": pout, "cost_per_question": cost,
                   "n_tool_providers": 0, "shortlist": any(mid.lower() == s.lower() for s in SHORTLIST)}
            if best is None or (cost is not None and (best["cost_per_question"] is None
                                                      or cost < best["cost_per_question"])):
                best = row
        if best:
            best["n_tool_providers"] = sum(1 for p in m.get("providers") or [] if p.get("supports_tools"))
            rows.append(best)
    rows.sort(key=lambda r: (r["cost_per_question"] is None, r["cost_per_question"] or 0, r["model"]))
    return rows


def print_table(rows: list[dict], limit: int, budget: float):
    from rich.console import Console
    from rich.table import Table
    t = Table(title=f"Hugging Face router: models with tool calling ({len(rows)} found; * = shortlist)")
    t.add_column("model", no_wrap=True)
    for c in ("cheapest tool provider", "context", "$ / M in", "$ / M out", "$ / question",
              f"questions per ${budget:g}"):
        t.add_column(c)
    for r in rows[:limit]:
        cost = r["cost_per_question"]
        t.add_row(("* " if r["shortlist"] else "") + r["model"], f"{r['provider']} (of {r['n_tool_providers']})",
                  f"{r['context']:,}" if r["context"] else "?",
                  "?" if r["price_in"] is None else f"{r['price_in']:.2f}",
                  "?" if r["price_out"] is None else f"{r['price_out']:.2f}",
                  "?" if cost is None else f"{cost:.4f}",
                  "?" if not cost else f"{budget / cost:,.0f}")
    Console().print(t)


QUESTION = ("Room rent is capped at 1% of a sum insured of Rs. 5,00,000 per day. What is the cap per day? "
            "Use the tool; do not work it out yourself.")


def calculator_tool():
    from langchain_core.tools import StructuredTool

    import calculator
    return StructuredTool.from_function(calculator.calculate, name="calculate",
                                        description=calculator.TOOL_DESCRIPTION)


def tool_test(chat) -> dict:
    """Ask `chat` (a LangChain chat model) the QUESTION with the calculator tool. If its first call is wrong,
    give it the calculator's answer (an error message, as the agent will) and let it try once more.
    Returns {"status": "works" | "works after one correction" | "no correct tool call", "calls", "usage"}."""
    import json as _json

    from langchain_core.messages import HumanMessage, ToolMessage

    import calculator
    bound = chat.bind_tools([calculator_tool()])
    messages = [HumanMessage(QUESTION)]
    calls_seen, usage = [], {"input_tokens": 0, "output_tokens": 0}
    for attempt in range(2):
        reply = bound.invoke(messages)
        um = getattr(reply, "usage_metadata", None) or {}
        for k in usage:
            usage[k] += int(um.get(k) or 0)
        calls = getattr(reply, "tool_calls", None) or []
        calls_seen += calls
        if not calls:
            break
        result = calculator.calculate(calls[0]["args"].get("expression", ""))
        if calls[0]["name"] == "calculate" and result.get("value") == 5000:
            return {"status": "works" if attempt == 0 else "works after one correction",
                    "calls": calls_seen, "usage": usage}
        messages += [reply, ToolMessage(content=_json.dumps(result), tool_call_id=calls[0].get("id") or "call")]
    return {"status": "no correct tool call", "calls": calls_seen, "usage": usage,
            "reply": str(getattr(reply, "content", ""))[:200]}


def smoke_test(model: str) -> int:
    """One tool-calling question with this project's calculator through the Hugging Face router."""
    if not os.getenv("HF_TOKEN"):
        print("HF_TOKEN is empty in .env (create a token at https://huggingface.co/settings/tokens)")
        return 1
    import llm
    t0 = time.time()
    try:
        r = tool_test(llm.hf_chat_model(model, max_tokens=300))
    except Exception as e:  # noqa: BLE001
        print(f"FAILED ({llm._reason(e)}): {str(e)[:300]}")
        return 1
    u = r["usage"]
    print(f"{r['status'].upper()}: {model} in {time.time() - t0:.1f} s, "
          f"{u['input_tokens']} tokens in / {u['output_tokens']} out")
    print("  tool calls:", json.dumps(r["calls"])[:400] if r["calls"] else f"none; reply: {r.get('reply', '')!r}")
    return 0 if r["status"].startswith("works") else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search", default="", help="only models whose id contains this text")
    ap.add_argument("--limit", type=int, default=40, help="rows to show (default 40)")
    ap.add_argument("--tokens-in", type=int, default=6000, help="input tokens per question (estimate: 6000)")
    ap.add_argument("--tokens-out", type=int, default=600, help="output tokens per question (estimate: 600)")
    ap.add_argument("--budget", type=float, default=2.0, help="USD for the 'questions per $' column (default 2)")
    ap.add_argument("--test", metavar="MODEL", nargs="+",
                    help="send one tool-calling request to each model (pin a provider with model:provider)")
    a = ap.parse_args()
    if a.test:
        return max(smoke_test(m) for m in a.test)
    rows = tool_capable(fetch_models(), a.tokens_in, a.tokens_out, a.search)
    print_table(rows, a.limit, a.budget)
    os.makedirs("results", exist_ok=True)
    json.dump(rows, open("results/hf_models.json", "w", encoding="utf-8"), indent=1)
    print("Saved results/hf_models.json. Prices are the providers' list prices; the cost per question is "
          "an estimate until Phase 1 measures it; the shortlist (*) is what Phase 1 compares.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
