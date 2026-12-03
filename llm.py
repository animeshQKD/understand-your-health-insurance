"""
llm.py - the model chain: cheap Hugging Face models first, then Groq's free tier, with hard caps on
paid calls. Copied from "Ask Your Quantum Physics Research Papers" (itself from the Quantum Information
Agent) and changed for documents that may hold personal and health information.

Order (PROVIDER_ORDER in .env or the Space variables; providers without a key are skipped):
  1. hf           Hugging Face router, HF_MODEL        needs HF_TOKEN and USE_HF=1 (credits are money)
  2. hf_backup    Hugging Face router, HF_FALLBACK_MODEL
  3. groq         Groq free tier, GROQ_MODEL           needs GROQ_API_KEY
  4. groq_backup  Groq free tier, GROQ_FALLBACK_MODEL  (its own rate limit: answers when groq is busy)
  5. ollama       local, OLLAMA_MODEL                  only with USE_OLLAMA=1 (the run-it-yourself path)
  6. gemini       Gemini free tier                     only with ALLOW_GEMINI=1, and NEVER on a Space
  7. openai       PAID, capped                         only with ALLOW_OPENAI=1, and NEVER on a Space

Why Gemini is off: the Gemini API terms (effective 2026-03-23) say of the free tier "Do not submit
sensitive, confidential, or personal information to the Unpaid Services", and that human reviewers may
read the input. Users' policies and claim letters are exactly that. ALLOW_GEMINI=1 is for development on
public or synthetic documents only.

Data handling of the providers on the Space (checked 2026-11-22; check again before the release):
  * Hugging Face router: does not store the request body or the response; the provider is pinned in the
    model name (":deepinfra"), and DeepInfra does not store inputs to disk or train on them.
  * Groq: does not train on inputs; turn on Zero Data Retention in the Groq console (Data Controls),
    otherwise Groq may keep request data for a limited time (see Groq's data-retention documentation).

Models (prices from huggingface.co/inference/models on 2026-11-23, USD per million tokens in / out):
  HF_MODEL           deepseek-ai/DeepSeek-V4-Flash-0731:deepinfra   0.06 / 0.18, tools, 1M context
  HF_FALLBACK_MODEL  openai/gpt-oss-120b:deepinfra                  0.04 / 0.17, tools, 131k context
  GROQ_MODEL         openai/gpt-oss-120b      GROQ_FALLBACK_MODEL  openai/gpt-oss-20b   (free tier)
The choice is confirmed or changed by measurement in Phase 1 (citation correctness, cost per question).

If a provider fails, the next one is tried. If all fail, you get ONE short message listing why each
failed. Run  python check_llms.py  to test each provider on its own.
"""
FILES_VERSION = "2026-11-23a"

import logging
import os
import re
import threading
import time

from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda

load_dotenv()
# Hide a harmless notice printed when Gemini (development only) takes over mid-question.
for _name in ("langchain_google_genai", "langchain_google_genai.chat_models"):
    logging.getLogger(_name).setLevel(logging.ERROR)

HF_ROUTER = "https://router.huggingface.co/v1"
ON_SPACE = bool(os.getenv("SPACE_ID"))          # set by Hugging Face on a Space
DEFAULT_HF_MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731:deepinfra"
DEFAULT_HF_FALLBACK = "openai/gpt-oss-120b:deepinfra"
USAGE = {"openai_calls": 0, "hf_calls": 0, "last_provider": None, "by_provider": {},   # successful calls
         "input_tokens": 0, "output_tokens": 0}                          # as reported by the provider


class AllProvidersFailed(RuntimeError):
    pass


def _short(err: Exception) -> str:
    text = f"{type(err).__name__}: {err}".replace("\n", " ")
    return text[:220] + ("..." if len(text) > 220 else "")


def _reason(err: Exception) -> str:
    """One or two words saying why a provider failed (shown in the terminal)."""
    t = f"{type(err).__name__} {err}".lower()
    if isinstance(err, DeadlinePassed):
        return str(err)                                    # "no reply within 40 s"
    # a status code only where it is one ("error code: 402", "402 client error"), never a token count such as
    # "requested 1402" in a rate-limit message (2026-11-27: a Groq rate limit was named "credits used up")
    found = re.findall(r"(?:error code|status(?: code)?)\W{0,3}(\d{3})\b|\b(\d{3}) client error", t)
    code = {c for pair in found for c in pair if c}
    # checked first: Groq reports a too-large request as 413 with code 'rate_limit_exceeded'
    if "413" in code or "too large" in t or "context length" in t or "context_length" in t:
        m = re.search(r"limit\D{0,3}(\d+)\D+requested\D{0,3}(\d+)", t)
        return f"request too large: limit {m.group(1)}, requested {m.group(2)} tokens" if m else \
            "request too large"
    if "402" in code or "payment required" in t or "included credits" in t or "insufficient credit" in t:
        return "Hugging Face credits used up"
    if "daily cap" in t:
        return "daily cap of this app reached"
    if "cap reached" in t:
        return "call cap of this run reached"
    if "per day" in t or "(tpd)" in t or "(rpd)" in t or "daily" in t:
        return "daily limit reached"
    if "429" in code or "rate limit" in t or "rate_limit" in t or "resource_exhausted" in t or "quota" in t:
        return "rate limit"
    if "tool_use_failed" in t or "failed to call a function" in t or \
            ("tool" in t and ("400" in t or "validation" in t)):
        return "bad tool call"
    if "503" in code or "overloaded" in t or "unavailable" in t:
        return "overloaded"
    if "timeout" in t or "timed out" in t:
        return "timeout"
    if "connect" in t or "refused" in t:
        return "not reachable"
    detail = re.sub(r"\s+", " ", str(err)).strip()[:70]       # unknown: show the start of the message
    return f"{type(err).__name__}: {detail}" if detail else type(err).__name__


_DAY_LOCK = threading.Lock()


def _usage_file() -> str:
    return os.path.join(os.getenv("LOG_DIR", "logs"), "hf_usage.json")


def hf_calls_today(add: int = 0) -> int:
    """Hugging Face calls made today (UTC), kept in logs/hf_usage.json so a restart of the app does not
    reset the daily cap. add=1 counts one more call. Never raises (a broken file counts as 0)."""
    import datetime
    import json
    today = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    with _DAY_LOCK:
        try:
            with open(_usage_file(), encoding="utf-8") as f:
                d = json.load(f)
            n = int(d.get("calls", 0)) if d.get("date") == today else 0
        except (OSError, ValueError, TypeError, AttributeError):
            n = 0
        if add:
            n += add
            try:
                os.makedirs(os.path.dirname(_usage_file()), exist_ok=True)
                with open(_usage_file(), "w", encoding="utf-8") as f:
                    json.dump({"date": today, "calls": n}, f)
            except OSError:
                pass
        return n


def _hf_with_cap(model):
    """Hugging Face credits are real money beyond the monthly included amount: hard caps per run
    (MAX_HF_CALLS, 0 = none) and per UTC day (DAILY_HF_CALLS, 0 = none). Over a cap the call fails,
    so the next (free) provider answers."""
    run_cap = int(os.getenv("MAX_HF_CALLS", "0" if ON_SPACE else "300"))
    day_cap = int(os.getenv("DAILY_HF_CALLS", "150" if ON_SPACE else "0"))

    def call(messages):
        if run_cap and USAGE["hf_calls"] >= run_cap:
            raise RuntimeError(f"Hugging Face cap reached ({run_cap} calls this run); raise MAX_HF_CALLS in .env")
        if day_cap and hf_calls_today() >= day_cap:
            raise RuntimeError(f"Hugging Face daily cap reached ({day_cap} calls today, UTC); "
                               "raise DAILY_HF_CALLS")
        USAGE["hf_calls"] += 1
        if day_cap:
            hf_calls_today(add=1)
        return model.invoke(messages)

    return RunnableLambda(call, name="hf_capped")


def hf_chat_model(model: str, max_tokens: int | None = None, timeout: float | None = None):
    """A chat model served by the Hugging Face router. `model` may name the provider or a policy,
    e.g. 'openai/gpt-oss-120b', 'Qwen/Qwen3-32B:groq' or 'meta-llama/Llama-3.3-70B-Instruct:cheapest'.
    No retries and a 45 s timeout by default (HF_RETRIES, HF_TIMEOUT): the next model in the chain is the
    retry. With 1 retry and 90 s, a rate limit and a 504 made one answer take 105.8 s (2026-11-24, g2)."""
    from langchain_openai import ChatOpenAI
    # 4096 (HF_MAX_TOKENS): a complete list of a policy's exclusions did not fit in 2048 (2026-11-26, fifth
    # held-out run: p13u was cut off in its conditions part, p13i came back empty, its reasoning cut off)
    max_tokens = max_tokens or int(os.getenv("HF_MAX_TOKENS", "4096"))
    extra = {}
    effort = os.getenv("HF_REASONING_EFFORT", "low").strip().lower()
    if "gpt-oss" in model and effort not in ("", "none", "off"):
        extra["reasoning_effort"] = effort           # gpt-oss: think less -> faster, fewer tokens
    return ChatOpenAI(model=model, base_url=os.getenv("HF_BASE_URL", HF_ROUTER), api_key=os.environ["HF_TOKEN"],
                      temperature=0, max_tokens=max_tokens, max_retries=int(os.getenv("HF_RETRIES", "0")),
                      timeout=timeout or float(os.getenv("HF_TIMEOUT", "45")), **extra)


def _openai_with_cap(model):
    cap = int(os.getenv("MAX_OPENAI_CALLS", "20"))

    def call(messages):
        if USAGE["openai_calls"] >= cap:
            raise RuntimeError(f"paid cap reached ({cap} calls this run); raise MAX_OPENAI_CALLS in .env")
        USAGE["openai_calls"] += 1
        return model.invoke(messages)

    return RunnableLambda(call, name="openai_capped")


def _bind(model, tools):
    """Bind the tools; tools=None (a step that uses no tools) leaves the
    model unbound, since some APIs reject an empty tool list."""
    return model if tools is None else model.bind_tools(tools)


def text_llm(max_tokens: int | None = None, timeout: float | None = None, hf_models: tuple | None = None,
             deadline: float | None = None):
    """The provider chain without tools, for plain text answers: .invoke(messages) -> AIMessage. max_tokens
    and timeout (seconds) replace the usual ones of the Hugging Face, Groq and OpenAI models (translate.py:
    a translation into Telugu is long, and DeepSeek's reasoning counts against the reply's tokens). deadline:
    see chain_providers."""
    providers = build_providers(None, max_tokens, timeout, hf_models)
    if not providers:
        raise RuntimeError("No language model is configured. On the Space: add HF_TOKEN (and USE_HF=1) or "
                           "GROQ_API_KEY as Space secrets. Locally: add them to .env, or run Ollama."
                           if ON_SPACE else "No language model is configured: add HF_TOKEN with USE_HF=1, "
                           "or GROQ_API_KEY, to .env (or USE_OLLAMA=1 with Ollama running).")
    USAGE["order"] = " -> ".join(n for n, _ in providers)
    return chain_providers(providers, deadline)


def build_providers(tools, max_tokens: int | None = None, timeout: float | None = None, hf_models: tuple | None = None):
    """Return [(name, runnable_with_tools)] in priority order (see PROVIDER_ORDER). hf_models: (main, backup)
    Hugging Face models in place of HF_MODEL and HF_FALLBACK_MODEL (translate.py: TRANSLATE_HF_MODEL)."""
    providers = []

    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq

        def groq(model, retries):
            # reasoning_effort="low": gpt-oss thinks less before answering -> faster, fewer tokens.
            extra = {"reasoning_effort": "low"} if "gpt-oss" in model else {}
            # max_tokens caps the reply (our answers are short). If Groq counts the requested
            # size against the per-minute token limit, a smaller cap also leaves room for more calls.
            return _bind(ChatGroq(model=model, temperature=0, max_retries=retries, max_tokens=max_tokens or 2048,
                            **extra), tools)

        main = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        backup = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b").strip()
        if backup and backup != main:
            # main model: fail fast on a rate limit (no waiting) -> the backup answers at once
            providers.append(("groq", "Groq", groq(main, 0)))
            # backup model: may wait out its own rate limit (the client sleeps as Groq asks)
            providers.append(("groq_backup", f"Groq backup ({backup.split('/')[-1]})", groq(backup, 3)))
        else:
            providers.append(("groq", "Groq", groq(main, 4)))

    if os.getenv("HF_TOKEN") and os.getenv("USE_HF", "0") == "1":     # opt-in: credits are money
        main = os.getenv("HF_MODEL", DEFAULT_HF_MODEL).strip()
        backup = os.getenv("HF_FALLBACK_MODEL", DEFAULT_HF_FALLBACK).strip()
        if hf_models:
            main, backup = (m.strip() for m in hf_models)
        short = lambda m: m.split("/")[-1]                                     # noqa: E731
        providers.append(("hf", f"HF {short(main)}",
                          _hf_with_cap(_bind(hf_chat_model(main, max_tokens, timeout), tools))))
        if backup and backup != main:
            providers.append(("hf_backup", f"HF backup {short(backup)}",
                              _hf_with_cap(_bind(hf_chat_model(backup, max_tokens, timeout), tools))))

    if os.getenv("GOOGLE_API_KEY") and os.getenv("ALLOW_GEMINI") == "1" and not ON_SPACE:   # see the docstring
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as e:
            raise RuntimeError("ALLOW_GEMINI=1 needs: pip install langchain-google-genai") from e
        # timeout: give up after 25 s (an overloaded Gemini can otherwise hang for minutes)
        m = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
                                   temperature=0, max_retries=0, timeout=25)
        providers.append(("gemini", "Gemini", _bind(m, tools)))

    if os.getenv("USE_OLLAMA", "0") == "1" and not ON_SPACE:
        try:
            from langchain_ollama import ChatOllama
        except ImportError as e:
            raise RuntimeError("USE_OLLAMA=1 needs: pip install langchain-ollama") from e
        # num_ctx: Ollama's default context (about 4096 tokens) is SMALLER than one agent request
        # (instructions + tool descriptions + tool results), so the start of the conversation was
        # silently cut off - the model then forgot what it had done and repeated calls.
        # reasoning=False: no long hidden "thinking" for models such as qwen3 (much faster).
        m = ChatOllama(model=os.getenv("OLLAMA_MODEL", "qwen3:8b"), temperature=0,
                       num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "16384")), num_predict=2048,
                       reasoning=os.getenv("OLLAMA_THINK", "0") == "1", keep_alive="30m")
        providers.append(("ollama", "Ollama (local)", _bind(m, tools)))

    if os.getenv("OPENAI_API_KEY") and os.getenv("ALLOW_OPENAI") == "1" and not ON_SPACE:   # paid: never public
        from langchain_openai import ChatOpenAI
        name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        m = ChatOpenAI(model=name, max_tokens=max_tokens or 2048, max_retries=1, timeout=timeout or 90,
                       **_openai_options(name))
        providers.append(("openai", f"OpenAI {name} (paid, max {os.getenv('MAX_OPENAI_CALLS', '20')} calls)",
                          _openai_with_cap(_bind(m, tools))))
    return [(name, model) for _key, name, model in _ordered(providers)]


def _openai_options(model: str) -> dict:
    """Reasoning models (gpt-5*, o1/o3/o4*) reject temperature=0; give them low reasoning effort."""
    if model.startswith(("gpt-5", "o1", "o3", "o4")):
        return {"reasoning_effort": os.getenv("OPENAI_REASONING_EFFORT", "low")}
    return {"temperature": 0}


DEFAULT_ORDER = "hf,hf_backup,groq,groq_backup,ollama,gemini"   # as in .env.example


def _ordered(providers):
    """Sort by PROVIDER_ORDER in .env (e.g. groq,gemini,groq_backup,ollama). Providers not
    listed keep their default place after the listed ones. Paid OpenAI is last, unless
    PAID_FIRST=1 is set explicitly (for development, together with ALLOW_OPENAI=1)."""
    wanted = [k.strip().lower() for k in os.getenv("PROVIDER_ORDER", DEFAULT_ORDER).split(",") if k.strip()]
    rank = {k: i for i, k in enumerate(wanted)}
    free = [p for p in providers if p[0] != "openai"]
    paid = [p for p in providers if p[0] == "openai"]
    free.sort(key=lambda p: rank.get(p[0], len(rank)))      # stable: unlisted keep default order
    if os.getenv("PROVIDERS_ONLY") == "1":                   # e.g. benchmark one model: no fallbacks
        free = [p for p in free if p[0] in rank]
        paid = [p for p in paid if "openai" in rank]
    return paid + free if os.getenv("PAID_FIRST") == "1" else free + paid


class DeadlinePassed(Exception):
    """A provider gave no reply within the deadline of chain_providers."""


def _within(model, messages, seconds: float):
    """model.invoke(messages), or DeadlinePassed after `seconds`. The call itself cannot be stopped: it goes on
    in its thread and its reply is dropped (it still counts as a Hugging Face call). The client's own timeout
    is no deadline: with TIMEOUT 120 s, a translation call by DeepSeek took 151 s on the Space (2026-12-02)."""
    import contextvars
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(contextvars.copy_context().run, model.invoke, messages)
    pool.shutdown(wait=False)
    try:
        return future.result(timeout=seconds)
    except FutureTimeout:
        raise DeadlinePassed(f"no reply within {seconds:.0f} s") from None


def chain_providers(providers, deadline: float | None = None):
    """Try each provider in order; report every failure if none works. deadline (seconds): a provider that has
    not replied by then is left for the next one (all but the last, which has none after it)."""
    def call(messages):
        errors = []
        for i, (name, model) in enumerate(providers):
            t0 = time.time()
            try:
                last = i == len(providers) - 1
                out = model.invoke(messages) if not deadline or last else _within(model, messages, deadline)
                secs = time.time() - t0
                if errors:      # tell the user a fallback was needed, and why
                    why = ", ".join(f"{n} ({r})" for n, _, r in errors)
                    print(f"  [llm] {why} failed -> answered by {name} ({secs:.0f} s)")
                    if name.startswith("Ollama") and not USAGE.get("warned_local"):
                        USAGE["warned_local"] = True
                        print("  [llm] NOTE: every cloud model is unavailable (daily free quota used up or "
                              "overloaded), so the small local Ollama model is answering. It is slow and "
                              "much less reliable. Best: stop and try again after the quotas reset "
                              "(Groq: within 24 h). To fail fast instead, set USE_OLLAMA=0 in .env.")
                elif secs > 15:   # times and provider names only: never the question or the document
                    why = ("local model on this computer" if name.startswith("Ollama") else
                           "slow reply: a rate limit, a busy provider or long reasoning" if name.startswith("HF")
                           else "probably waiting out a rate limit")
                    print(f"  [llm] {name} took {secs:.0f} s ({why})")
                USAGE["last_provider"] = name
                import session
                session.current().last_provider = name      # per user in the web app
                session.current().providers_used.append(name)   # all of them, for "Answered by" (agent.py)
                USAGE["by_provider"][name] = USAGE["by_provider"].get(name, 0) + 1
                um = getattr(out, "usage_metadata", None) or {}
                USAGE["input_tokens"] += int(um.get("input_tokens") or 0)
                USAGE["output_tokens"] += int(um.get("output_tokens") or 0)
                return out
            except Exception as e:   # noqa: BLE001 - we want to try the next provider
                errors.append((name, _short(e), _reason(e)))
        lines = "\n".join(f"  - {n}: {msg}" for n, msg, _ in errors)
        raise AllProvidersFailed(f"Every LLM provider failed:\n{lines}\n"
                                 "Run  python check_llms.py  to diagnose.")
    return RunnableLambda(call, name="free_first_llm")


class RoutedLLM:
    """The provider chain, bound to a chosen subset of the tools on demand (cached per subset).
    invoke() uses all tools; for_tools(names) only the named ones (see routing.py)."""

    def __init__(self, tools):
        self.tools = list(tools)
        providers = build_providers(self.tools)
        if not providers:
            raise RuntimeError("No LLM configured. Add HF_TOKEN (with USE_HF=1) or GROQ_API_KEY "
                               "as Space secrets (Settings -> Variables and secrets)." if ON_SPACE else
                               "No LLM configured. Add HF_TOKEN (with USE_HF=1) or GROQ_API_KEY to .env, "
                               "or set USE_OLLAMA=1 with Ollama running.")
        USAGE["order"] = " -> ".join(n for n, _ in providers)
        self._cache = {frozenset(t.name for t in self.tools): chain_providers(providers)}

    def for_tools(self, names):
        key = frozenset(n for n in names if any(t.name == n for t in self.tools))
        if key not in self._cache:
            self._cache[key] = chain_providers(build_providers([t for t in self.tools if t.name in key]))
        return self._cache[key]

    def invoke(self, messages):
        return self._cache[frozenset(t.name for t in self.tools)].invoke(messages)


def get_llm(tools):
    llm = RoutedLLM(tools)
    print("LLM order:", USAGE["order"])
    return llm
