"""
test_llm_offline.py - the provider order, the caps and the data-policy rules, without any network.
Adapted from "Ask Your Quantum Physics Research Papers".
"""
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import llm

_KEYS = ["GROQ_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ALLOW_OPENAI", "ALLOW_GEMINI",
         "MAX_OPENAI_CALLS", "USE_OLLAMA", "GROQ_MODEL", "GROQ_FALLBACK_MODEL", "GEMINI_MODEL", "OLLAMA_MODEL",
         "PROVIDER_ORDER", "OLLAMA_NUM_CTX", "OLLAMA_THINK", "PAID_FIRST", "OPENAI_MODEL", "HF_TOKEN", "USE_HF",
         "HF_MODEL", "HF_FALLBACK_MODEL", "MAX_HF_CALLS", "DAILY_HF_CALLS", "HF_REASONING_EFFORT", "HF_BASE_URL",
         "PROVIDERS_ONLY", "EXTRA_BASE_URL", "EXTRA_API_KEY", "EXTRA_MODEL"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Remove settings loaded from your .env, so the tests behave the same on every machine."""
    for k in _KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm, "ON_SPACE", False)


def names():
    return [n for n, _ in llm.build_providers([])]


def test_default_chain_is_hf_then_groq(monkeypatch):
    for k, v in (("HF_TOKEN", "hf"), ("USE_HF", "1"), ("GROQ_API_KEY", "x")):
        monkeypatch.setenv(k, v)
    assert names() == ["HF DeepSeek-V4-Flash-0731:deepinfra", "HF backup gpt-oss-120b:deepinfra",
                       "Groq", "Groq backup (gpt-oss-20b)"]


def test_hugging_face_is_opt_in(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    assert names() == []                                      # a token alone spends nothing
    monkeypatch.setenv("USE_HF", "1")
    monkeypatch.setenv("HF_FALLBACK_MODEL", "")
    assert names() == ["HF DeepSeek-V4-Flash-0731:deepinfra"]
    m = llm.hf_chat_model("openai/gpt-oss-120b:deepinfra")
    assert m.openai_api_base == "https://router.huggingface.co/v1" and m.reasoning_effort == "low"
    assert llm.hf_chat_model(llm.DEFAULT_HF_MODEL).reasoning_effort is None
    monkeypatch.setenv("HF_REASONING_EFFORT", "none")
    assert llm.hf_chat_model("openai/gpt-oss-20b").reasoning_effort is None


def test_gemini_needs_permission_and_never_runs_on_a_space(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert "Gemini" not in names()                            # a key alone: off (free-tier terms)
    monkeypatch.setattr(llm, "ON_SPACE", True)
    monkeypatch.setenv("ALLOW_GEMINI", "1")
    assert "Gemini" not in names()                            # never on a Space, even when allowed


def test_gemini_allowed_locally_says_what_to_install(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.setenv("ALLOW_GEMINI", "1")
    try:
        import langchain_google_genai  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="pip install langchain-google-genai"):
            llm.build_providers([])
    else:
        assert "Gemini" in names()


def test_ollama_only_when_asked_and_never_on_a_space(monkeypatch):
    assert names() == []
    monkeypatch.setenv("USE_OLLAMA", "1")
    (name, model), = llm.build_providers([])
    assert name == "Ollama (local)" and model.bound.num_ctx == 16384 and model.bound.reasoning is False
    monkeypatch.setattr(llm, "ON_SPACE", True)
    assert names() == []


def test_openai_is_paid_last_and_never_on_a_space(monkeypatch):
    for k, v in (("GROQ_API_KEY", "x"), ("OPENAI_API_KEY", "sk-test"), ("OPENAI_MODEL", "gpt-4.1-mini")):
        monkeypatch.setenv(k, v)
    assert not any(n.startswith("OpenAI") for n in names())   # never without ALLOW_OPENAI=1
    monkeypatch.setenv("ALLOW_OPENAI", "1")
    assert names()[-1].startswith("OpenAI gpt-4.1-mini (paid")
    monkeypatch.setenv("PROVIDER_ORDER", "openai,groq")       # cannot move paid forward
    assert names()[-1].startswith("OpenAI")
    monkeypatch.setenv("PAID_FIRST", "1")                     # only explicitly, for development
    assert names()[0].startswith("OpenAI")
    monkeypatch.setattr(llm, "ON_SPACE", True)
    assert not any(n.startswith("OpenAI") for n in names())


def test_no_extra_endpoint_any_more(monkeypatch):
    for k, v in (("EXTRA_BASE_URL", "https://example.org/v1"), ("EXTRA_API_KEY", "k"), ("EXTRA_MODEL", "m")):
        monkeypatch.setenv(k, v)
    assert names() == []                                      # its data policy would be unknown


def test_provider_order_from_env(monkeypatch):
    for k, v in (("HF_TOKEN", "hf"), ("USE_HF", "1"), ("GROQ_API_KEY", "x")):
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("PROVIDER_ORDER", "groq, hf")
    assert names()[:2] == ["Groq", "HF DeepSeek-V4-Flash-0731:deepinfra"]
    monkeypatch.setenv("PROVIDER_ORDER", "hf")
    monkeypatch.setenv("PROVIDERS_ONLY", "1")                 # benchmark one model: no fallbacks
    assert names() == ["HF DeepSeek-V4-Flash-0731:deepinfra"]


def test_groq_backup_comes_right_after_groq_and_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    providers = llm.build_providers([])
    assert [n for n, _ in providers] == ["Groq", "Groq backup (gpt-oss-20b)"]
    assert providers[0][1].bound.max_retries == 0             # main model does not wait on a rate limit
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", "")
    providers = llm.build_providers([])
    assert [n for n, _ in providers] == ["Groq"] and providers[0][1].bound.max_retries == 4


def test_nothing_configured_raises():
    with pytest.raises(RuntimeError, match="No LLM configured"):
        llm.get_llm([])
    with pytest.raises(RuntimeError, match="No language model is configured"):
        llm.text_llm()


def test_paid_cap_stops_calls(monkeypatch):
    monkeypatch.setenv("MAX_OPENAI_CALLS", "2")
    llm.USAGE["openai_calls"] = 0
    capped = llm._openai_with_cap(GenericFakeChatModel(messages=iter([AIMessage("a"), AIMessage("b"), AIMessage("c")])))
    capped.invoke("hi")
    capped.invoke("hi")
    with pytest.raises(RuntimeError, match="cap reached"):
        capped.invoke("hi")
    assert llm.USAGE["openai_calls"] == 2


def test_hugging_face_calls_are_capped_per_run_and_per_day(monkeypatch, tmp_path):
    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    monkeypatch.setenv("MAX_HF_CALLS", "1")
    llm.USAGE["hf_calls"] = 0
    capped = llm._hf_with_cap(GenericFakeChatModel(messages=iter([AIMessage("a"), AIMessage("b")])))
    assert capped.invoke("hi").content == "a"
    with pytest.raises(RuntimeError, match="cap reached"):
        capped.invoke("again")
    llm.USAGE["hf_calls"] = 0
    monkeypatch.setenv("MAX_HF_CALLS", "0")
    monkeypatch.setenv("DAILY_HF_CALLS", "1")
    capped = llm._hf_with_cap(GenericFakeChatModel(messages=iter([AIMessage("a"), AIMessage("b")])))
    capped.invoke("hi")
    with pytest.raises(RuntimeError, match="daily cap reached"):
        capped.invoke("again")
    text = (tmp_path / "hf_usage.json").read_text(encoding="utf-8")
    assert '"calls": 1' in text and "hi" not in text          # a count only, never the request
    llm.USAGE["hf_calls"] = 0


def test_failure_reasons_are_named():
    assert llm._reason(RuntimeError("Error code: 402 - You have exceeded your monthly included credits")) == \
        "Hugging Face credits used up"
    assert llm._reason(RuntimeError("Error code: 429 rate limit")) == "rate limit"
    assert llm._reason(RuntimeError("402 Client Error: Payment Required for url")) == "Hugging Face credits used up"
    assert llm._reason(RuntimeError("Error code: 413 - Request too large")) == "request too large"


def test_a_token_count_is_not_read_as_a_status_code():
    # 2026-11-27: a Groq rate limit holding a number with "402" in it was named "Hugging Face credits used up"
    msg = "Error code: 429 - Rate limit reached for model openai/gpt-oss-120b: Limit 8000, Used 6598, Requested 1402"
    assert llm._reason(RuntimeError(msg)) == "rate limit"
    assert llm._reason(RuntimeError("tokens per minute: Limit 8000, Used 4130, Requested 4130")) != "request too large"


class _Boom:
    def __init__(self, msg):
        self.msg = msg

    def invoke(self, _):
        raise ConnectionError(self.msg)


def test_fallback_uses_next_provider_and_prints_no_request(capsys):
    ok = GenericFakeChatModel(messages=iter([AIMessage("hello")]))
    chain = llm.chain_providers([("Groq", _Boom("model_not_found")), ("Groq backup", ok)])
    assert chain.invoke("my policy number is 12345").content == "hello"
    out = capsys.readouterr().out
    assert "answered by Groq backup" in out and "12345" not in out


def test_all_fail_gives_short_summary():
    chain = llm.chain_providers([("Groq", _Boom("model_not_found")), ("Ollama (local)", _Boom("refused"))])
    with pytest.raises(llm.AllProvidersFailed) as e:
        chain.invoke("hi")
    assert "Groq: ConnectionError: model_not_found" in str(e.value) and "Ollama (local)" in str(e.value)


def test_model_list_keeps_tool_callers_and_prices_a_question():
    import hf_models
    data = [{"id": "openai/gpt-oss-120b", "providers": [
                {"provider": "a", "status": "live", "supports_tools": True, "context_length": 131072,
                 "pricing": {"input": 0.5, "output": 1.0}},
                {"provider": "b", "status": "live", "supports_tools": True, "pricing": {"input": 0.04, "output": 0.17}},
                {"provider": "c", "status": "live", "supports_tools": False, "pricing": {"input": 0.01, "output": 0.01}}]},
            {"id": "some/chat-only", "providers": [{"provider": "a", "status": "live", "supports_tools": False}]},
            {"id": "x/no-price", "providers": [{"provider": "d", "status": "live", "supports_tools": True}]},
            {"id": "x/staging", "providers": [{"provider": "e", "status": "staging", "supports_tools": True,
                                              "pricing": {"input": 0.0, "output": 0.0}}]}]
    rows = hf_models.tool_capable(data, 6000, 600)
    assert [r["model"] for r in rows] == ["openai/gpt-oss-120b", "x/no-price"]   # tool callers, live only
    best = rows[0]
    assert best["provider"] == "b" and best["n_tool_providers"] == 2 and best["shortlist"]
    assert best["cost_per_question"] == pytest.approx((0.04 * 6000 + 0.17 * 600) / 1e6)
    assert rows[1]["cost_per_question"] is None


class _ScriptedChat:
    """A stand-in chat model that answers with scripted tool calls (bind_tools returns itself)."""

    def __init__(self, expressions):
        self.expressions = list(expressions)
        self.seen = []

    def bind_tools(self, tools):
        assert [t.name for t in tools] == ["calculate"]
        return self

    def invoke(self, messages):
        self.seen.append(list(messages))
        e = self.expressions.pop(0)
        calls = [] if e is None else [{"name": "calculate", "args": {"expression": e}, "id": f"c{len(self.seen)}"}]
        return AIMessage(content="", tool_calls=calls, usage_metadata={"input_tokens": 300, "output_tokens": 50,
                                                                      "total_tokens": 350})


def test_tool_test_first_try_and_after_one_correction():
    import hf_models
    assert hf_models.tool_test(_ScriptedChat(["percent_of(1, 500000)"]))["status"] == "works"
    assert hf_models.tool_test(_ScriptedChat(["1% of 500000"]))["status"] == "works"     # gpt-oss's wording
    chat = _ScriptedChat(["500000 * 1% ", "500000 * 1 / 100"])
    r = hf_models.tool_test(chat)
    assert r["status"] == "works after one correction" and r["usage"]["input_tokens"] == 600
    assert "percent_of" in chat.seen[1][-1].content            # the model was shown the calculator's error
    assert hf_models.tool_test(_ScriptedChat(["6000", "7000"]))["status"] == "no correct tool call"
    assert hf_models.tool_test(_ScriptedChat([None]))["status"] == "no correct tool call"


class _Slow:
    def __init__(self, seconds, text):
        self.seconds, self.text = seconds, text

    def invoke(self, messages):
        import time
        from langchain_core.messages import AIMessage
        time.sleep(self.seconds)
        return AIMessage(content=self.text)


def test_a_provider_without_a_reply_by_the_deadline_is_left_for_the_next(capsys):
    # 2026-12-02, the Space: DeepSeek took up to 151 s for one translation call, though the client's timeout was
    # 120 s; with a deadline the next model of the chain answers
    chain = llm.chain_providers([("HF DeepSeek", _Slow(2.0, "slow")), ("HF backup gpt-oss", _Slow(0, "quick"))],
                                deadline=0.3)
    import time
    t0 = time.time()
    assert chain.invoke([]).content == "quick"
    assert time.time() - t0 < 1.5
    out = capsys.readouterr().out
    assert "HF DeepSeek (no reply within 0 s) failed -> answered by HF backup gpt-oss" in out


def test_the_last_provider_has_no_deadline():
    chain = llm.chain_providers([("HF DeepSeek", _Slow(0.6, "slow"))], deadline=0.1)
    assert chain.invoke([]).content == "slow"
    assert llm.chain_providers([("A", _Slow(0.3, "a")), ("B", _Slow(0, "b"))]).invoke([]).content == "a"   # none


def test_translations_have_a_deadline_of_40_seconds(monkeypatch):
    import translate
    seen = {}
    monkeypatch.setattr(llm, "text_llm", lambda **kw: seen.update(kw) or "chain")
    monkeypatch.delenv("TRANSLATE_DEADLINE", raising=False)
    assert translate.translator() == "chain" and seen["deadline"] == 40.0
    monkeypatch.setenv("TRANSLATE_DEADLINE", "25")
    translate.translator()
    assert seen["deadline"] == 25.0
