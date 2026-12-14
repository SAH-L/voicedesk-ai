"""LLM client — must never raise, must retry the right errors."""

from __future__ import annotations

import pytest

from core.llm import LLM, LLMResponse, _is_retryable, build_system_prompt, shape_for_speech


# ── retry classification ────────────────────────────────────
@pytest.mark.parametrize("msg", [
    "429 RESOURCE_EXHAUSTED", "503 UNAVAILABLE high demand",
    "500 internal error", "deadline exceeded", "connection reset",
])
def test_transient_errors_are_retryable(msg):
    """Only the literal string '429' was matched before, so a routine 503
    propagated and killed the process."""
    assert _is_retryable(Exception(msg)) is True


@pytest.mark.parametrize("msg", ["400 INVALID_ARGUMENT", "401 unauthorized", "404 not found"])
def test_client_errors_are_not_retryable(msg):
    assert _is_retryable(Exception(msg)) is False


# ── no-raise contract ───────────────────────────────────────
def test_missing_api_key_returns_a_fallback_instead_of_raising():
    r = LLM(api_key="").generate("hello")
    assert isinstance(r, LLMResponse)
    assert r.ok is False and r.error == "missing_api_key" and r.text


def test_api_failure_degrades_gracefully(monkeypatch):
    llm = LLM(api_key="test-key")

    class Boom:
        class models:
            @staticmethod
            def generate_content(**_):
                raise RuntimeError("503 UNAVAILABLE")

    monkeypatch.setattr(llm, "_ensure_client", lambda: None)
    monkeypatch.setattr(llm, "_client", Boom(), raising=False)
    monkeypatch.setattr("config.cfg.llm.max_retries", 1)

    r = llm.generate("hello")
    assert r.ok is False and r.text and "503" in (r.error or "")


def test_empty_model_response_degrades(monkeypatch):
    llm = LLM(api_key="test-key")

    class EmptyResp:
        candidates = []

        @property
        def text(self):
            raise ValueError("no parts")

    class Client:
        class models:
            @staticmethod
            def generate_content(**_):
                return EmptyResp()

    monkeypatch.setattr(llm, "_ensure_client", lambda: None)
    monkeypatch.setattr(llm, "_client", Client(), raising=False)
    monkeypatch.setattr(llm, "_build_config", lambda p: None)

    r = llm.generate("hello")
    assert r.ok is False and r.text


def test_result_unpacks_as_a_tuple_for_legacy_callers():
    text, elapsed = LLM(api_key="").generate("hi")
    assert isinstance(text, str) and isinstance(elapsed, float)


# ── prompt + shaping ────────────────────────────────────────
def test_system_prompt_is_grounded_and_config_driven():
    from config import cfg

    prompt = build_system_prompt()
    assert cfg.business.name in prompt
    assert cfg.business.hours_human in prompt
    assert "Dr. Jones" in prompt
    assert "GROUNDING CONTRACT" in prompt
    assert "112" in prompt


def test_shape_for_speech_strips_markdown():
    out = shape_for_speech("**Bold** and `code` and [link](http://x.com)\n\n- bullet")
    for junk in ("*", "`", "[", "](", "http"):
        assert junk not in out


def test_history_is_trimmed():
    llm = LLM(api_key="test-key")
    for i in range(40):
        llm._history.append({"role": "user", "parts": [{"text": str(i)}]})
    llm._trim_history()
    assert llm.history_length <= 12


def test_prompt_states_the_agent_can_book():
    """Grounding made it over-refuse: it told a caller "I don't have the
    ability to book appointments directly" mid-booking."""
    prompt = build_system_prompt()
    assert "CAN book" in prompt
    assert "Never tell a caller you are unable to book" in prompt


@pytest.fixture
def fake_gemini(monkeypatch):
    """LLM(model="main", backup "backup") whose answers the test scripts."""
    import time
    from types import SimpleNamespace

    from config import cfg
    from core import llm as llm_mod

    monkeypatch.setattr(cfg.llm, "backup_model", "backup")
    monkeypatch.setattr(cfg.llm, "max_retries", 2)
    monkeypatch.setattr(cfg.llm, "hedge_s", 0.05)
    monkeypatch.setattr(cfg.llm, "timeout_s", 0.4)
    monkeypatch.setattr(llm_mod, "_RESTING", {})
    used, behaviour = [], {}

    def generate_content(model, contents, config):
        used.append(model)
        what = behaviour.get(model, "Hello.")
        if what == "hang":
            time.sleep(1.5)
        if isinstance(what, Exception):
            raise what
        return SimpleNamespace(text=what)

    m = LLM(api_key="k", model="main")
    m._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return m, used, behaviour


def test_backup_model_answers_when_the_main_one_is_rate_limited(fake_gemini):
    m, used, behaviour = fake_gemini
    behaviour["main"] = RuntimeError("429 RESOURCE_EXHAUSTED")
    assert m.generate("hi").ok and used == ["main", "backup"]
    # The main model is left alone for a moment instead of failing every turn.
    assert m.generate("hi").ok and used == ["main", "backup", "backup"]


def test_backup_model_answers_when_the_main_one_stalls(fake_gemini):
    m, used, behaviour = fake_gemini
    behaviour["main"] = "hang"
    r = m.generate("hi")
    assert r.ok and r.elapsed < 0.4 and used == ["main", "backup"]


def test_total_outage_is_bounded_and_then_skipped(fake_gemini):
    m, used, behaviour = fake_gemini
    behaviour.update(main="hang", backup="hang")
    r = m.generate("hi")
    assert not r.ok and r.elapsed < 1
    assert not m.generate("hi").ok and len(used) == 2      # no new requests for now


def test_bad_request_is_not_retried(fake_gemini):
    m, used, behaviour = fake_gemini
    behaviour["main"] = RuntimeError("400 INVALID_ARGUMENT")
    assert not m.generate("hi").ok and used == ["main"]
