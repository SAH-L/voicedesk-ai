"""
LLM Integration — Google Gemini client.

Hardening over the previous version:
  * a hard per-request timeout (a hung call used to stall the voice loop
    forever, with the caller hearing silence)
  * retries on 429 AND on 500/502/503/504 and transport errors, with
    exponential backoff and jitter — previously only the literal string "429"
    was matched, so a transient 503 propagated and killed the process
  * `generate()` never raises. It returns a spoken fallback and an `ok` flag,
    so one bad API call degrades a single turn instead of ending the call
  * thinking disabled by default on gemini-2.5-* — it adds latency and
    consumes max_output_tokens, which can leave zero tokens for the answer
  * a grounding contract in the system prompt: state only what is in the
    knowledge block, otherwise offer to check
"""

from __future__ import annotations

import logging
import queue
import random
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from config import cfg

logger = logging.getLogger(__name__)

MAX_HISTORY_MESSAGES = 12

# Errors worth retrying — transient server/transport problems.
_RETRYABLE_CODES = (429, 500, 502, 503, 504)
_RETRYABLE_MARKERS = (
    "429", "500", "502", "503", "504", "rate limit", "resource_exhausted",
    "unavailable", "deadline", "timeout", "timed out", "connection",
    "temporarily", "overloaded", "internal error",
)

_FALLBACK_RESPONSE = (
    "Sorry, I'm having trouble looking that up right now. "
    "Could you try asking again, or would you like me to put you through to a colleague?"
)


def knowledge_block(profile) -> str:
    """Facts the model may state, from the profile (shared with LLMAgent)."""
    b = cfg.business
    lines = [f"- Business: {profile.name}" + (f" — {profile.description}" if profile.description else ""),
             f"- Opening hours: {b.hours_human}. Closed outside those hours.",
             f"- Address: {b.address}"]
    if profile.phone:
        lines.append(f"- Phone: {profile.phone}")
    by_type: dict[str, list] = {}
    for item in profile.catalog:
        by_type.setdefault(item["type"], []).append(item)
    for kind, items in by_type.items():
        listed = ", ".join(
            f"{i['name']} ({i['details']})" if i.get("details") else i["name"] for i in items)
        lines.append(f"- {kind.capitalize()}s: {listed}")
    lines += [f"- {fact}" for fact in profile.facts]
    for faq in profile.faqs:
        lines.append(f"- Q: {faq['q']} A: {faq['a']}")
    return "\n".join(lines)


def build_system_prompt() -> str:
    """Compose the system prompt from the active profile — one source of truth."""
    from core.profile import active

    p = active()
    label = p.booking.get("label", "booking")
    return f"""You are {p.agent_name}, the AI {p.role} for {p.name}.

KNOWLEDGE (the ONLY facts you may state):
{knowledge_block(p)}

WHAT YOU CAN DO:
- You CAN book, cancel and reschedule a {label} — the booking system does
  this for you. Never tell a caller you are unable to book, or offer to hand
  them to a colleague for scheduling. If details are missing, just ask for
  them.

GROUNDING CONTRACT — this is your most important rule:
- You may ONLY state a fact that appears in KNOWLEDGE above or in the
  CONVERSATION CONTEXT supplied below.
- If you are asked anything else, you MUST NOT guess. Say you don't have that
  information and offer to take a message for a colleague.
- Never invent people, services, times, prices or policies.

STYLE:
- This is a phone call. Keep replies to 1-2 short sentences.
- Warm, calm and professional. Never use markdown, bullets or emoji.
- Never give medical advice. If someone describes an emergency, tell them to
  hang up and dial 112 (or 108 for an ambulance) immediately.
"""


def shape_for_speech(text: str) -> str:
    """Clean LLM output for natural speech synthesis."""
    if not text:
        return ""
    s = text
    s = re.sub(r"```[\s\S]*?```", "", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"^#{1,6}\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"\*{1,3}(.+?)\*{1,3}", r"\1", s, flags=re.DOTALL)
    s = re.sub(r"_{1,3}(.+?)_{1,3}", r"\1", s, flags=re.DOTALL)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"^\s*[-*•]\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*\d+\.\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"https?://\S+", "", s)
    s = s.replace("&", " and ")
    s = re.sub(r"\be\.g\.\s*", "for example ", s)
    s = re.sub(r"\bi\.e\.\s*", "that is ", s)
    s = s.replace(" etc.", " and so on")
    s = re.sub(r"\n{2,}", ". ", s)
    s = re.sub(r"\n", " ", s)
    s = re.sub(r"\s{2,}", " ", s)
    s = re.sub(r"\.{2,}", ".", s)
    return s.strip()


@dataclass
class LLMResponse:
    """Outcome of a generation attempt."""

    text: str
    elapsed: float
    ok: bool = True
    error: Optional[str] = None

    # Legacy call sites unpack `text, elapsed = llm.generate(...)`.
    def __iter__(self):
        return iter((self.text, self.elapsed))


@dataclass
class StepResult:
    """One model step: spoken text and/or tool calls [(name, args), ...]."""

    text: str = ""
    calls: list = field(default_factory=list)
    raw: Any = None            # the model's own content, to replay into history
    ok: bool = True
    error: Optional[str] = None
    elapsed: float = 0.0


def _is_retryable(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(code, int) and code in _RETRYABLE_CODES:
        return True
    blob = f"{type(exc).__name__} {exc}".lower()
    return any(marker in blob for marker in _RETRYABLE_MARKERS)


_CLIENTS: dict[str, Any] = {}
# The API rejects request deadlines shorter than this, so shorter limits are
# enforced only on our side.
_MIN_API_TIMEOUT_S = 10.0


# Model name -> when to try it again after it was rate limited or stalled.
_RESTING: dict[str, float] = {}
_REST_S = 30.0
# Pseudo-model: no model answered at all, so don't make every turn wait.
_ALL = "*"
_REST_ALL_S = 8.0


class LLM:
    """Google Gemini client for conversational responses."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        system_prompt: Optional[str] = None,
    ) -> None:
        # `or` would let an explicit empty string fall back to config,
        # making the unconfigured path untestable.
        self.api_key = api_key if api_key is not None else cfg.llm.api_key
        self.model_name = model or cfg.llm.model
        self.max_tokens = max_tokens or cfg.llm.max_tokens
        self.temperature = temperature if temperature is not None else cfg.llm.temperature
        self.system_prompt = system_prompt or build_system_prompt()

        self._client = None
        self._history: list[dict[str, Any]] = []

    # ── client ──────────────────────────────────────────────
    @property
    def is_configured(self) -> bool:
        return bool(self.api_key) and self.api_key != "your-api-key-here"

    def _ensure_client(self) -> None:
        if self._client is not None:
            return
        if not self.is_configured:
            raise ValueError("GEMINI_API_KEY is not set. Add it to your .env file.")
        from google import genai
        from google.genai import types as genai_types

        # One client per key: a new connection costs seconds, and every profile
        # switch builds a new agent.
        if self.api_key not in _CLIENTS:
            _CLIENTS[self.api_key] = genai.Client(
                api_key=self.api_key,
                http_options=genai_types.HttpOptions(
                    timeout=int(max(cfg.llm.timeout_s, _MIN_API_TIMEOUT_S) * 1000)),
            )
        self._client = _CLIENTS[self.api_key]
        logger.info(
            f"Gemini client ready (model={self.model_name}, timeout={cfg.llm.timeout_s}s)"
        )

    def _build_config(self, sys_prompt: str, model: Optional[str] = None):
        from google.genai import types

        model = model or self.model_name
        kwargs: dict[str, Any] = dict(
            system_instruction=sys_prompt,
            max_output_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        # gemini-2.5-* think by default; that latency and token spend is not
        # acceptable on a phone call, and it can consume the entire output
        # budget leaving an empty response.
        if model.startswith("gemini-3"):
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
        elif "2.5" in model and cfg.llm.thinking_budget is not None:
            try:
                kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_budget=cfg.llm.thinking_budget
                )
            except Exception as e:
                logger.debug(f"ThinkingConfig unsupported for {model}: {e}")
        return types.GenerateContentConfig(**kwargs)

    def _build_contents(
        self, user_message: str, context: Optional[dict] = None
    ) -> tuple[list[dict], str]:
        contents = list(self._history)
        contents.append({"role": "user", "parts": [{"text": user_message}]})

        prompt = self.system_prompt
        if context:
            lines = []
            slots = {k: v for k, v in (context.get("slots") or {}).items() if v}
            if slots:
                lines.append(
                    "Details already collected: "
                    + ", ".join(f"{k.replace('_', ' ')}={v}" for k, v in slots.items())
                )
            if context.get("active_intent"):
                lines.append(f"Caller is currently trying to: {context['active_intent']}")
            if lines:
                prompt += (
                    "\n\nCONVERSATION CONTEXT:\n"
                    + "\n".join(f"- {ln}" for ln in lines)
                    + "\nDo not ask again for details already collected."
                )
        return contents, prompt

    # ── generation ──────────────────────────────────────────
    def generate(
        self,
        message: str,
        system_prompt: Optional[str] = None,
        shape: bool = True,
        context: Optional[dict] = None,
    ) -> LLMResponse:
        """Generate a response. Never raises — returns a spoken fallback instead."""
        t0 = time.time()

        if not self.is_configured:
            logger.error("LLM called without GEMINI_API_KEY")
            return LLMResponse(_FALLBACK_RESPONSE, time.time() - t0, ok=False,
                               error="missing_api_key")

        try:
            self._ensure_client()
        except Exception as e:
            logger.error(f"LLM client init failed: {e}")
            return LLMResponse(_FALLBACK_RESPONSE, time.time() - t0, ok=False, error=str(e))

        contents, dynamic_prompt = self._build_contents(message, context)
        sys_prompt = system_prompt or dynamic_prompt

        response, last_error = self._request(contents, sys_prompt)

        elapsed = time.time() - t0

        if response is None:
            return LLMResponse(
                _FALLBACK_RESPONSE, elapsed, ok=False,
                error=str(last_error) if last_error else "no_response",
            )

        # Accessing .text raises when the candidate was safety-blocked or has
        # no parts, so it is guarded rather than trusted.
        try:
            raw_text = response.text or ""
        except (ValueError, AttributeError, IndexError):
            raw_text = ""

        if not raw_text.strip():
            finish = None
            try:
                finish = response.candidates[0].finish_reason
            except Exception:
                pass
            logger.warning(f"LLM returned no usable text (finish_reason={finish})")
            return LLMResponse(
                "Sorry, I didn't quite catch that. Could you say it another way?",
                elapsed, ok=False, error=f"empty_response:{finish}",
            )

        self._history.append({"role": "user", "parts": [{"text": message}]})
        self._history.append({"role": "model", "parts": [{"text": raw_text}]})
        self._trim_history()

        text = shape_for_speech(raw_text) if shape else raw_text
        logger.info(f"LLM ({elapsed:.2f}s): {message[:40]!r} -> {text[:60]!r}")
        return LLMResponse(text, elapsed, ok=True)

    # ── transport ───────────────────────────────────────────
    def _request(self, contents, sys_prompt: str, tools=None):
        """One answer from Gemini. Returns (response, error).

        If a model fails, or has not answered after `hedge_s`, the backup is
        asked as well and the first answer wins. Never takes longer than
        `timeout_s`: someone is waiting on the line.
        """
        if time.time() < _RESTING.get(_ALL, 0.0):
            return None, TimeoutError("LLM not answering; trying again shortly")

        backup = cfg.llm.backup_model or self.model_name
        main_resting = time.time() < _RESTING.get(self.model_name, 0.0)
        models = [backup if main_resting else self.model_name]
        models += [backup] * (cfg.llm.max_retries - 1)

        results: queue.Queue = queue.Queue()

        def call(model: str) -> None:
            try:
                config = self._build_config(sys_prompt, model)
                if tools:
                    from google.genai import types

                    config.tools = [types.Tool(function_declarations=[
                        types.FunctionDeclaration(**t) for t in tools])]
                answer = self._client.models.generate_content(
                    model=model, contents=contents, config=config)
                _RESTING.pop(_ALL, None)      # even a late answer shows it is back
                results.put((model, answer, None))
            except Exception as e:  # noqa: BLE001 - handed to the waiting thread
                results.put((model, None, e))

        # Daemon threads, because the SDK's own timeout does not bound a whole
        # request (26 s was seen with it set to 10) and can't be interrupted.
        deadline = time.time() + cfg.llm.timeout_s
        waiting, last_error = 0, None
        while True:
            if models:
                threading.Thread(target=call, args=(models.pop(0),), name="gemini-call",
                                 daemon=True).start()
                waiting += 1
            left = deadline - time.time()
            try:
                model, response, error = results.get(
                    timeout=max(0.01, min(left, cfg.llm.hedge_s) if models else left))
            except queue.Empty:
                if models and time.time() < deadline:
                    logger.warning("LLM slow; asking another model too")
                    continue
                last_error = last_error or TimeoutError(f"no reply within {cfg.llm.timeout_s:g}s")
                break
            waiting -= 1
            if error is None:
                if model != self.model_name and not main_resting:
                    _RESTING[self.model_name] = time.time() + _REST_S
                return response, None
            last_error = error
            logger.warning("LLM call to %s failed (%s)", model, type(error).__name__)
            if not _is_retryable(error):
                return None, error
            if models and models[0] == model:       # same model again: give it a moment
                delay = cfg.llm.retry_base_delay_s * random.uniform(1, 1.25)
                time.sleep(max(0.0, min(delay, deadline - time.time())))
            elif not models and not waiting:
                break
        _RESTING[_ALL] = time.time() + _REST_ALL_S
        logger.error("LLM gave no answer (%s): %s", type(last_error).__name__, last_error)
        return None, last_error

    def warm_up(self) -> None:
        """Open the connection to each model before the first caller needs it.

        The first request of a process can take several seconds. Never raises.
        """
        if not self.is_configured:
            return
        for model in filter(None, (self.model_name, cfg.llm.backup_model)):
            try:
                self._ensure_client()
                self._client.models.generate_content(
                    model=model, contents="Hi", config=self._build_config("Reply with one word.", model))
                logger.info("LLM warm-up: %s ok", model)
            except Exception as e:  # noqa: BLE001 - a turn will report it if it matters
                logger.warning("LLM warm-up: %s failed (%s)", model, type(e).__name__)

    def step(self, system_prompt: str, contents: list, tools: Optional[list] = None) -> "StepResult":
        """One model step with optional function calling. Never raises.

        `contents` is the whole conversation so far (dicts or SDK Content
        objects). The result has either text or tool calls.
        """
        t0 = time.time()
        if not self.is_configured:
            return StepResult(ok=False, error="missing_api_key")
        try:
            self._ensure_client()
        except Exception as e:
            return StepResult(ok=False, error=str(e))
        response, err = self._request(contents, system_prompt, tools)
        if response is None:
            return StepResult(ok=False, error=str(err) if err else "no_response",
                              elapsed=time.time() - t0)
        try:
            content = response.candidates[0].content
            parts = content.parts or []
            text = "".join(p.text for p in parts if getattr(p, "text", None)
                           and not getattr(p, "thought", False))
            calls = [(p.function_call.name, dict(p.function_call.args or {}))
                     for p in parts if getattr(p, "function_call", None)]
        except Exception as e:  # blocked / empty candidate
            return StepResult(ok=False, error=f"empty_response:{e}", elapsed=time.time() - t0)
        return StepResult(text=text, calls=calls, raw=content, elapsed=time.time() - t0)

    # ── history ─────────────────────────────────────────────
    def _trim_history(self) -> None:
        if len(self._history) > MAX_HISTORY_MESSAGES:
            self._history = self._history[-MAX_HISTORY_MESSAGES:]

    def clear_history(self) -> None:
        self._history.clear()
        logger.debug("Conversation history cleared")

    @property
    def history_length(self) -> int:
        return len(self._history)

