"""
HybridAgent — our fine-tuned model understands, the LLM decides, code commits.

  text → joint DeBERTa (intent + slots) → DST (collected / missing / problems)
       → Gemini (all of that + dialogue history + business facts + tools)
       → code checks → reply, or a database write after the caller says yes

The NLU result is strong evidence, not an order: the LLM reads it next to the
caller's words and may disagree. If the LLM is unreachable, the turn is
answered by the trained model and the state machine alone (`Agent`), so the
call carries on.
"""

from __future__ import annotations

import logging
from typing import Optional

from core.agent import Agent, TurnResult, _ms
from core.llm_agent import LLMAgent
from core.nlu.dst import REQUIRED_SLOTS, State
from core.nlu.logger import nlu_logger

logger = logging.getLogger(__name__)

# Tool argument -> DST slot.
_ARG_TO_SLOT = {"item": "service_type", "date": "date", "time": "time",
                "name": "patient_name", "phone": "phone"}
_KIND_TO_INTENT = {"book": "book_appointment", "cancel": "cancel_appointment",
                   "update": "reschedule_appointment"}
# Who is calling stays true for the next request; what they booked does not.
_KEEP_AFTER_ACTION = ("patient_name", "phone")


class _Predicted:
    """Hands the DST a prediction that was already made for this turn."""

    def __init__(self, prediction: dict) -> None:
        self._prediction = prediction

    def predict(self, context: str, utterance: str) -> dict:
        return self._prediction


class HybridAgent(LLMAgent):
    def __init__(self, profile, joint_nlu, db=None, llm=None) -> None:
        super().__init__(profile, db=db, llm=llm)
        self.joint_nlu = joint_nlu
        # The trained-model-only agent: shares our DST and answers when the LLM can't.
        self.classic = Agent(joint_nlu, llm=self.llm, db=self.db)
        self.dst = self.classic.dst
        self._pred: Optional[dict] = None
        self._nlu: Optional[dict] = None
        self._nlu_ms = 0
        self._done_slots: Optional[dict] = None    # what this turn saved, for display
        # True when the last reply was the state machine's own read-back.
        self._classic_confirming = False

    def reset(self) -> None:
        super().reset()
        self.classic.dst.reset()
        self._pred = self._nlu = None
        self._classic_confirming = False

    # ── turn logic ──────────────────────────────────────────
    def _handle(self, text: str, t0: float) -> TurnResult:
        self._understand(text)
        self._nlu_ms = _ms(t0)
        if self._classic_confirming and self.dst.state == State.EXECUTING:
            # They said yes to a read-back made while the LLM was away.
            result = self._classic_turn(text, t0, error=None)
        else:
            result = super()._handle(text, t0)
        if result.debug.get("route") != "fallback":
            self._settle()
            result.debug.update(self._brain_debug())
        self._log_turn(text, result)
        return result

    def _understand(self, text: str) -> None:
        """Run the trained model once and update the dialogue state with it."""
        self._pred = self._nlu = self._done_slots = None
        try:
            self._pred = self.joint_nlu.predict(self._last_response, text)
            self._nlu = self.dst.process_turn(
                text, system_context=self._last_response,
                joint_nlu_engine=_Predicted(self._with_lookups(self._pred, text)))
        except Exception as e:  # noqa: BLE001 - the LLM can still answer without hints
            logger.exception("NLU failed this turn: %s", e)

    def _with_lookups(self, pred: dict, text: str) -> dict:
        """Fill what the tagger missed from the catalogue and date/time rules.

        Only for details we don't have yet, so it can never undo a correction.
        `pred` itself is left alone: the UI shows what the model really said.
        """
        slots = dict(pred["slots"])
        for name in ("service_type", "date", "time"):
            if name not in slots and not self.dst.slots.get(name):
                found = self.dst._recover_slot_from_text(name, text)
                if found:
                    slots[name] = found
        return {**pred, "slots": slots}

    def _settle(self) -> None:
        """Make the DST agree with what was really said and done this turn."""
        if self.pending:
            self._sync_from_pending()
        elif self.dst.state in (State.CONFIRMING, State.EXECUTING):
            # Nothing was read back to the caller, so a later "yes" must not
            # count as a confirmation.
            self.dst.state = State.COLLECTING
        self._classic_confirming = False

    def _sync_from_pending(self) -> None:
        """The LLM's checked proposal is the best knowledge we have: adopt it."""
        self.dst.intent = _KIND_TO_INTENT[self.pending["kind"]]
        args = self.pending.get("args", {})
        for arg, slot in _ARG_TO_SLOT.items():
            if args.get(arg):
                self.dst.slots[slot] = {"value": args[arg], "confidence": 1.0}
        doctor = (args.get("notes") or {}).get("doctor")
        if doctor:
            self.dst.slots["doctor_name"] = {"value": doctor, "confidence": 1.0}
        self.dst.completed_action = None
        self.dst.declined_confirmation = False
        self.dst.state = State.CONFIRMING

    def _commit(self, pending: dict):
        reply, ref, error = super()._commit(pending)
        if ref:
            self._done_slots = dict(self.dst.slots)
            self.dst.slots = {k: v for k, v in self.dst.slots.items() if k in _KEEP_AFTER_ACTION}
            self.dst.mark_action_complete(_KIND_TO_INTENT[pending["kind"]])
        elif pending["kind"] == "book" and not error:
            self.dst.reopen_for_time()
        return reply, ref, error

    # ── what the LLM is told ────────────────────────────────
    def _system_prompt(self) -> str:
        return super()._system_prompt() + self._brain_block()

    def _brain_block(self) -> str:
        if not (self._pred and self._nlu):
            return ""
        intent = self._pred.get("raw_nlu_intent") or self._pred.get("intent") or "unknown"
        heard = ", ".join(
            f"{k}={v.get('raw_text') or v['value']} ({v.get('confidence', 1.0):.0%})"
            for k, v in self._pred["slots"].items()) or "none"
        n = self._nlu
        collected = ", ".join(f"{k}={v}" for k, v in n["slots"].items() if v) or "nothing yet"
        task = n["_active_intent"] if n["_active_intent"] in REQUIRED_SLOTS else None
        lines = [
            "", "ANALYSIS OF THE CALLER'S LAST MESSAGE (from our trained intent and slot model):",
            f"- Intent: {intent} ({self._pred['intent_confidence']:.0%} confident). "
            "'slot_answer' means they answered your question.",
            f"- Details heard in this message: {heard}",
            "DIALOGUE STATE:",
            f"- Current task: {task or 'none'}",
            f"- Collected so far: {collected}",
            f"- Still missing: {', '.join(n['missing_slots']) or 'nothing'}",
        ]
        if n.get("repair_message"):
            lines.append(f"- Problem with what they gave: {n['repair_message']}")
        lines += [
            "Use this to decide what to do or ask next. It is usually right, but if it clearly "
            "contradicts what the caller said or the conversation so far, trust the conversation.",
            ""]
        return "\n".join(lines)

    # ── LLM unreachable ─────────────────────────────────────
    def _offline(self, t0, text, error, tool_calls, llm_ms) -> TurnResult:
        if self._nlu is None:
            return super()._offline(t0, text, error, tool_calls, llm_ms)
        return self._classic_turn(text, t0, error=error, llm_ms=llm_ms)

    def _classic_turn(self, text, t0, error, llm_ms=0) -> TurnResult:
        self.pending = self._held = None
        self.classic._last_response = self._last_response
        result = self.classic.respond(text, self._nlu, t0, nlu_ms=self._nlu_ms, use_llm=False)
        d = result.debug
        self._classic_confirming = d.get("state") == State.CONFIRMING.value
        self._saved = self._saved or bool(d.get("booking_ref"))
        self._last_response = result.text
        self._remember(text, result.text)
        d.update(self._brain_debug())
        d["nlu_route"], d["route"] = d.get("route"), "fallback"
        d["error"] = error or d.get("error")
        d["timings_ms"]["llm"] = llm_ms
        return result

    # ── introspection (the "Turn details" panel, history, logs) ──
    def _brain_debug(self) -> dict:
        out = {"brain": "hybrid"}
        if self._pred:
            out["intent"] = self._pred.get("raw_nlu_intent") or self._pred.get("intent")
            out["confidence"] = self._pred.get("intent_confidence")
            out["nlu"] = {
                "intent": out["intent"], "confidence": out["confidence"], "ms": self._nlu_ms,
                "slots": [{"slot": k, "value": v["value"], "confidence": v.get("confidence", 1.0)}
                          for k, v in self._pred["slots"].items()]}
        out["state"] = self.dst.state.value
        out["task"] = self.dst.intent if self.dst.intent in REQUIRED_SLOTS else None
        out["slots"] = {k: v.get("value") if isinstance(v, dict) else v
                        for k, v in (self._done_slots or self.dst.slots).items()}
        out["missing_slots"] = [] if self.dst.state == State.DONE else self.dst.missing_slots
        return out

    def _debug(self, t0, **kw) -> dict:
        d = super()._debug(t0, **kw)
        if d["route"] == "llm":
            d["route"] = "hybrid"
        d["timings_ms"]["nlu"] = self._nlu_ms
        return d

    def _log_turn(self, text: str, result: TurnResult) -> None:
        if self._nlu is None:
            return
        d = result.debug
        nlu_logger.log_turn({**self._nlu, "text": text, "route": d.get("route"),
                             "response": result.text,
                             "latency_s": round(_seconds(d), 3)})


def _seconds(debug: dict) -> float:
    return (debug.get("timings_ms") or {}).get("total", 0) / 1000
