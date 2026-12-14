"""
Agent — one conversation turn, shared by text mode, voice mode and the server.

  text → NLU → DST → Router → [LLM] → Guardrails → TurnResult

No audio in here. `handle_turn` never raises.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from core.actions import run_action
from core.guardrails import apply_guardrails
from core.llm import LLM
from core.nlu.dst import DialogueStateTracker
from core.nlu.logger import nlu_logger
from core.response_templates import get_greeting
from core.router import route
from storage import db as storage

logger = logging.getLogger(__name__)

FALLBACK_TEXT = "Sorry, something went wrong on my side. Could you say that again?"


@dataclass
class TurnResult:
    text: str                                # final reply, after guardrails
    filler: Optional[str] = None             # spoken while the LLM runs
    end_conversation: bool = False
    debug: dict = field(default_factory=dict)


class Agent:
    def __init__(self, joint_nlu, llm: Optional[LLM] = None, db=None) -> None:
        from core.profile import active

        self.joint_nlu = joint_nlu
        self.llm = llm if llm is not None else LLM()
        self.db = db if db is not None else storage.connect(":memory:")
        self.profile_id = active().id
        self.dst = DialogueStateTracker()
        self.session_id = uuid.uuid4().hex
        self._last_response = ""

    def greet(self) -> str:
        greeting = get_greeting()
        self._last_response = greeting
        self._log("agent", greeting)
        return greeting

    def reset(self) -> None:
        """Start a new call."""
        self.dst.reset()
        self.llm.clear_history()
        self._last_response = ""
        self.session_id = uuid.uuid4().hex

    def _log(self, role: str, text: str, debug: Optional[dict] = None) -> None:
        try:
            storage.add_message(self.db, self.session_id, self.profile_id, role, text, debug)
        except Exception as e:  # noqa: BLE001 - history must never break a turn
            logger.warning("Could not save message: %s", e)

    def handle_turn(self, text: str) -> TurnResult:
        t0 = time.time()
        self._log("user", text)
        try:
            result = self._handle(text, t0)
        except Exception as e:  # noqa: BLE001 - one bad turn must not end the call
            logger.exception("Turn failed: %s", e)
            result = TurnResult(
                text=FALLBACK_TEXT,
                debug={"error": f"{type(e).__name__}: {e}",
                       "timings_ms": {"total": _ms(t0)}},
            )
        self._log("agent", result.text, result.debug)
        if result.end_conversation:
            logger.info("Conversation ended — resetting for the next call")
            self.reset()
        return result

    def _handle(self, text: str, t0: float) -> TurnResult:
        nlu = self.dst.process_turn(
            text,
            system_context=self._last_response,
            joint_nlu_engine=self.joint_nlu,
        )
        result = self.respond(text, nlu, t0, nlu_ms=_ms(t0))
        nlu_logger.log_turn({
            **nlu,
            "text": text,
            "route": result.debug["route"],
            "response": result.text,
            "latency_s": round(result.debug["timings_ms"]["total"] / 1000, 3),
        })
        return result

    def respond(self, text: str, nlu: dict, t0: float, nlu_ms: int = 0,
                use_llm: bool = True) -> TurnResult:
        """Answer a turn the DST has already processed.

        `use_llm=False` answers open questions from the profile's FAQs only
        (the hybrid agent uses this when the LLM is unreachable).
        """
        routing = route(nlu, last_response=self._last_response)

        llm_ms = 0
        error = None
        if routing.needs_llm and not use_llm:
            from core.llm_agent import OFFLINE_TEXT, faq_fallback
            from core.profile import active

            response = faq_fallback(active(), text) or OFFLINE_TEXT
        elif routing.needs_llm:
            t1 = time.time()
            llm_result = self.llm.generate(
                text,
                context={"slots": nlu["slots"],
                         "active_intent": nlu.get("_active_intent")},
            )
            llm_ms = _ms(t1)
            response = llm_result.text
            if not llm_result.ok:
                error = llm_result.error
                logger.warning("LLM degraded: %s", error)
                from core.llm_agent import faq_fallback
                from core.profile import active

                response = faq_fallback(active(), text) or response
        else:
            response = routing.response

        # Commit the action exactly once. The reply is built from the real
        # database result, so "booked" is only said when the write succeeded.
        booking_ref = None
        if routing.execute_action:
            outcome = run_action(self.db, self.profile_id, routing.execute_action,
                                 nlu["slots"])
            response, booking_ref = outcome.text, outcome.booking_ref
            error = outcome.error or error
            if outcome.slot_taken:
                self.dst.reopen_for_time()
            else:
                self.dst.mark_action_complete(routing.execute_action)

        # Remember what we asked for, so a bare answer can be resolved next turn
        if routing.path.value == "clarify":
            next_slot = routing.metadata.get("missing_slot")
            if next_slot:
                self.dst.set_expectation(next_slot, response)

        guard = apply_guardrails(response, nlu["slots"])
        final = guard.text
        self._last_response = final
        total_ms = _ms(t0)

        debug = {
            "intent": nlu.get("intent"),
            "confidence": nlu.get("confidence"),
            "state": self.dst.state.value,
            "route": routing.path.value,
            "slots": nlu.get("slots"),
            "missing_slots": nlu.get("missing_slots"),
            "action": routing.execute_action,
            "error": error,
            "timings_ms": {"nlu": nlu_ms, "llm": llm_ms, "total": total_ms},
        }
        if booking_ref:
            debug["booking_ref"] = booking_ref
        if guard.warnings:
            debug["guardrail_warnings"] = list(guard.warnings)
        return TurnResult(
            text=final,
            filler=routing.filler if routing.needs_llm else None,
            end_conversation=routing.end_conversation,
            debug=debug,
        )


def _ms(t0: float) -> int:
    return int((time.time() - t0) * 1000)
