"""
LLMAgent — Gemini runs the conversation for profiles with mode "llm".

Same public shape as Agent (greet / handle_turn / reset -> TurnResult).

The model can only *propose* a booking or cancellation through tools. The
write happens in code, on the NEXT turn, and only after the caller says yes —
so nothing is saved without a yes, and "booked" is only said after the
database write succeeded.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from datetime import datetime
from typing import Optional

from config import cfg
from core.guardrails import apply_guardrails
from core.llm import LLM, build_system_prompt
from core.nlu.dst import _EMERGENCY_RE, _NO_RE, _YES_RE
from core.nlu.entities import entity_store
from core.nlu.slots import _extract_date, _extract_time
from core.nlu.validation import validate_date, validate_time
from core.response_templates import get_goodbye, get_greeting, say_date_phrase, say_ref, say_time
from core.agent import FALLBACK_TEXT, TurnResult, _ms
from storage import db as storage

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 3
MAX_HISTORY_TURNS = 8
OFFLINE_TEXT = "I can't look that up right now; please try again in a moment."
OFFLINE_BOOKING_TEXT = ("I can't take bookings right now because my system is offline. "
                        "Please try again in a moment.")
SORRY_NOT_SAVED = "Sorry, I couldn't save that right now. Please try again in a moment."

# A confirmation may be longer than a bare "yes" ("yes go ahead", "ok book it"),
# as long as it does not also hedge or ask for a change.
_YES_START_RE = re.compile(
    r"^(yes|yeah|yep|yup|sure|ok|okay|correct|right|that'?s right|confirm|confirmed|"
    r"sounds good|go ahead|please do|do it|perfect|great|that works|book it|"
    r"absolutely|of course)\b", re.IGNORECASE)
_HEDGE_RE = re.compile(
    r"\b(no|not|but|change|wait|actually|instead|wrong|different|cancel)\b", re.IGNORECASE)


def _is_yes(text: str) -> bool:
    return bool(_YES_RE.match(text) or (_YES_START_RE.match(text) and not _HEDGE_RE.search(text)))


_GOODBYE_RE = re.compile(
    r"^(bye|goodbye|good bye|see you|that'?s all|that is all|nothing else|"
    r"no,? that'?s all)\b", re.IGNORECASE)
_BOOKING_WORDS_RE = re.compile(
    r"\b(book|booking|reserve|reservation|cancel|appointment|visit|slot)\b", re.IGNORECASE)
_STOPWORDS = frozenset(
    "a an the is are do does did you your we our i me my can could would will to of for "
    "in on at and or it this that what when where how which who there any have has be "
    "with about please tell".split())

TOOLS = [
    {"name": "propose_booking",
     "description": "Propose a booking once you have every detail. Nothing is saved until "
                    "the caller confirms; ask them to confirm after calling this.",
     "parameters": {"type": "OBJECT", "properties": {
         "item": {"type": "STRING", "description": "What is being booked, from the catalogue"},
         "date": {"type": "STRING", "description": "YYYY-MM-DD (or words like 'tomorrow')"},
         "time": {"type": "STRING", "description": "HH:MM, 24-hour (optional if the business has a default)"},
         "name": {"type": "STRING", "description": "The caller's full name"},
         "phone": {"type": "STRING", "description": "Contact number, if given"},
         "nights": {"type": "INTEGER", "description": "Number of nights (hotel)"},
         "guests": {"type": "INTEGER", "description": "Number of guests (hotel)"},
         "notes": {"type": "STRING", "description": "Any other detail, short text"}},
         "required": ["item", "date", "name"]}},
    {"name": "cancel_booking",
     "description": "Propose cancelling a booking, by reference or by the caller's name. "
                    "Nothing is cancelled until the caller confirms.",
     "parameters": {"type": "OBJECT", "properties": {
         "name": {"type": "STRING"}, "ref": {"type": "STRING", "description": "e.g. R-4821"}}}},
    {"name": "find_bookings",
     "description": "Look up a caller's active bookings by name. Read-only.",
     "parameters": {"type": "OBJECT", "properties": {"name": {"type": "STRING"}},
                    "required": ["name"]}},
]


def _norm_date(value) -> Optional[str]:
    s = str(value or "").strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    found = _extract_date(s)
    return found[0] if found else None


def _norm_time(value) -> Optional[str]:
    s = str(value or "").strip()
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", s)
    if m:
        return f"{int(m.group(1)):02d}:{m.group(2)}"
    found = _extract_time(s)
    return found[0] if found else None


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in _STOPWORDS}


def faq_fallback(profile, text: str) -> Optional[str]:
    """Best FAQ answer by word overlap, or None if nothing is close enough."""
    user = _words(text)
    best, best_score = None, 0.0
    for faq in profile.faqs:
        q = _words(faq["q"])
        if not q:
            continue
        overlap = len(user & q)
        score = overlap / len(q)
        if overlap >= 1 and score >= 0.5 and score > best_score:
            best, best_score = faq["a"], score
    return best


class LLMAgent:
    def __init__(self, profile, db=None, llm=None) -> None:
        self.profile = profile
        self.db = db if db is not None else storage.connect(":memory:")
        self.llm = llm if llm is not None else LLM()
        self.profile_id = profile.id
        self.session_id = uuid.uuid4().hex
        self._turns: list[list] = []      # per-turn Gemini contents
        self.pending: Optional[dict] = None
        self._last_response = ""

    # ── public API ──────────────────────────────────────────
    def greet(self) -> str:
        greeting = get_greeting()
        self._last_response = greeting
        self._log("agent", greeting)
        return greeting

    def reset(self) -> None:
        self._turns.clear()
        self.pending = None
        self._last_response = ""
        self.session_id = uuid.uuid4().hex

    def handle_turn(self, text: str) -> TurnResult:
        t0 = time.time()
        self._log("user", text)
        try:
            result = self._handle(text, t0)
        except Exception as e:  # noqa: BLE001 - one bad turn must not end the call
            logger.exception("Turn failed: %s", e)
            result = TurnResult(text=FALLBACK_TEXT, debug=self._debug(
                t0, error=f"{type(e).__name__}: {e}"))
        self._log("agent", result.text, result.debug)
        if result.end_conversation:
            self.reset()
        return result

    # ── turn logic ──────────────────────────────────────────
    def _handle(self, text: str, t0: float) -> TurnResult:
        if _EMERGENCY_RE.search(text):
            return self._reply(t0, "This sounds like an emergency. Please hang up and dial "
                                    "112, or 108 for an ambulance, right now.",
                               route="escalate", end=True)

        confirmed = self._resolve_pending(text, t0)
        if confirmed is not None:
            return confirmed

        if _GOODBYE_RE.match(text.strip()):
            return self._reply(t0, get_goodbye(), route="direct", end=True)

        tool_calls: list[str] = []
        llm_ms, error = 0, None
        turn = [{"role": "user", "parts": [{"text": text}]}]
        reply = ""
        for _ in range(MAX_TOOL_ROUNDS + 1):
            t1 = time.time()
            step = self.llm.step(self._system_prompt(), self._contents(turn), TOOLS)
            llm_ms += _ms(t1)
            if not step.ok:
                error = step.error
                logger.warning("LLM unavailable: %s", error)
                return self._offline(t0, text, error, tool_calls, llm_ms)
            turn.append(step.raw or self._model_content(step))
            if not step.calls:
                reply = step.text
                break
            responses = []
            for name, args in step.calls:
                tool_calls.append(name)
                responses.append({"function_response": {
                    "name": name, "response": self._run_tool(name, args)}})
            turn.append({"role": "user", "parts": responses})
        else:
            reply = ""

        if self.pending:
            if not reply.strip():
                reply = self.pending["readback"]
            if "?" not in reply:
                reply = f"{reply.rstrip()} {self.pending['question']}"
        elif not reply.strip():
            reply = "Sorry, I didn't quite catch that. Could you say it another way?"

        self._turns.append(turn)
        self._turns = self._turns[-MAX_HISTORY_TURNS:]
        return self._reply(t0, reply, route="llm", tool_calls=tool_calls, llm_ms=llm_ms)

    def _resolve_pending(self, text: str, t0: float) -> Optional[TurnResult]:
        """Yes/no to a proposed action, handled in code before Gemini sees it."""
        if not self.pending:
            return None
        pending, self.pending = self.pending, None
        answer = text.strip().replace(",", "")
        if _is_yes(answer):
            reply, ref, error = self._commit(pending)
            self._remember(text, reply)
            return self._reply(t0, reply, route="direct", ref=ref, error=error,
                               action=pending["kind"])
        if _NO_RE.match(answer):
            reply = "No problem — what would you like to change?"
            self._remember(text, reply)
            return self._reply(t0, reply, route="direct")
        return None  # anything else: pending cleared, handle the turn normally

    def _commit(self, pending: dict):
        try:
            if pending["kind"] == "book":
                a = pending["args"]
                b = storage.create_booking(
                    self.db, self.profile_id, a["name"], a["item"], a["date"], a["time"],
                    phone=a.get("phone"), notes=a.get("notes"))
                return (f"Done. Your reference is {say_ref(b['ref'])}. "
                        "Is there anything else I can help with?", b["ref"], None)
            b = storage.cancel_booking(self.db, self.profile_id, ref=pending["ref"])
            if not b:
                return ("I couldn't find that booking any more. Anything else I can "
                        "help with?", None, None)
            return ("That's cancelled. Is there anything else I can help with?", b["ref"], None)
        except storage.SlotTakenError:
            return ("Sorry, that was just taken, so I haven't booked it. "
                    "Would you like a different time?", None, None)
        except Exception as e:  # noqa: BLE001 - never say "done" on a failed write
            logger.error("Booking write failed: %s", e)
            return SORRY_NOT_SAVED, None, f"{type(e).__name__}: {e}"

    # ── tools ───────────────────────────────────────────────
    def _run_tool(self, name: str, args: dict) -> dict:
        try:
            if name == "propose_booking":
                return self._propose_booking(args)
            if name == "cancel_booking":
                return self._propose_cancel(args)
            if name == "find_bookings":
                found = storage.find_bookings(self.db, self.profile_id,
                                              name=args.get("name"), status="active")
                return {"ok": True, "bookings": [
                    {k: b[k] for k in ("ref", "item", "date", "time")} for b in found]}
            return {"ok": False, "error": f"unknown tool {name}"}
        except Exception as e:  # noqa: BLE001
            logger.error("Tool %s failed: %s", name, e)
            return {"ok": False, "error": "the booking system is not available right now"}

    def _propose_booking(self, args: dict) -> dict:
        p = self.profile
        item_type = p.booking.get("item_type", "service")
        problems = []

        item = str(args.get("item") or "").strip()
        options = entity_store.items(item_type)
        if options:
            match = entity_store.resolve(item_type, item)
            if match:
                item = match["canonical_name"]
            else:
                problems.append(f"'{item}' is not available. Options: "
                                + ", ".join(o["name"] for o in options))
        elif not item:
            problems.append("item is missing")

        date = _norm_date(args.get("date"))
        if not date:
            problems.append("the date was not understood")
        else:
            problems += [x.message for x in validate_date(date)]
        time_ = _norm_time(args.get("time") or p.booking.get("default_time"))
        if not time_:
            problems.append("the time was not understood")
        else:
            problems += [x.message for x in validate_time(time_)]

        if item and date and time_ and not problems and storage.slot_taken(
                self.db, self.profile_id, item, date, time_):
            problems.append(f"{item} is already booked on {date} at {time_}; offer another time")

        name = str(args.get("name") or "").strip()
        if not name:
            problems.append("the caller's name is missing")
        notes = {k: args[k] for k in ("nights", "guests", "notes") if args.get(k)}
        for field_ in p.booking.get("fields", []):
            if field_ in ("nights", "guests") and not notes.get(field_):
                problems.append(f"{field_} is missing")
        if problems:
            self.pending = None
            return {"ok": False, "problems": problems}

        label = p.booking.get("label", "booking")
        extras = ", ".join(f"{n} {k}" if k in ("nights", "guests") else str(n)
                           for k, n in notes.items())
        readback = (f"Just to confirm — {item} {say_date_phrase(date)} at {say_time(time_)} "
                    f"for {name}{', ' + extras if extras else ''}.")
        question = f"Shall I book that {label}?"
        self.pending = {"kind": "book", "readback": f"{readback} {question}",
                        "question": question,
                        "args": {"item": item, "date": date, "time": time_, "name": name,
                                 "phone": args.get("phone") or None, "notes": notes or None}}
        return {"ok": True, "saved": False, "confirm_with_caller": self.pending["readback"]}

    def _propose_cancel(self, args: dict) -> dict:
        ref, name = args.get("ref"), args.get("name")
        if ref:
            b = storage.get_booking(self.db, self.profile_id, str(ref))
            b = b if b and b["status"] == "active" else None
        else:
            found = storage.find_bookings(self.db, self.profile_id, name=name, status="active")
            b = found[0] if found else None
        if not b:
            self.pending = None
            return {"ok": False, "error": "no active booking found"}
        question = "Is that right?"
        readback = (f"Just to confirm, you'd like me to cancel {b['item']} "
                    f"{say_date_phrase(b['date'])} at {say_time(b['time'])} for {b['name']}.")
        self.pending = {"kind": "cancel", "ref": b["ref"], "question": question,
                        "readback": f"{readback} {question}"}
        return {"ok": True, "cancelled": False, "confirm_with_caller": self.pending["readback"]}

    # ── helpers ─────────────────────────────────────────────
    def _system_prompt(self) -> str:
        today = datetime.now().date()
        fields = ", ".join(self.profile.booking.get("fields", []))
        return build_system_prompt() + f"""
TODAY is {today.strftime('%A')} {today.isoformat()}.

BOOKING RULES:
- To book you need: {fields}. Ask for missing details one at a time.
- Use propose_booking once you have them, cancel_booking to cancel, and
  find_bookings to look up bookings. These only PROPOSE; the caller must say yes.
- After a proposal, read the details back and ask the caller to confirm.
- NEVER say something is booked or cancelled yourself; the system confirms
  it after the caller says yes.
- If a tool returns problems, tell the caller and ask for a fix.
"""

    def _contents(self, current_turn: list) -> list:
        past = [c for turn in self._turns for c in turn]
        return past + current_turn

    @staticmethod
    def _model_content(step) -> dict:
        parts = [{"text": step.text}] if step.text else []
        parts += [{"function_call": {"name": n, "args": a}} for n, a in step.calls]
        return {"role": "model", "parts": parts}

    def _remember(self, user_text: str, reply: str) -> None:
        self._turns.append([{"role": "user", "parts": [{"text": user_text}]},
                            {"role": "model", "parts": [{"text": reply}]}])
        self._turns = self._turns[-MAX_HISTORY_TURNS:]

    def _offline(self, t0, text, error, tool_calls, llm_ms) -> TurnResult:
        if _BOOKING_WORDS_RE.search(text):
            reply = OFFLINE_BOOKING_TEXT
        else:
            reply = faq_fallback(self.profile, text) or OFFLINE_TEXT
        return self._reply(t0, reply, route="llm", error=error, tool_calls=tool_calls,
                           llm_ms=llm_ms)

    def _debug(self, t0, route="llm", error=None, tool_calls=None, llm_ms=0,
               ref=None, action=None) -> dict:
        d = {
            "intent": "llm", "confidence": None,
            "state": "confirming" if self.pending else "chatting",
            "route": route,
            "slots": (self.pending or {}).get("args") or {},
            "missing_slots": [],
            "action": action,
            "tool_calls": tool_calls or [],
            "pending": (self.pending or {}).get("kind"),
            "error": error,
            "timings_ms": {"nlu": 0, "llm": llm_ms, "total": _ms(t0)},
        }
        if ref:
            d["booking_ref"] = ref
        return d

    def _reply(self, t0, text, route="llm", end=False, **debug) -> TurnResult:
        guard = apply_guardrails(text)
        self._last_response = guard.text
        return TurnResult(text=guard.text, end_conversation=end,
                          debug=self._debug(t0, route=route, **debug))

    def _log(self, role, text, debug=None) -> None:
        try:
            storage.add_message(self.db, self.session_id, self.profile_id, role, text, debug)
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not save message: %s", e)


def make_agent(profile, db, joint_nlu=None, llm=None):
    """Pick the right agent for the profile's mode."""
    from core.agent import Agent

    if profile.mode == "llm":
        return LLMAgent(profile, db=db, llm=llm)
    return Agent(joint_nlu, llm=llm, db=db)
