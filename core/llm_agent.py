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
from core.nlu.dst import _EMERGENCY_RE, _NO_RE, _QUESTION_RE, is_plain_yes
from core.nlu.entities import entity_store
from core.nlu.slots import _extract_date, _extract_time
from core.nlu.validation import validate_date, validate_doctor, validate_time
from core.response_templates import get_goodbye, get_greeting, say_date_phrase, say_ref, say_time
from core.agent import FALLBACK_TEXT, TurnResult, _ms
from storage import db as storage

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 3
MAX_HISTORY_TURNS = 8
TRANSFER_TEXT = "Of course. Let me put you through to a colleague. One moment, please."
OFFLINE_TEXT = "I can't look that up right now; please try again in a moment."
OFFLINE_BOOKING_TEXT = ("I can't take bookings right now because my system is offline. "
                        "Please try again in a moment.")
SORRY_NOT_SAVED = "Sorry, I couldn't save that right now. Please try again in a moment."

_GOODBYE_RE = re.compile(
    r"^(bye|goodbye|good bye|see you|that'?s all|that is all|nothing else|"
    r"no,? that'?s (all|it)|no,? nothing else)\b|\b(bye|goodbye)[.! ]*$", re.IGNORECASE)
_NO_THANKS_RE = re.compile(r"^(no|nope|nah)[, ]*(thanks|thank you|i'?m good)?[.! ]*$", re.IGNORECASE)
# Words that ask for something different; a turn with one is not a side question.
_CHANGE_RE = re.compile(
    r"\b(change|instead|actually|different|another|other|rather|make it|move|wrong|"
    r"cancel|(what|how) about)\b", re.IGNORECASE)
# The model saying an action is done. Only the database may say that.
_CLAIM_RE = re.compile(
    r"\b(you'?re (all |now )?(booked|set)|you are (now )?booked|"
    r"i('ve| have) (just |now |successfully )?(booked|cancel+ed|rescheduled|reserved|scheduled|moved)|"
    r"(has|have) been (booked|confirmed|cancel+ed|rescheduled|reserved|scheduled)|"
    r"(booking|appointment|reservation) is (now )?(booked|confirmed|cancel+ed|rescheduled))\b",
    re.IGNORECASE)
_CLAIM_NOTE = (
    "(System note, not the caller: nothing has been saved. Do not say it is. If you have every "
    "required detail, call the matching tool now; otherwise ask for the next missing one.)")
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
         "name": {"type": "STRING", "description": "Real name of the person it is for, as the "
                                                   "caller said it. Never a placeholder."},
         "phone": {"type": "STRING", "description": "Contact number, if given"},
         "doctor": {"type": "STRING", "description": "Preferred doctor (clinic), if given"},
         "nights": {"type": "INTEGER", "description": "Number of nights (hotel)"},
         "guests": {"type": "INTEGER", "description": "Number of guests (hotel)"},
         "notes": {"type": "STRING", "description": "Any other detail, short text"}},
         "required": ["item", "date", "name"]}},
    {"name": "cancel_booking",
     "description": "Propose cancelling a booking, by reference or by the caller's name. "
                    "Nothing is cancelled until the caller confirms.",
     "parameters": {"type": "OBJECT", "properties": {
         "name": {"type": "STRING"}, "ref": {"type": "STRING", "description": "e.g. R-4821"}}}},
    {"name": "reschedule_booking",
     "description": "Propose changing a SAVED booking (date, time, item or doctor). Nothing "
                    "changes until the caller confirms. To change a booking that is not saved "
                    "yet, call propose_booking again instead.",
     "parameters": {"type": "OBJECT", "properties": {
         "name": {"type": "STRING", "description": "Name on the booking"},
         "ref": {"type": "STRING", "description": "e.g. R-4821"},
         "date": {"type": "STRING", "description": "New date, YYYY-MM-DD"},
         "time": {"type": "STRING", "description": "New time, HH:MM 24-hour"},
         "item": {"type": "STRING", "description": "New item from the catalogue"},
         "doctor": {"type": "STRING", "description": "New doctor (clinic)"}}}},
    {"name": "transfer_to_human",
     "description": "Hand the call to a colleague. Only when the caller clearly asks for a real "
                    "person or is making a serious complaint; never for an ordinary question.",
     "parameters": {"type": "OBJECT", "properties": {"reason": {"type": "STRING"}}}},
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


# Models sometimes fill a required name with a label instead of asking for it.
_PLACEHOLDER_NAME_RE = re.compile(
    r"^(the |a )?(caller|customer|patient|guest|user|client|visitor|unknown|unnamed|anonymous|"
    r"n/?a|none|null|name|full name|not (given|provided|known))\b", re.IGNORECASE)


def _is_past(date: str, time_: str) -> bool:
    return f"{date} {time_}" < f"{datetime.now():%Y-%m-%d %H:%M}"


def _norm_ref(value) -> str:
    """'R 4 8 2 1', 'r4821', '4821' -> 'R-4821'."""
    digits = re.sub(r"\D", "", str(value or ""))
    return f"R-{digits}" if len(digits) == 4 else str(value or "").strip()


def _drop_last_question(text: str) -> str:
    """Remove a trailing question, so ours is the only one left to answer."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(parts) > 1 and parts[-1].endswith("?"):
        parts.pop()
    return " ".join(parts)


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
        self._held: Optional[dict] = None     # proposal the caller has not answered yet
        self._transfer = False
        self._saved = False                   # has anything been saved in this call?
        self._last_response = ""

    # ── public API ──────────────────────────────────────────
    def greet(self) -> str:
        greeting = get_greeting()
        self._last_response = greeting
        self._log("agent", greeting)
        return greeting

    def reset(self) -> None:
        self._turns.clear()
        self.pending = self._held = None
        self._transfer = self._saved = False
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

        said = text.strip()
        if _GOODBYE_RE.search(said) or (
                _NO_THANKS_RE.match(said) and "anything else" in self._last_response.lower()):
            return self._reply(t0, get_goodbye(), route="direct", end=True)
        return self._converse(text, t0)

    def _converse(self, text: str, t0: float) -> TurnResult:
        """Let the model decide what to say, using tools to propose changes."""
        self._transfer = False
        tool_calls: list[str] = []
        llm_ms = 0
        turn = [{"role": "user", "parts": [{"text": text}]}]
        reply, nudge = "", []
        for _ in range(MAX_TOOL_ROUNDS + 1):
            t1 = time.time()
            step = self.llm.step(self._system_prompt(), self._contents(turn) + nudge, TOOLS)
            llm_ms += _ms(t1)
            if not step.ok:
                logger.warning("LLM unavailable: %s", step.error)
                return self._offline(t0, text, step.error, tool_calls, llm_ms)
            if not step.calls:
                reply = step.text
                if self._is_false_claim(reply, tool_calls):
                    if not nudge:
                        nudge = [self._model_content(step),
                                 {"role": "user", "parts": [{"text": _CLAIM_NOTE}]}]
                        continue
                    reply = ("I haven't saved anything yet. Could you tell me what you'd "
                             "like to book, and for when?")
                    step.raw = None
                turn.append({"role": "model", "parts": [{"text": reply}]}
                            if step.raw is None else step.raw)
                break
            nudge = []
            turn.append(step.raw or self._model_content(step))
            responses = []
            for name, args in step.calls:
                tool_calls.append(name)
                responses.append({"function_response": {
                    "name": name, "response": self._run_tool(name, args)}})
            turn.append({"role": "user", "parts": responses})
            # A proposal is read back by code: exact details, and no second
            # model call to wait for.
            if self.pending or self._transfer:
                reply = (f"{_drop_last_question(step.text)} {self.pending['readback']}".strip()
                         if self.pending else TRANSFER_TEXT)
                turn.append({"role": "model", "parts": [{"text": reply}]})
                break

        if not self.pending and self._held and not tool_calls and self._is_side_question(text):
            # "Do you have parking?" in the middle of a confirmation: answer it,
            # then repeat the full read-back so the next "yes" is unambiguous.
            self.pending = self._held
            reply = f"{_drop_last_question(reply)} {self.pending['readback']}".strip()
        self._held = None
        if not reply.strip():
            reply = "Sorry, I didn't quite catch that. Could you say it another way?"

        self._turns.append(turn)
        self._turns = self._turns[-MAX_HISTORY_TURNS:]
        return self._reply(t0, reply, route="llm", end=self._transfer,
                           tool_calls=tool_calls, llm_ms=llm_ms)

    def _is_false_claim(self, reply: str, tool_calls: list) -> bool:
        return (not self._saved and "find_bookings" not in tool_calls
                and bool(_CLAIM_RE.search(reply or "")))

    @staticmethod
    def _is_side_question(text: str) -> bool:
        said = text.strip()
        return ((said.endswith("?") or bool(_QUESTION_RE.match(said)))
                and not _CHANGE_RE.search(said)
                and not _extract_date(said) and not _extract_time(said))

    def _resolve_pending(self, text: str, t0: float) -> Optional[TurnResult]:
        """Yes/no to a proposed action, handled in code before Gemini sees it."""
        self._held = None
        if not self.pending:
            return None
        pending, self.pending = self.pending, None
        answer = text.strip().replace(",", "")
        if is_plain_yes(answer, pending["kind"]):
            reply, ref, error = self._commit(pending)
            self._remember(text, reply)
            return self._reply(t0, reply, route="direct", ref=ref, error=error,
                               action=pending["kind"])
        if _NO_RE.match(answer):
            reply = ("No problem — what would you like to change?" if pending["kind"] == "book"
                     else "No problem, I'll leave it as it is. Is there anything else I can help with?")
            self._remember(text, reply)
            return self._reply(t0, reply, route="direct")
        self._held = pending
        return None  # anything else: the model decides what to do with it

    def _commit(self, pending: dict):
        try:
            if pending["kind"] == "book":
                a = pending["args"]
                b = storage.create_booking(
                    self.db, self.profile_id, a["name"], a["item"], a["date"], a["time"],
                    phone=a.get("phone"), notes=a.get("notes"))
                self._saved = True
                return (f"Done. Your reference is {say_ref(b['ref'])}. "
                        "Is there anything else I can help with?", b["ref"], None)
            if pending["kind"] == "update":
                b = storage.update_booking(self.db, self.profile_id, pending["ref"],
                                           **pending["changes"])
            else:
                b = storage.cancel_booking(self.db, self.profile_id, ref=pending["ref"])
            if not b:
                return ("I couldn't find that booking any more. Anything else I can "
                        "help with?", None, None)
            self._saved = True
            if pending["kind"] == "update":
                return (f"All set. It's now {b['item']} {say_date_phrase(b['date'])} at "
                        f"{say_time(b['time'])}. Is there anything else I can help with?",
                        b["ref"], None)
            return ("That's cancelled. Is there anything else I can help with?", b["ref"], None)
        except storage.SlotTakenError:
            return ("Sorry, that was just taken, so I haven't saved it. "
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
            if name == "reschedule_booking":
                return self._propose_update(args)
            if name == "transfer_to_human":
                self._transfer = True
                return {"ok": True}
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
        if date and time_ and _is_past(date, time_):
            problems.append("that time has already passed today")

        doctor = None
        if args.get("doctor") and entity_store.doctors:
            problems += [x.message for x in validate_doctor(args["doctor"])]
            doctor = (entity_store.resolve_doctor(args["doctor"]) or {}).get("canonical_name")
        notes = {k: args[k] for k in ("nights", "guests", "notes") if args.get(k)}
        if doctor:
            notes["doctor"] = doctor

        if item and date and time_ and not problems and storage.slot_taken(
                self.db, self.profile_id, item, date, time_, notes=notes):
            problems.append(f"{item} is already booked on {date} at {time_}; offer another time")

        name = str(args.get("name") or "").strip()
        if not name or _PLACEHOLDER_NAME_RE.match(name):
            problems.append("the caller has not given a name yet; ask for it")
        for field_ in p.booking.get("fields", []):
            if field_ in ("nights", "guests") and not notes.get(field_):
                problems.append(f"{field_} is missing")
        if problems:
            self.pending = None
            return {"ok": False, "problems": problems}

        label = p.booking.get("label", "booking")
        extras = ", ".join(
            f"{n} {k if n != 1 else k[:-1]}" if k in ("nights", "guests")
            else f"with {n}" if k == "doctor" else str(n) for k, n in notes.items())
        readback = (f"Just to confirm — {item} {say_date_phrase(date)} at {say_time(time_)} "
                    f"for {name}{', ' + extras if extras else ''}.")
        question = f"Shall I book that {label}?"
        self.pending = {"kind": "book", "readback": f"{readback} {question}",
                        "question": question,
                        "args": {"item": item, "date": date, "time": time_, "name": name,
                                 "phone": args.get("phone") or None, "notes": notes or None}}
        return {"ok": True, "saved": False, "confirm_with_caller": self.pending["readback"]}

    def _find_active(self, ref, name) -> Optional[dict]:
        if ref:
            b = storage.get_booking(self.db, self.profile_id, _norm_ref(ref))
            return b if b and b["status"] == "active" else None
        if not name:
            return None
        found = storage.find_bookings(self.db, self.profile_id, name=name, status="active")
        return found[0] if found else None

    def _propose_update(self, args: dict) -> dict:
        self.pending = None
        b = self._find_active(args.get("ref"), args.get("name"))
        if not b:
            return {"ok": False, "error": "no active booking found for that name or reference"}
        changes, problems = {}, []
        if args.get("date"):
            changes["date"] = _norm_date(args["date"])
            problems += [x.message for x in validate_date(changes["date"])]
        if args.get("time"):
            changes["time"] = _norm_time(args["time"])
            problems += [x.message for x in validate_time(changes["time"])]
        if args.get("item"):
            match = entity_store.resolve(self.profile.booking.get("item_type", "service"), args["item"])
            if match:
                changes["item"] = match["canonical_name"]
            else:
                problems.append(f"'{args['item']}' is not available")
        if args.get("doctor") and entity_store.doctors:
            problems += [x.message for x in validate_doctor(args["doctor"])]
            match = entity_store.resolve_doctor(args["doctor"])
            if match:
                changes["notes"] = {"doctor": match["canonical_name"]}
        if not changes and not problems:
            problems.append("nothing to change was given; ask what to change")
        if _is_past(changes.get("date") or b["date"], changes.get("time") or b["time"]):
            problems.append("that date and time has already passed")
        new = {**b, **changes, "notes": {**b["notes"], **changes.get("notes", {})}}
        if not problems and storage.slot_taken(
                self.db, self.profile_id, new["item"], new["date"], new["time"],
                notes=new["notes"], exclude_ref=b["ref"]):
            problems.append("that slot is already taken; offer another time")
        if problems:
            return {"ok": False, "problems": problems}
        doctor = f" with {new['notes']['doctor']}" if new["notes"].get("doctor") else ""
        question = "Shall I make that change?"
        self.pending = {
            "kind": "update", "ref": b["ref"], "changes": changes, "question": question,
            "args": {k: new[k] for k in ("item", "date", "time", "name")},
            "readback": f"Just to confirm, I'll change {b['name']}'s booking to {new['item']} "
                        f"{say_date_phrase(new['date'])} at {say_time(new['time'])}{doctor}. {question}"}
        return {"ok": True, "changed": False, "confirm_with_caller": self.pending["readback"]}

    def _propose_cancel(self, args: dict) -> dict:
        b = self._find_active(args.get("ref"), args.get("name"))
        if not b:
            self.pending = None
            return {"ok": False, "error": "no active booking found"}
        question = "Is that right?"
        readback = (f"Just to confirm, you'd like me to cancel {b['item']} "
                    f"{say_date_phrase(b['date'])} at {say_time(b['time'])} for {b['name']}.")
        self.pending = {"kind": "cancel", "ref": b["ref"], "question": question,
                        "args": {k: b[k] for k in ("item", "date", "time", "name")},
                        "readback": f"{readback} {question}"}
        return {"ok": True, "cancelled": False, "confirm_with_caller": self.pending["readback"]}

    # ── helpers ─────────────────────────────────────────────
    def _system_prompt(self) -> str:
        today = datetime.now().date()
        wanted = self.profile.booking.get("fields", [])
        fields = ", ".join(f for f in wanted if f != "phone")
        prompt = build_system_prompt() + f"""
TODAY is {today.strftime('%A')} {today.isoformat()}. The time now is {datetime.now():%H:%M}.

CONVERSATION:
- Talk like a friendly, capable person on the phone, not like a form. React to what the
  caller actually said before moving on. Vary your wording.
- Small talk is fine: answer briefly and naturally, then offer help.
- Answer the caller's question first, even in the middle of a booking, then carry on from
  where you were. Never restart or ask again for something already said.
- Callers give several details at once, change their mind and correct themselves. Use the
  latest version of everything.
- Ask for ONE thing at a time. If they are unsure, suggest an option from KNOWLEDGE.
- If they describe what they need rather than naming it (for example a symptom), be kind,
  suggest the closest item from KNOWLEDGE and offer to book it. Never diagnose.

BOOKING RULES:
- To book you need: {fields}. {'A phone number is optional: accept it, do not insist.' if 'phone' in wanted else ''}
- As soon as you have them, call propose_booking. Do not ask "shall I book it?" yourself
  first: the tool reads the details back and asks the caller to confirm.
- If the caller changes a detail before confirming, call propose_booking again with all details.
- Use reschedule_booking to change a saved booking, cancel_booking to cancel one and
  find_bookings to look one up. Ask for the name or reference if you don't have it.
- These tools only PROPOSE. NEVER say something is booked, changed or cancelled yourself;
  the system says so after the caller says yes.
- Work out details from how people talk: "two of us" is 2 guests, "the weekend" is a date.
  If a tool says something is missing but the caller already said it, call the tool again.
- If a tool returns problems, explain them simply and ask for a fix.
- You cannot see live availability until you call a tool, so do not promise a slot is free.
"""
        if self._held:
            prompt += f"""
WAITING FOR A YES: you just read this back: "{self._held['readback']}"
The caller did not say a plain yes or no. If they changed something, call the tool again
with ALL details, old and new. If they asked something else, just answer it.
"""
        return prompt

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
    """Pick the right agent for the profile's mode.

    nlu = trained model only, llm = Gemini only, hybrid = both. A hybrid
    profile still runs (without the model's hints) if the model didn't load.
    """
    from core.agent import Agent

    if profile.mode == "hybrid" and joint_nlu is not None:
        from core.hybrid_agent import HybridAgent

        return HybridAgent(profile, joint_nlu, db=db, llm=llm)
    if profile.mode == "hybrid":
        logger.warning("NLU model not loaded: '%s' runs on the LLM alone", profile.id)
        return LLMAgent(profile, db=db, llm=llm)
    if profile.mode == "llm":
        return LLMAgent(profile, db=db, llm=llm)
    return Agent(joint_nlu, llm=llm, db=db)
