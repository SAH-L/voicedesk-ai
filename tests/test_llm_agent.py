"""LLMAgent — Gemini mode, with a fake model (no network)."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from core.llm import StepResult
from core.llm_agent import LLMAgent, OFFLINE_BOOKING_TEXT, faq_fallback, make_agent
from core.profile import activate, load_profile
from storage import db


class FakeModel:
    """Plays back scripted steps: ("text", t) or ("call", name, args)."""

    def __init__(self, *steps):
        self.steps = list(steps)
        self.seen = []

    def step(self, system_prompt, contents, tools=None):
        self.seen.append(contents)
        s = self.steps.pop(0)
        if isinstance(s, Exception):
            return StepResult(ok=False, error=str(s))
        if s[0] == "call":
            return StepResult(calls=[(s[1], s[2])])
        return StepResult(text=s[1])


@pytest.fixture
def hotel():
    profile = load_profile("hotel")
    activate(profile)
    yield profile
    activate(load_profile("clinic"))


def _good_date() -> str:
    return (date.today() + timedelta(days=10)).isoformat()


def _args(**over):
    base = {"item": "deluxe", "date": _good_date(), "time": "12:00",
            "name": "Meera Nair", "nights": 2, "guests": 2}
    base.update(over)
    return base


def _agent(hotel, *steps):
    return LLMAgent(hotel, db=db.connect(":memory:"), llm=FakeModel(*steps))


def _propose(a, **over):
    a.llm.steps[:0] = [("call", "propose_booking", _args(**over))]   # code reads it back
    return a.handle_turn("book a deluxe room")


def test_propose_asks_for_confirmation_and_saves_nothing(hotel):
    a = _agent(hotel)
    r = _propose(a)
    assert "?" in r.text
    assert r.debug["tool_calls"] == ["propose_booking"] and r.debug["pending"] == "book"
    assert db.find_bookings(a.db, "hotel") == []


def test_yes_saves_exactly_one_row_with_ref(hotel):
    a = _agent(hotel)
    _propose(a)
    r = a.handle_turn("yes")
    rows = db.find_bookings(a.db, "hotel")
    assert len(rows) == 1 and rows[0]["item"] == "Deluxe" and rows[0]["notes"]["nights"] == 2
    assert " ".join(rows[0]["ref"].replace("-", "")) in r.text
    assert r.debug["booking_ref"] == rows[0]["ref"]
    # a second "yes" must not write again
    a.llm.steps.append(("text", "Anything else?"))
    a.handle_turn("yes")
    assert len(db.find_bookings(a.db, "hotel")) == 1


def test_no_saves_nothing(hotel):
    a = _agent(hotel)
    _propose(a)
    r = a.handle_turn("no")
    assert db.find_bookings(a.db, "hotel") == []
    assert "change" in r.text and a.pending is None


def test_side_question_is_answered_and_the_read_back_repeated(hotel):
    a = _agent(hotel)
    _propose(a)
    a.llm.steps.append(("text", "Breakfast is included."))
    r = a.handle_turn("is breakfast included?")
    assert "Breakfast" in r.text and r.text.endswith("Shall I book that room?")
    assert db.find_bookings(a.db, "hotel") == []


def test_invalid_date_returns_the_problem_and_no_pending(hotel):
    a = _agent(hotel,
               ("call", "propose_booking", _args(date="2020-01-01")),
               ("text", "That date has passed. Which day instead?"))
    r = a.handle_turn("book a room")
    assert a.pending is None and "?" in r.text
    tool_result = a.llm.seen[1][-1]["parts"][0]["function_response"]["response"]
    assert tool_result["ok"] is False and "passed" in tool_result["problems"][0]


def test_unknown_room_and_missing_fields_are_rejected(hotel):
    a = _agent(hotel)
    assert not a._run_tool("propose_booking", _args(item="penthouse"))["ok"]
    assert not a._run_tool("propose_booking", _args(nights=None))["ok"]
    assert a.pending is None


def test_cancel_flow(hotel):
    a = _agent(hotel)
    db.create_booking(a.db, "hotel", "Meera Nair", "Deluxe", _good_date(), "12:00")
    a.llm.steps += [("call", "cancel_booking", {"name": "meera nair"})]
    a.handle_turn("cancel my booking")
    assert a.pending["kind"] == "cancel"
    r = a.handle_turn("yes cancel it")
    assert "cancelled" in r.text
    assert db.find_bookings(a.db, "hotel")[0]["status"] == "cancelled"


def test_find_bookings_is_read_only(hotel):
    a = _agent(hotel)
    db.create_booking(a.db, "hotel", "Meera Nair", "Deluxe", _good_date(), "12:00")
    out = a._run_tool("find_bookings", {"name": "Meera Nair"})
    assert out["ok"] and len(out["bookings"]) == 1 and a.pending is None


def test_failed_write_does_not_say_done(hotel):
    a = _agent(hotel)
    _propose(a)
    a.db.execute("DROP TABLE bookings")
    r = a.handle_turn("yes")
    assert "couldn't save" in r.text and "done" not in r.text.lower()
    assert r.debug["error"]


def test_model_failure_falls_back_to_faq(hotel):
    a = _agent(hotel, RuntimeError("503"))
    r = a.handle_turn("Is breakfast included?")      # must not raise
    assert "7 to 10:30" in r.text and r.debug["error"]


def test_model_failure_never_books(hotel):
    a = _agent(hotel, RuntimeError("offline"))
    r = a.handle_turn("I want to book a room")
    assert r.text == OFFLINE_BOOKING_TEXT
    assert db.find_bookings(a.db, "hotel") == []


def test_unknown_question_offline_gets_polite_line(hotel):
    assert faq_fallback(hotel, "what is the meaning of life") is None


def test_emergency_skips_the_model(hotel):
    a = _agent(hotel)
    r = a.handle_turn("there is a fire, call 112")
    assert "112" in r.text and r.end_conversation and a.llm.seen == []


def test_hotel_and_clinic_bookings_are_separate(hotel):
    a = _agent(hotel)
    _propose(a)
    a.handle_turn("yes")
    assert db.find_bookings(a.db, "clinic") == []


def test_make_agent_picks_by_mode(hotel):
    from core.agent import Agent

    assert isinstance(make_agent(hotel, db.connect(":memory:"), llm=FakeModel()), LLMAgent)
    clinic = load_profile("clinic")
    clinic.mode = "nlu"
    assert isinstance(make_agent(clinic, db.connect(":memory:"), joint_nlu=object()), Agent)


# ── audit fixes ─────────────────────────────────────────────
@pytest.mark.parametrize("reply", ["yes go ahead", "Yeah, that's right", "ok book it", "sure, please do"])
def test_natural_yes_confirms(hotel, reply):
    a = _agent(hotel)
    _propose(a)
    a.handle_turn(reply)
    assert len(db.find_bookings(a.db, "hotel")) == 1


@pytest.mark.parametrize("reply", [
    "yes but change the date", "ok wait, actually no", "yes make it 3 nights",
    "ok what about Tuesday", "sure, how much is it", "right, is breakfast included?", "yes?"])
def test_hedged_yes_does_not_confirm(hotel, reply):
    a = _agent(hotel)
    _propose(a)
    a.llm.steps.append(("text", "Sure, which date?"))
    a.handle_turn(reply)
    assert db.find_bookings(a.db, "hotel") == []


@pytest.mark.parametrize("text", ["Is there an emergency exit?", "my room number is 112",
                                  "what's your emergency contact number"])
def test_ordinary_sentences_are_not_emergencies(hotel, text):
    a = _agent(hotel, ("text", "Answer."))
    r = a.handle_turn(text)
    assert not r.end_conversation and r.text == "Answer."


def test_hotel_booking_uses_default_checkin_time(hotel):
    a = _agent(hotel)
    args = _args()
    del args["time"]
    assert a._run_tool("propose_booking", args)["ok"]
    assert a.pending["args"]["time"] == "12:00"
    assert "Shall I book that room?" in a.pending["readback"]


def test_taken_slot_is_rejected_at_proposal(hotel):
    a = _agent(hotel)
    db.create_booking(a.db, "hotel", "Someone", "Deluxe", _good_date(), "12:00")
    out = a._run_tool("propose_booking", _args())
    assert not out["ok"] and "already booked" in out["problems"][0] and a.pending is None


def test_clinic_offline_question_uses_faq():
    from core.agent import Agent
    from core.llm import LLMResponse

    class DeadLLM:
        def generate(self, *a, **k):
            return LLMResponse("Sorry, I'm having trouble.", 0.0, ok=False, error="offline")

        def clear_history(self):
            pass

    class Engine:
        def predict(self, context, utterance):
            return {"intent": "clinic_hours", "intent_confidence": 0.95, "slots": {},
                    "raw_nlu_intent": "clinic_hours"}

    r = Agent(Engine(), llm=DeadLLM()).handle_turn("What are your opening hours?")
    assert "Monday to Friday" in r.text and r.debug["error"] == "offline"


@pytest.mark.parametrize("name", ["Caller", "Caller's Son", "the guest", "unknown", "N/A", ""])
def test_placeholder_names_are_rejected(hotel, name):
    out = _agent(hotel)._run_tool("propose_booking", _args(name=name))
    assert not out["ok"] and "ask for it" in out["problems"][0]
