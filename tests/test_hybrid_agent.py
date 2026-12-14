"""HybridAgent — trained model + DST + a scripted LLM (no network)."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from core.hybrid_agent import HybridAgent
from core.llm import StepResult
from core.llm_agent import TRANSFER_TEXT, LLMAgent, make_agent
from core.profile import active
from storage import db
from tests.conftest import slot


class FakeModel:
    def __init__(self):
        self.steps, self.prompts = [], []

    def step(self, system_prompt, contents, tools=None):
        self.prompts.append(system_prompt)
        s = self.steps.pop(0)
        if s[0] == "down":
            return StepResult(ok=False, error="offline")
        if s[0] == "call":
            return StepResult(calls=[(s[1], s[2])])
        return StepResult(text=s[1])

    def clear_history(self):
        pass


def _open_day(n=1) -> str:
    d = date.today() + timedelta(days=n)
    while d.weekday() > 4:
        d += timedelta(days=1)
    return d.isoformat()


def _args(**over):
    return {"item": "Dermatology", "date": _open_day(), "time": "15:00", "name": "Priya Sharma", **over}


@pytest.fixture
def hybrid(joint_dst):
    _, engine = joint_dst
    a = HybridAgent(active(), engine, db=db.connect(":memory:"), llm=FakeModel())
    return a, engine, a.llm


def _say(hybrid, text, *steps, intent=None, slots=None, confidence=0.95):
    a, engine, llm = hybrid
    engine.queue(intent, confidence, slots)
    llm.steps = list(steps)
    return a.handle_turn(text)


def _propose(hybrid, **over):
    return _say(hybrid, "book it for me", ("call", "propose_booking", _args(**over)),
                intent="book_appointment")


def _rows(hybrid, **kw):
    return db.find_bookings(hybrid[0].db, "clinic", **kw)


def test_llm_sees_the_trained_models_intent_slots_and_state(hybrid):
    r = _say(hybrid, "book cardiology", ("text", "Sure, for which day?"),
             intent="book_appointment", slots={"service_type": slot("Cardiology")})
    prompt = hybrid[2].prompts[-1]
    assert "book_appointment (95% confident)" in prompt
    assert "service_type=Cardiology" in prompt
    assert "Still missing: date, time, patient_name" in prompt
    assert r.text == "Sure, for which day?" and r.debug["route"] == "hybrid"
    assert r.debug["nlu"]["slots"] == [
        {"slot": "service_type", "value": "Cardiology", "confidence": 0.95}]


def test_llm_can_overrule_a_wrong_intent(hybrid):
    r = _say(hybrid, "can I see someone about it tomorrow", ("text", "Of course. What time?"),
             intent="transfer_to_human")
    assert not r.end_conversation and r.text == "Of course. What time?"


def test_proposal_is_read_back_then_yes_saves_once(hybrid):
    r = _propose(hybrid)
    assert "Dermatology" in r.text and "3 PM" in r.text and _rows(hybrid) == []
    assert r.debug["state"] == "confirming"
    r = _say(hybrid, "yes please", intent="confirmation")
    assert len(_rows(hybrid)) == 1 and r.debug["booking_ref"]
    _say(hybrid, "yes", ("text", "Great."), intent="confirmation")
    assert len(_rows(hybrid)) == 1


def test_after_booking_only_the_caller_is_remembered(hybrid):
    _propose(hybrid)
    r = _say(hybrid, "yes", intent="confirmation")
    assert list(hybrid[0].dst.slots) == ["patient_name"]
    assert r.debug["slots"]["service_type"] == "Dermatology"     # shown: what was saved
    assert r.debug["missing_slots"] == []


def test_yes_with_a_change_reproposes(hybrid):
    _propose(hybrid)
    r = _say(hybrid, "yes but make it 4", ("call", "propose_booking", _args(time="16:00")),
             intent="confirmation")
    assert _rows(hybrid) == [] and "4 PM" in r.text


def test_side_question_keeps_the_proposal_and_repeats_it(hybrid):
    _propose(hybrid)
    r = _say(hybrid, "do you have parking?", ("text", "Yes, in the basement. Shall I book?"),
             intent="clinic_location")
    assert r.text.startswith("Yes, in the basement. Just to confirm")
    assert "3 PM" in r.text and _rows(hybrid) == []
    _say(hybrid, "yes", intent="confirmation")
    assert len(_rows(hybrid)) == 1


def test_yes_to_something_else_never_books(hybrid):
    """The DST has every slot, but nothing was read back to the caller."""
    r = _say(hybrid, "dentist tomorrow at 3, John", ("text", "Do you have insurance?"),
             intent="book_appointment",
             slots={"service_type": slot("Dental"), "date": slot(_open_day()),
                    "time": slot("15:00"), "patient_name": slot("John")})
    assert r.debug["state"] == "collecting"
    _say(hybrid, "yes", ("text", "Good."), intent="confirmation")
    assert _rows(hybrid) == []


def test_false_booked_claim_is_never_spoken(hybrid):
    r = _say(hybrid, "book dental", ("text", "Great, you're booked for tomorrow!"),
             ("text", "I've booked that."), intent="book_appointment")
    assert "haven't saved" in r.text and _rows(hybrid) == []


def test_reschedule_and_clash(hybrid):
    a = hybrid[0]
    day = _open_day()
    db.create_booking(a.db, "clinic", "Asha Rao", "Dental", day, "10:00")
    b = db.create_booking(a.db, "clinic", "Priya Sharma", "Dental", day, "11:00")
    out = a._run_tool("reschedule_booking", {"name": "Priya Sharma", "time": "10:00"})
    assert not out["ok"] and "taken" in out["problems"][0] and a.pending is None
    _say(hybrid, "move it to noon", ("call", "reschedule_booking", {"ref": b["ref"], "time": "12:00"}),
         intent="reschedule_appointment")
    assert db.get_booking(a.db, "clinic", b["ref"])["time"] == "11:00"
    r = _say(hybrid, "yes", intent="confirmation")
    assert db.get_booking(a.db, "clinic", b["ref"])["time"] == "12:00" and "12 PM" in r.text


def test_transfer_ends_the_call(hybrid):
    r = _say(hybrid, "get me a human", ("call", "transfer_to_human", {}), intent="transfer_to_human")
    assert r.end_conversation and r.text == TRANSFER_TEXT


def test_emergency_skips_the_llm(hybrid):
    r = _say(hybrid, "emergency please help", intent="help")
    assert "112" in r.text and r.end_conversation and hybrid[2].prompts == []


# ── LLM down: the trained model carries on alone ────────────
def test_whole_booking_works_offline(hybrid):
    r = _say(hybrid, "book", ("down",), intent="book_appointment",
             slots={"service_type": slot("Dental"), "date": slot(_open_day()), "time": slot("15:00")})
    assert r.debug["route"] == "fallback" and "name" in r.text.lower()
    r = _say(hybrid, "John Smith", ("down",), slots={"patient_name": slot("John Smith")})
    assert r.debug["state"] == "confirming" and _rows(hybrid) == []
    r = _say(hybrid, "yes", intent="confirmation")
    assert len(_rows(hybrid)) == 1 and r.debug["booking_ref"]


def test_llm_lost_mid_booking_still_needs_a_read_back(hybrid):
    _say(hybrid, "dentist tomorrow 3pm, John", ("text", "Do you have insurance?"),
         intent="book_appointment",
         slots={"service_type": slot("Dental"), "date": slot(_open_day()),
                "time": slot("15:00"), "patient_name": slot("John")})
    r = _say(hybrid, "yes", ("down",), intent="confirmation")
    assert _rows(hybrid) == [] and r.debug["error"] == "offline"


def test_yes_to_a_proposal_needs_no_llm(hybrid):
    _propose(hybrid)
    _say(hybrid, "yes", ("down",), intent="confirmation")
    assert len(_rows(hybrid)) == 1


def test_nlu_crash_does_not_end_the_call(hybrid):
    a, engine, llm = hybrid
    engine.predict = lambda *_: (_ for _ in ()).throw(RuntimeError("boom"))
    llm.steps = [("text", "How can I help?")]
    assert a.handle_turn("hello").text == "How can I help?"


def test_make_agent_hybrid_with_and_without_the_model(joint_dst):
    conn = db.connect(":memory:")
    assert isinstance(make_agent(active(), conn, joint_nlu=joint_dst[1], llm=FakeModel()), HybridAgent)
    assert type(make_agent(active(), conn, joint_nlu=None, llm=FakeModel())) is LLMAgent


def test_offline_yes_with_a_change_does_not_save_the_old_details(hybrid):
    _say(hybrid, "dental tomorrow at 3, John", ("down",), intent="book_appointment",
         slots={"service_type": slot("Dental"), "date": slot(_open_day()),
                "time": slot("15:00"), "patient_name": slot("John")})
    r = _say(hybrid, "yes but make it 4 pm", ("down",), intent="confirmation")
    assert _rows(hybrid) == [] and "4 PM" in r.text
    _say(hybrid, "yes", intent="confirmation")
    assert _rows(hybrid)[0]["time"] == "16:00"


def test_catalogue_fills_what_the_tagger_missed(hybrid):
    r = _say(hybrid, "book a consultation tomorrow", ("text", "What time?"), intent="book_appointment")
    assert r.debug["slots"]["service_type"] == "Consultation" and r.debug["slots"]["date"]
    assert r.debug["nlu"]["slots"] == []           # the UI still shows the model's own output
