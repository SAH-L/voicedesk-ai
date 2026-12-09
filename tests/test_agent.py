"""Agent — the single turn function shared by text, voice and the server."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from config import cfg
from core.agent import FALLBACK_TEXT, Agent
from core.llm import LLMResponse
from tests.conftest import slot


def _weekday_date() -> str:
    day = date.today() + timedelta(days=1)
    while day.weekday() != cfg.business.open_days[0]:
        day += timedelta(days=1)
    return day.isoformat()


class FakeLLM:
    def __init__(self, text="Fake LLM answer."):
        self.text = text
        self.cleared = 0

    def generate(self, text, context=None):
        return LLMResponse(self.text, 0.01)

    def clear_history(self):
        self.cleared += 1


@pytest.fixture
def agent(joint_dst):
    dst, engine = joint_dst
    a = Agent(engine, llm=FakeLLM())
    a.dst = dst
    return a, engine


def test_full_booking_flow(agent):
    a, engine = agent
    engine.queue("book_appointment", slots={
        "service_type": slot("Cardiology"), "date": slot(_weekday_date()),
        "time": slot("15:00"), "patient_name": slot("John Smith"),
    })
    r1 = a.handle_turn("book cardiology")
    assert r1.debug["state"] == "confirming"
    assert not r1.end_conversation

    engine.queue("confirmation")
    r2 = a.handle_turn("yes")
    assert r2.debug["action"] == "book_appointment"
    assert r2.text

    # The action is committed once; a stray "yes" must not re-run it.
    engine.queue("confirmation")
    assert a.handle_turn("yes").debug["action"] is None


def test_exception_returns_fallback(agent):
    a, _ = agent

    def boom(*args, **kwargs):
        raise RuntimeError("dst exploded")

    a.dst.process_turn = boom
    r = a.handle_turn("hello")  # must not raise
    assert r.text == FALLBACK_TEXT
    assert "dst exploded" in r.debug["error"]


def test_end_conversation_resets(agent):
    a, engine = agent
    a.greet()
    assert a._last_response

    engine.queue("goodbye")
    r = a.handle_turn("bye")
    assert r.end_conversation
    assert a.dst.turn_count == 0
    assert a._last_response == ""
    assert a.llm.cleared == 1


def test_llm_route_uses_llm_text(agent):
    a, engine = agent
    engine.queue("out_of_domain")
    r = a.handle_turn("what's the weather like")
    assert r.debug["route"] in ("llm", "rag_llm")
    assert "Fake LLM answer." in r.text


# ── storage ─────────────────────────────────────────────────
def _book(a, engine, name="John Smith"):
    engine.queue("book_appointment", slots={
        "service_type": slot("Cardiology"), "date": slot(_weekday_date()),
        "time": slot("15:00"), "patient_name": slot(name),
    })
    a.handle_turn("book cardiology")
    engine.queue("confirmation")
    return a.handle_turn("yes")


def test_confirmed_booking_writes_one_row_with_ref(agent):
    from storage import db

    a, engine = agent
    r = _book(a, engine)
    rows = db.find_bookings(a.db, a.profile_id)
    assert len(rows) == 1 and rows[0]["item"] == "Cardiology"
    assert r.debug["booking_ref"] == rows[0]["ref"]
    assert " ".join(rows[0]["ref"].replace("-", "")) in r.text   # "R 4 8 2 1"


def test_unconfirmed_booking_writes_nothing(agent):
    from storage import db

    a, engine = agent
    engine.queue("book_appointment", slots={
        "service_type": slot("Cardiology"), "date": slot(_weekday_date()),
        "time": slot("15:00"), "patient_name": slot("John Smith"),
    })
    a.handle_turn("book cardiology")
    assert db.find_bookings(a.db, a.profile_id) == []


def test_failed_db_write_does_not_say_booked(agent):
    a, engine = agent
    a.db.execute("DROP TABLE bookings")
    r = _book(a, engine)
    assert "couldn't save" in r.text
    assert "booked" not in r.text.lower() and "done" not in r.text.lower()
    assert r.debug["error"]


def test_cancel_and_lookup(agent):
    from storage import db

    a, engine = agent
    _book(a, engine)
    a.reset()

    engine.queue("check_my_appointments", slots={"patient_name": slot("john smith")})
    r = a.handle_turn("what appointments do I have")
    assert "Cardiology" in r.text

    a.reset()
    engine.queue("cancel_appointment", slots={"patient_name": slot("John Smith")})
    a.handle_turn("cancel my appointment")
    engine.queue("confirmation")
    r = a.handle_turn("yes")
    assert "cancelled" in r.text
    assert db.find_bookings(a.db, a.profile_id, status="cancelled")

    a.reset()
    engine.queue("cancel_appointment", slots={"patient_name": slot("Nobody Here")})
    a.handle_turn("cancel")
    engine.queue("confirmation")
    assert "couldn't find" in a.handle_turn("yes").text


def test_turns_are_saved_as_messages(agent):
    from storage import db

    a, engine = agent
    engine.queue("greeting")
    a.handle_turn("hello")
    msgs = db.get_messages(a.db, a.session_id)
    assert [m["role"] for m in msgs] == ["user", "agent"]
    assert msgs[1]["debug"]["route"]
