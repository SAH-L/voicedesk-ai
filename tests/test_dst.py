"""Dialogue State Tracker — the state machine and its regressions."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from config import cfg
from core.nlu.dst import DialogueStateTracker, State
from tests.conftest import slot


def _next_date_on_weekday(weekday: int) -> str:
    day = date.today() + timedelta(days=1)
    while day.weekday() != weekday:
        day += timedelta(days=1)
    return day.isoformat()


_BOOKING_DATE = _next_date_on_weekday(cfg.business.open_days[0])
_CORRECTED_DATE = (date.fromisoformat(_BOOKING_DATE) + timedelta(days=1)).isoformat()
_CLOSED_DATE = _next_date_on_weekday(5)


def _run(dst, engine, turns):
    """Feed (intent, slots) pairs and return the final result."""
    result = None
    for text, intent, slots in turns:
        engine.queue(intent, slots=slots)
        result = dst.process_turn(text, joint_nlu_engine=engine)
    return result


# ── confirmation gate ───────────────────────────────────────
def test_all_slots_filled_asks_for_confirmation_first(joint_dst):
    """The agent used to execute the instant the last slot arrived."""
    dst, engine = joint_dst
    r = _run(dst, engine, [
        ("book an appointment", "book_appointment", {}),
        ("cardiology", None, {"service_type": slot("Cardiology")}),
        ("next monday", None, {"date": slot(_BOOKING_DATE)}),
        ("3 pm", None, {"time": slot("15:00")}),
        ("john smith", None, {"patient_name": slot("John Smith")}),
    ])
    assert r["missing_slots"] == []
    assert r["state"] == State.CONFIRMING.value, "must confirm before executing"


def test_yes_executes_exactly_once(joint_dst):
    """After executing, the DST must reach DONE so the action can't re-fire."""
    dst, engine = joint_dst
    _run(dst, engine, [
        ("book", "book_appointment",
         {"service_type": slot("Cardiology"), "date": slot(_BOOKING_DATE),
          "time": slot("15:00"), "patient_name": slot("John Smith")}),
    ])
    assert dst.state == State.CONFIRMING

    engine.queue("confirmation")
    r = dst.process_turn("yes", joint_nlu_engine=engine)
    assert r["state"] == State.EXECUTING.value

    dst.mark_action_complete("book_appointment")

    # Any further turn must NOT return to EXECUTING.
    engine.queue("confirmation")
    r2 = dst.process_turn("yes", joint_nlu_engine=engine)
    assert r2["state"] != State.EXECUTING.value
    assert dst.completed_action == "book_appointment"


# ── the caller can say no ───────────────────────────────────
def test_bare_no_is_a_denial_not_a_continuation(joint_dst):
    """`_last_classified_intent` was force-set to 'continuation', so denial
    never reached the router and the caller could not say no."""
    dst, engine = joint_dst
    _run(dst, engine, [
        ("book", "book_appointment",
         {"service_type": slot("Cardiology"), "date": slot(_BOOKING_DATE),
          "time": slot("15:00"), "patient_name": slot("John Smith")}),
    ])
    # Model misreads bare "no" as slot_answer — the lexical override must win.
    engine.queue(None)
    r = dst.process_turn("no", joint_nlu_engine=engine)
    assert r["intent"] == "denial"
    assert r["state"] == State.COLLECTING.value
    assert dst.declined_confirmation is True


def test_bare_yes_is_a_confirmation(joint_dst):
    dst, engine = joint_dst
    _run(dst, engine, [
        ("book", "book_appointment",
         {"service_type": slot("Cardiology"), "date": slot(_BOOKING_DATE),
          "time": slot("15:00"), "patient_name": slot("John Smith")}),
    ])
    engine.queue(None)  # model says slot_answer
    r = dst.process_turn("yes please", joint_nlu_engine=engine)
    assert r["intent"] == "confirmation"
    assert r["state"] == State.EXECUTING.value


def test_denial_then_change_re_confirms(joint_dst):
    dst, engine = joint_dst
    _run(dst, engine, [
        ("book", "book_appointment",
         {"service_type": slot("Cardiology"), "date": slot(_BOOKING_DATE),
          "time": slot("15:00"), "patient_name": slot("John Smith")}),
    ])
    engine.queue(None)
    dst.process_turn("no", joint_nlu_engine=engine)
    assert dst.state == State.COLLECTING

    engine.queue(None, slots={"date": slot(_CORRECTED_DATE)})
    r = dst.process_turn("make it Tuesday", joint_nlu_engine=engine)
    assert r["slots"]["date"] == _CORRECTED_DATE
    assert r["state"] == State.CONFIRMING.value


def test_correction_does_not_switch_task_mid_booking(joint_dst):
    """'actually make it Tuesday' reads as reschedule_appointment to the model;
    mid-booking it must stay a slot correction."""
    dst, engine = joint_dst
    _run(dst, engine, [
        ("book", "book_appointment",
         {"service_type": slot("Cardiology"), "date": slot(_BOOKING_DATE),
          "time": slot("15:00"), "patient_name": slot("John Smith")}),
    ])
    engine.queue("reschedule_appointment", slots={"date": slot(_CORRECTED_DATE)})
    r = dst.process_turn("actually make it Tuesday", joint_nlu_engine=engine)
    assert r["_active_intent"] == "book_appointment"
    assert r["slots"]["date"] == _CORRECTED_DATE


# ── invalid slots are recoverable ───────────────────────────
def test_invalid_slot_is_cleared_and_staged_for_repair(joint_dst):
    dst, engine = joint_dst
    engine.queue("book_appointment", slots={"date": slot(_CLOSED_DATE)})
    r = dst.process_turn("book me in on Saturday", joint_nlu_engine=engine)
    assert r["repair_message"] and "closed" in r["repair_message"].lower()
    assert "date" not in r["slots"], "invalid slot must be cleared so it can be re-asked"
    assert r["state"] == State.COLLECTING.value


def test_emergency_overrides_everything(joint_dst):
    """A context-primed model must never cause a missed emergency."""
    dst, engine = joint_dst
    engine.queue("repeat", confidence=0.99)
    r = dst.process_turn("my father is having a heart attack", joint_nlu_engine=engine)
    assert r["intent"] == "emergency_request"


# ── slot hygiene ────────────────────────────────────────────
def test_low_confidence_slots_are_dropped(joint_dst):
    dst, engine = joint_dst
    engine.queue("book_appointment", slots={"patient_name": slot("Mumble", 0.2)})
    r = dst.process_turn("book", joint_nlu_engine=engine)
    assert "patient_name" not in r["slots"]


def test_empty_slot_values_do_not_count_as_filled(joint_dst):
    dst, engine = joint_dst
    engine.queue("book_appointment", slots={"patient_name": slot("")})
    r = dst.process_turn("book", joint_nlu_engine=engine)
    assert "patient_name" in r["missing_slots"]


def test_bare_string_slots_do_not_crash(joint_dst):
    """_build_result flattens slots to strings; feeding them back used to
    raise AttributeError on .get('value')."""
    dst, engine = joint_dst
    dst.slots = {"date": _BOOKING_DATE}          # bare string, not a dict
    dst.intent = "book_appointment"
    engine.queue(None, slots={"time": slot("15:00")})
    r = dst.process_turn("3 pm", joint_nlu_engine=engine)
    assert r["slots"]["date"] == _BOOKING_DATE
    assert r["slots"]["time"] == "15:00"


def test_reset_clears_everything(joint_dst):
    dst, engine = joint_dst
    engine.queue("book_appointment", slots={"date": slot(_BOOKING_DATE)})
    dst.process_turn("book", joint_nlu_engine=engine)
    dst.reset()
    assert dst.state == State.IDLE and dst.intent is None and dst.slots == {}


def test_missing_engine_raises_clearly():
    with pytest.raises(RuntimeError, match="joint_nlu_engine"):
        DialogueStateTracker().process_turn("hello")


def test_bare_no_with_nothing_pending_is_not_a_declined_confirmation(joint_dst):
    """"No thanks" after an FAQ is the caller closing the call, not rejecting
    a read-back — it must not trigger "what would you like to change?"."""
    dst, engine = joint_dst
    engine.queue("clinic_hours")
    dst.process_turn("what are your hours", joint_nlu_engine=engine)

    engine.queue(None)
    r = dst.process_turn("no thanks", joint_nlu_engine=engine)
    assert r["intent"] == "denial"
    assert r["declined_confirmation"] is False


def test_a_question_is_never_swallowed_as_a_confirmation(joint_dst):
    """After an action the system says "anything else?", which primes the
    model towards confirmation; a real question must still be answered."""
    dst, engine = joint_dst
    engine.queue("confirm_appointment", confidence=0.9)
    r = dst.process_turn("what are your opening hours", joint_nlu_engine=engine)
    assert r["intent"] not in ("confirmation", "confirm_appointment")


def test_canonical_resolution_rescues_an_over_extended_span(joint_dst):
    """The tagger often over-extends a span ("to book a checkup"), dragging
    mean token confidence below the accept threshold even though the entity
    store resolved it exactly."""
    dst, engine = joint_dst
    engine.queue("book_appointment", slots={
        "service_type": {"value": "General Checkup", "confidence": 0.71,
                         "canonical_id": "SRV_001", "canonical_name": "General Checkup"},
    })
    r = dst.process_turn("I want to book a checkup", joint_nlu_engine=engine)
    assert r["slots"].get("service_type") == "General Checkup"
    assert "service_type" not in r["missing_slots"]


# ── the destroyed-booking regression ────────────────────────
def test_garbled_utterance_cannot_destroy_an_in_flight_booking(joint_dst):
    """A misheard word ("concentration") was classified as services_available.
    Because that intent has no required slots, the DST wiped the caller's
    date, time and name and the booking was unrecoverable."""
    dst, engine = joint_dst
    engine.queue("book_appointment", slots={
        "service_type": slot("General Checkup"), "date": slot(_BOOKING_DATE),
        "time": slot("15:00"), "patient_name": slot("Jita"),
    })
    dst.process_turn("book a checkup", joint_nlu_engine=engine)

    engine.queue("services_available", confidence=0.9)
    r = dst.process_turn("concentration.", joint_nlu_engine=engine)

    assert r["_active_intent"] == "book_appointment"
    for key in ("date", "time", "patient_name"):
        assert key in r["slots"], f"{key} was discarded"


def test_a_real_question_may_still_take_over(joint_dst):
    dst, engine = joint_dst
    engine.queue("book_appointment", slots={"date": slot(_BOOKING_DATE)})
    dst.process_turn("book me in", joint_nlu_engine=engine)

    engine.queue("services_available", confidence=0.9)
    r = dst.process_turn("what services do you offer", joint_nlu_engine=engine)
    assert r["_active_intent"] == "services_available"


def test_slots_survive_a_topic_switch(joint_dst):
    """Slot values stay valid across a detour, so the caller can come back."""
    dst, engine = joint_dst
    engine.queue("book_appointment", slots={
        "date": slot(_BOOKING_DATE), "patient_name": slot("Jita"),
    })
    dst.process_turn("book me in", joint_nlu_engine=engine)

    engine.queue("clinic_hours", confidence=0.95)
    r = dst.process_turn("what time do you open", joint_nlu_engine=engine)
    assert r["slots"].get("patient_name") == "Jita"
    assert r["slots"].get("date") == _BOOKING_DATE


def test_repeat_only_fires_on_an_actual_repeat_request(joint_dst):
    """"Go with consultation." was labelled repeat and replayed the previous
    response instead of being treated as an answer."""
    dst, engine = joint_dst
    engine.queue("repeat", confidence=0.9)
    r = dst.process_turn("Go with consultation.", joint_nlu_engine=engine)
    assert r["intent"] != "repeat"

    for phrase in ("sorry, say that again", "pardon?", "could you repeat that",
                   "what?", "one more time"):
        engine.queue("repeat", confidence=0.9)
        assert dst.process_turn(phrase, joint_nlu_engine=engine)["intent"] == "repeat", phrase


# ── change_* must carry a new value ─────────────────────────
def test_change_intent_recovers_the_value_the_tagger_missed(joint_dst):
    """The tagger reads "change it to cardiologist" as change_service but under
    some contexts emits no span. The old value then survived and the agent
    offered to change the service to what it already was."""
    dst, engine = joint_dst
    engine.queue("book_appointment", slots={
        "service_type": slot("General Checkup"), "date": slot(_BOOKING_DATE),
        "time": slot("15:00"), "patient_name": slot("Jita"),
    })
    dst.process_turn("book a checkup", joint_nlu_engine=engine)

    engine.queue("change_service", slots={})  # tagger emits nothing
    r = dst.process_turn("change it to cardiologist.", joint_nlu_engine=engine)
    assert r["slots"]["service_type"] == "Cardiology"


def test_change_intent_with_no_value_asks_instead_of_echoing(joint_dst):
    dst, engine = joint_dst
    engine.queue("book_appointment", slots={"service_type": slot("General Checkup")})
    dst.process_turn("book a checkup", joint_nlu_engine=engine)

    engine.queue("change_service", slots={})
    r = dst.process_turn("actually, change it", joint_nlu_engine=engine)
    assert "service_type" in r["missing_slots"]
    assert r["slots"].get("service_type") is None


@pytest.mark.parametrize("slot_name,text,expected", [
    ("service_type", "change it to cardiologist", "Cardiology"),
    ("service_type", "switch to a dentist", "Dental"),
    ("time", "make it 4pm", "16:00"),
])
def test_raw_text_recovery(slot_name, text, expected):
    got = DialogueStateTracker._recover_slot_from_text(slot_name, text)
    assert got is not None and got["value"] == expected


# ── slot acceptance under an explicit expectation ───────────
def test_expected_slot_accepted_at_a_lower_confidence(joint_dst):
    """Unusual names tokenise badly — "Jita" scored 0.57-0.69, under the
    general 0.75 bar, so the agent kept re-asking for a name it had heard."""
    from config import cfg

    dst, engine = joint_dst
    dst.intent = "book_appointment"
    dst.state = State.COLLECTING
    dst.set_expectation("patient_name", "And what name is the appointment under?")

    engine.queue(None, slots={"patient_name": slot("Jita", 0.62)})
    r = dst.process_turn("The appointment is under the name Jita.", joint_nlu_engine=engine)

    assert cfg.nlu.slot_confidence_pending < 0.62 < cfg.nlu.slot_confidence_threshold
    assert r["slots"].get("patient_name") == "Jita"
    assert dst.pending_slot is None, "expectation must clear once satisfied"


def test_unexpected_slot_still_needs_the_full_bar(joint_dst):
    dst, engine = joint_dst
    engine.queue("book_appointment", slots={"patient_name": slot("Mumble", 0.5)})
    r = dst.process_turn("book me in", joint_nlu_engine=engine)
    assert "patient_name" not in r["slots"]


# ── task switching needs evidence ───────────────────────────
def test_switch_between_tasks_requires_a_cue_for_the_new_task(joint_dst):
    """"change it to cardiologist" was read as update_contact_info at 0.86
    confidence and replaced the live booking."""
    dst, engine = joint_dst
    engine.queue("book_appointment", slots={
        "service_type": slot("General Checkup"), "date": slot(_BOOKING_DATE),
        "time": slot("15:00"),
    })
    dst.process_turn("book a checkup", joint_nlu_engine=engine)

    engine.queue("update_contact_info", confidence=0.86)
    r = dst.process_turn("change it to cardiologist.", joint_nlu_engine=engine)
    assert r["_active_intent"] == "book_appointment"


def test_a_cued_task_switch_is_allowed(joint_dst):
    dst, engine = joint_dst
    engine.queue("book_appointment", slots={"date": slot(_BOOKING_DATE)})
    dst.process_turn("book me in", joint_nlu_engine=engine)

    engine.queue("cancel_appointment", confidence=0.9)
    r = dst.process_turn("actually cancel it instead", joint_nlu_engine=engine)
    assert r["_active_intent"] == "cancel_appointment"


def test_correction_phrase_recovers_a_slot_the_tagger_dropped(joint_dst):
    """The tagger emits no span for "change it to cardiologist" under some
    contexts; the deterministic extractors do not have that failure mode."""
    dst, engine = joint_dst
    engine.queue("book_appointment", slots={
        "service_type": slot("General Checkup"), "date": slot(_BOOKING_DATE),
        "time": slot("15:00"), "patient_name": slot("Jita"),
    })
    dst.process_turn("book a checkup", joint_nlu_engine=engine)

    engine.queue("update_contact_info", confidence=0.86, slots={})
    r = dst.process_turn("change it to cardiologist.", joint_nlu_engine=engine)
    assert r["slots"]["service_type"] == "Cardiology"
    assert r["_active_intent"] == "book_appointment"


@pytest.mark.parametrize("text,expected", [
    ("emergency please help", True), ("I have an emergency", True), ("emergency", True),
    ("911", True), ("call an ambulance", True), ("he has chest pain", True),
    ("where is the emergency exit", False), ("it's not an emergency", False),
    ("who is the emergency contact", False), ("I'm in room 112", False),
])
def test_emergency_detection(text, expected):
    from core.nlu.dst import _EMERGENCY_RE

    assert bool(_EMERGENCY_RE.search(text)) is expected


@pytest.mark.parametrize("text,expected", [
    ("yes", True), ("yes please", True), ("ok book it", True), ("that's right", True),
    ("sounds good, thank you", True), ("go ahead", True), ("do it", True),
    ("I'm good, thanks", False), ("is that right", False), ("no", False), ("thanks", False),
    ("yes make it 3 nights", False), ("ok what about Tuesday", False), ("yes cancel it", False),
])
def test_only_a_plain_yes_confirms(text, expected):
    from core.nlu.dst import is_plain_yes

    assert is_plain_yes(text) is expected
