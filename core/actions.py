"""
Clinic actions — turn a confirmed intent into a real database change.

The reply text is built from the database result, so the agent only says
"booked" / "cancelled" / "updated" when the write actually succeeded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from core.response_templates import get_action_response
from storage import db

SORRY_NOT_SAVED = "Sorry, I couldn't save that right now. Please try again in a moment."

_UPDATE_INTENTS = {
    "reschedule_appointment": ("date", "time"),
    "change_date": ("date",),
    "change_time": ("time",),
    "change_doctor": ("doctor_name",),
    "change_service": ("service_type",),
}
_LOOKUP_INTENTS = ("check_appointment_status", "check_my_appointments")


@dataclass
class ActionOutcome:
    text: str
    booking_ref: Optional[str] = None
    error: Optional[str] = None
    slot_taken: bool = False        # nothing was saved; ask for another time


def run_action(conn, profile_id: str, intent: str, slots: dict) -> ActionOutcome:
    """Perform the intent's database action and return the reply to speak."""
    name = slots.get("patient_name")
    try:
        if intent == "book_appointment":
            notes = {"doctor": slots["doctor_name"]} if slots.get("doctor_name") else None
            b = db.create_booking(conn, profile_id, name, slots.get("service_type"),
                                  slots.get("date"), slots.get("time"),
                                  phone=slots.get("phone"), notes=notes)
            return ActionOutcome(get_action_response(intent, slots, {"booking": b}), b["ref"])

        if intent == "cancel_appointment":
            b = db.cancel_booking(conn, profile_id, name=name)
            if not b:
                return ActionOutcome(get_action_response(intent, slots, {"not_found": True}))
            return ActionOutcome(get_action_response(intent, slots, {"booking": b}), b["ref"])

        if intent in _UPDATE_INTENTS:
            changes = {}
            for slot in _UPDATE_INTENTS[intent]:
                if slot == "doctor_name":
                    changes["notes"] = {"doctor": slots.get(slot)}
                elif slot == "service_type":
                    changes["item"] = slots.get(slot)
                else:
                    changes[slot] = slots.get(slot)
            b = db.update_booking(conn, profile_id, name, **changes)
            if not b:
                return ActionOutcome(get_action_response(intent, slots, {"not_found": True}))
            return ActionOutcome(get_action_response(intent, slots, {"booking": b}), b["ref"])

        if intent in _LOOKUP_INTENTS:
            found = db.find_bookings(conn, profile_id, name=name, status="active")
            return ActionOutcome(get_action_response(intent, slots, {"bookings": found}))
    except db.SlotTakenError:
        return ActionOutcome(
            "Sorry, that time is already taken, so I haven't saved it. "
            "What other time would work for you?", slot_taken=True)
    except Exception as e:  # noqa: BLE001 - never say "done" on a failed write
        return ActionOutcome(SORRY_NOT_SAVED, error=f"{type(e).__name__}: {e}")

    return ActionOutcome(get_action_response(intent, slots))
