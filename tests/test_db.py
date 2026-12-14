"""SQLite storage."""

from __future__ import annotations

import pytest

from storage import db


@pytest.fixture
def conn():
    return db.connect(":memory:")


def test_create_find_cancel(conn):
    b = db.create_booking(conn, "clinic", "John Smith", "Dental", "2030-01-07", "15:00",
                          notes={"doctor": "Dr. Jones"})
    assert b["ref"].startswith("R-") and len(b["ref"]) == 6
    assert b["notes"] == {"doctor": "Dr. Jones"}
    assert db.find_bookings(conn, "clinic", name="john smith")[0]["ref"] == b["ref"]

    cancelled = db.cancel_booking(conn, "clinic", name="JOHN SMITH")
    assert cancelled["status"] == "cancelled"
    assert db.find_bookings(conn, "clinic", name="John Smith", status="active") == []
    assert db.find_bookings(conn, "clinic", status="cancelled")[0]["ref"] == b["ref"]
    assert db.cancel_booking(conn, "clinic", name="John Smith") is None


def test_profiles_are_isolated(conn):
    b = db.create_booking(conn, "clinic", "Asha", "Dental", "2030-01-07", "10:00")
    assert db.find_bookings(conn, "hotel") == []
    assert db.find_bookings(conn, "hotel", name="Asha") == []
    assert db.cancel_booking(conn, "hotel", ref=b["ref"]) is None
    assert db.update_booking(conn, "hotel", b["ref"], time="11:00") is None
    assert db.find_bookings(conn, "clinic")[0]["status"] == "active"


def test_unknown_name_returns_none(conn):
    assert db.cancel_booking(conn, "clinic", name="Nobody") is None
    assert db.update_booking(conn, "clinic", "Nobody", time="10:00") is None
    assert db.find_bookings(conn, "clinic", name="Nobody") == []
    assert db.cancel_booking(conn, "clinic") is None


def test_update_by_name_and_ref_merges_notes(conn):
    b = db.create_booking(conn, "clinic", "Asha", "Dental", "2030-01-07", "10:00",
                          notes={"doctor": "Dr. Jones"})
    u = db.update_booking(conn, "clinic", "asha", time="11:30", notes={"x": 1})
    assert u["time"] == "11:30" and u["notes"] == {"doctor": "Dr. Jones", "x": 1}
    u = db.update_booking(conn, "clinic", b["ref"], date="2030-02-04")
    assert u["date"] == "2030-02-04"
    with pytest.raises(ValueError):
        db.update_booking(conn, "clinic", b["ref"], status="cancelled")


def test_messages_and_sessions(conn):
    db.add_message(conn, "s1", "clinic", "user", "hello")
    db.add_message(conn, "s1", "clinic", "agent", "hi", debug={"route": "direct"})
    db.add_message(conn, "s2", "hotel", "user", "room?")
    assert [m["role"] for m in db.get_messages(conn, "s1")] == ["user", "agent"]
    assert db.get_messages(conn, "s1")[1]["debug"] == {"route": "direct"}
    sessions = db.list_sessions(conn, "clinic")
    assert len(sessions) == 1 and sessions[0]["turns"] == 1 and sessions[0]["last_text"] == "hi"
    assert len(db.list_sessions(conn)) == 2


def test_seed_demo_data_is_idempotent(conn):
    assert db.seed_demo_data(conn) > 0
    assert db.seed_demo_data(conn) == 0


def test_reset_demo_data_clears_everything_first(conn):
    db.create_booking(conn, "clinic", "Old Name", "Dental", "2030-01-07", "10:00")
    db.add_message(conn, "s1", "clinic", "user", "hello")
    db.reset_demo_data(conn)
    assert db.find_bookings(conn, "clinic", name="Old Name") == []
    assert db.list_sessions(conn) == []
    assert len(db.find_bookings(conn, "hotel")) > 0


def test_same_slot_cannot_be_booked_twice(conn):
    db.create_booking(conn, "clinic", "Asha", "Dental", "2030-01-07", "10:00")
    with pytest.raises(db.SlotTakenError):
        db.create_booking(conn, "clinic", "Ravi", "Dental", "2030-01-07", "10:00")
    db.create_booking(conn, "hotel", "Ravi", "Dental", "2030-01-07", "10:00")   # other profile ok
    db.cancel_booking(conn, "clinic", name="Asha")
    db.create_booking(conn, "clinic", "Ravi", "Dental", "2030-01-07", "10:00")  # freed by cancel


def test_greeting_only_sessions_are_hidden(conn):
    db.add_message(conn, "s1", "clinic", "agent", "Hello!")
    assert db.list_sessions(conn) == []


def test_doctor_decides_the_clash(conn):
    def book(name, item, doctor, time="10:00"):
        return db.create_booking(conn, "clinic", name, item, "2030-01-07", time, notes={"doctor": doctor})

    book("A", "Dental", "Dr. Smith")
    with pytest.raises(db.SlotTakenError):
        book("B", "Vaccination", "Dr. Smith")      # one doctor, two services
    book("C", "Dental", "Dr. Jones")               # same service, another doctor


def test_hotel_stays_may_not_overlap(conn):
    def stay(name, day, nights):
        return db.create_booking(conn, "hotel", name, "Suite", day, "12:00", notes={"nights": nights})

    stay("A", "2030-01-07", 3)
    for day, nights in (("2030-01-08", 1), ("2030-01-06", 2), ("2030-01-07", 3)):
        with pytest.raises(db.SlotTakenError):
            stay("B", day, nights)
    stay("B", "2030-01-10", 1)                     # arrives the day A leaves
    stay("C", "2030-01-06", 1)                     # leaves the day A arrives


def test_update_may_not_move_onto_a_taken_slot(conn):
    db.create_booking(conn, "clinic", "Asha", "Dental", "2030-01-07", "10:00")
    b = db.create_booking(conn, "clinic", "Ravi", "Dental", "2030-01-07", "11:00")
    with pytest.raises(db.SlotTakenError):
        db.update_booking(conn, "clinic", b["ref"], time="10:00")
    assert db.get_booking(conn, "clinic", b["ref"])["time"] == "11:00"
    assert db.update_booking(conn, "clinic", b["ref"], time="11:00")     # not its own clash
