"""
SQLite storage — bookings and conversation history.

Small functions, no ORM. Every query filters by profile_id, so one business
never sees another's data. Timestamps are UTC ISO strings.
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "agent.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bookings (
  id          INTEGER PRIMARY KEY,
  ref         TEXT UNIQUE NOT NULL,
  profile_id  TEXT NOT NULL,
  name        TEXT NOT NULL,
  phone       TEXT,
  item        TEXT,
  date        TEXT,
  time        TEXT,
  notes       TEXT,
  status      TEXT NOT NULL DEFAULT 'active',
  created_at  TEXT NOT NULL,
  updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
  id          INTEGER PRIMARY KEY,
  session_id  TEXT NOT NULL,
  profile_id  TEXT NOT NULL,
  role        TEXT NOT NULL,
  text        TEXT NOT NULL,
  debug       TEXT,
  created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bookings_profile ON bookings(profile_id, status);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
"""

_REF_RE = re.compile(r"^R-\d{4}$", re.IGNORECASE)
_UPDATABLE = ("name", "phone", "item", "date", "time")


class SlotTakenError(ValueError):
    """The booking would clash with another active one."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path=None) -> sqlite3.Connection:
    """Open (and create if needed) the database. `:memory:` works for tests."""
    path = str(path) if path is not None else str(DEFAULT_PATH)
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    if path != ":memory:":
        conn.execute("PRAGMA journal_mode=WAL")   # the API reads while the agent writes
    conn.executescript(_SCHEMA)
    return conn


def _booking(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["notes"] = json.loads(d["notes"]) if d.get("notes") else {}
    return d


def _new_ref(conn) -> str:
    for _ in range(50):
        ref = f"R-{random.randint(0, 9999):04d}"
        if not conn.execute("SELECT 1 FROM bookings WHERE ref = ?", (ref,)).fetchone():
            return ref
    raise RuntimeError("could not allocate a booking reference")


# ── bookings ────────────────────────────────────────────────
def create_booking(conn, profile_id, name, item, date, time, phone=None, notes=None) -> dict:
    if not name or not str(name).strip():
        raise ValueError("a booking needs a name")
    if slot_taken(conn, profile_id, item, date, time, notes=notes):
        raise SlotTakenError(f"{item} on {date} at {time} is already booked")
    now = _now()
    ref = _new_ref(conn)
    with conn:
        conn.execute(
            "INSERT INTO bookings (ref, profile_id, name, phone, item, date, time, notes,"
            " status, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,'active',?,?)",
            (ref, profile_id, str(name).strip(), phone, item, date, time,
             json.dumps(notes) if notes else None, now, now),
        )
    return get_booking(conn, profile_id, ref)


def slot_taken(conn, profile_id, item, date, time, notes=None, exclude_ref=None) -> bool:
    """True if this booking would clash with an active one.

    * stays (notes has `nights`): the same item on overlapping nights
    * with a doctor: that doctor at that time, whatever the service; two
      different doctors never clash
    * otherwise: the same item at the same date and time
    """
    if not (item and date and time):
        return False
    notes = notes or {}
    for b in find_bookings(conn, profile_id, status="active"):
        if exclude_ref and b["ref"] == exclude_ref:
            continue
        if notes.get("nights") or b["notes"].get("nights"):
            if b["item"] == item and _stays_overlap(date, notes, b):
                return True
            continue
        if (b["date"], b["time"]) != (date, time):
            continue
        mine, theirs = notes.get("doctor"), b["notes"].get("doctor")
        if mine and theirs:
            if mine == theirs:
                return True
        elif b["item"] == item:
            return True
    return False


def _stays_overlap(date, notes, other) -> bool:
    def span(d, n):
        start = datetime.strptime(d, "%Y-%m-%d").date()
        return start, start + timedelta(days=int(n.get("nights") or 1))

    if not other["date"]:
        return False
    (a1, a2), (b1, b2) = span(date, notes), span(other["date"], other["notes"])
    return a1 < b2 and b1 < a2


def get_booking(conn, profile_id, ref) -> Optional[dict]:
    row = conn.execute(
        "SELECT * FROM bookings WHERE profile_id = ? AND ref = ? COLLATE NOCASE",
        (profile_id, ref)).fetchone()
    return _booking(row) if row else None


def find_bookings(conn, profile_id, name=None, status=None) -> list[dict]:
    sql, args = "SELECT * FROM bookings WHERE profile_id = ?", [profile_id]
    if name:
        sql += " AND name = ? COLLATE NOCASE"
        args.append(str(name).strip())
    if status:
        sql += " AND status = ?"
        args.append(status)
    sql += " ORDER BY id DESC"
    return [_booking(r) for r in conn.execute(sql, args).fetchall()]


def _newest_active(conn, profile_id, ref=None, name=None) -> Optional[dict]:
    if ref:
        b = get_booking(conn, profile_id, ref)
        return b if b and b["status"] == "active" else None
    if name:
        found = find_bookings(conn, profile_id, name=name, status="active")
        return found[0] if found else None
    return None


def cancel_booking(conn, profile_id, ref=None, name=None) -> Optional[dict]:
    """Cancel the booking with this ref, or the newest active one for this name."""
    b = _newest_active(conn, profile_id, ref, name)
    if not b:
        return None
    with conn:
        conn.execute("UPDATE bookings SET status='cancelled', updated_at=? WHERE id=?",
                     (_now(), b["id"]))
    return get_booking(conn, profile_id, b["ref"])


def update_booking(conn, profile_id, ref_or_name, **changes) -> Optional[dict]:
    """Change fields of the newest active booking. `notes` is merged, not replaced."""
    ident = str(ref_or_name or "").strip()
    b = (_newest_active(conn, profile_id, ref=ident) if _REF_RE.match(ident)
         else _newest_active(conn, profile_id, name=ident))
    if not b:
        return None
    merged = {**b, **{k: v for k, v in changes.items() if k != "notes"},
              "notes": {**b["notes"], **(changes.get("notes") or {})}}
    if slot_taken(conn, profile_id, merged["item"], merged["date"], merged["time"],
                  notes=merged["notes"], exclude_ref=b["ref"]):
        raise SlotTakenError(f"{merged['item']} on {merged['date']} at {merged['time']} is taken")
    sets, args = [], []
    for key, value in changes.items():
        if key in _UPDATABLE:
            sets.append(f"{key} = ?")
            args.append(value)
        elif key == "notes" and isinstance(value, dict):
            sets.append("notes = ?")
            args.append(json.dumps({**b["notes"], **value}))
        else:
            raise ValueError(f"cannot update '{key}'")
    if sets:
        with conn:
            conn.execute(f"UPDATE bookings SET {', '.join(sets)}, updated_at = ? WHERE id = ?",
                         (*args, _now(), b["id"]))
    return get_booking(conn, profile_id, b["ref"])


# ── messages / history ──────────────────────────────────────
def add_message(conn, session_id, profile_id, role, text, debug=None) -> None:
    with conn:
        conn.execute(
            "INSERT INTO messages (session_id, profile_id, role, text, debug, created_at)"
            " VALUES (?,?,?,?,?,?)",
            (session_id, profile_id, role, text,
             json.dumps(debug, default=str) if debug is not None else None, _now()),
        )


def list_sessions(conn, profile_id=None) -> list[dict]:
    sql = (
        "SELECT session_id, profile_id, MIN(created_at) AS started_at,"
        " SUM(role = 'user') AS turns, MAX(id) AS last_id FROM messages"
    )
    args = []
    if profile_id:
        sql += " WHERE profile_id = ?"
        args.append(profile_id)
    # Sessions with only a greeting (page loads, profile switches) are not conversations.
    sql += " GROUP BY session_id, profile_id HAVING SUM(role = 'user') > 0 ORDER BY last_id DESC"
    out = []
    for r in conn.execute(sql, args).fetchall():
        last = conn.execute("SELECT text FROM messages WHERE id = ?", (r["last_id"],)).fetchone()
        out.append({"session_id": r["session_id"], "profile_id": r["profile_id"],
                    "started_at": r["started_at"], "turns": r["turns"] or 0,
                    "last_text": last["text"] if last else ""})
    return out


def get_messages(conn, session_id) -> list[dict]:
    rows = conn.execute(
        "SELECT role, text, debug, created_at FROM messages WHERE session_id = ? ORDER BY id",
        (session_id,)).fetchall()
    return [{"role": r["role"], "text": r["text"],
             "debug": json.loads(r["debug"]) if r["debug"] else None,
             "created_at": r["created_at"]} for r in rows]


# ── demo data ───────────────────────────────────────────────
def seed_demo_data(conn) -> int:
    """Add a few fictional bookings per profile. Skips profiles that have some."""
    today = datetime.now().date()

    def day(n):
        d = today + timedelta(days=n)
        while d.weekday() > 4:
            d += timedelta(days=1)
        return d.isoformat()

    demo = {
        "clinic": [("Asha Rao", "General Checkup", day(2), "10:00", {"doctor": "Dr. Kulkarni"}),
                   ("Vikram Shah", "Cardiology", day(4), "15:00", {"doctor": "Dr. Jones"})],
        "hotel": [("Meera Nair", "Deluxe", day(10), "12:00", {"nights": 2, "guests": 2}),
                  ("Rohan Das", "Suite", day(20), "12:00", {"nights": 3, "guests": 4})],
        "college": [("Kabir Mehta", "Campus tour", day(3), "11:00", {}),
                    ("Ananya Iyer", "Admission counselling", day(5), "14:00", {})],
    }
    added = 0
    for pid, rows in demo.items():
        if find_bookings(conn, pid):
            continue
        for name, item, date, time, notes in rows:
            create_booking(conn, pid, name, item, date, time, notes=notes)
            added += 1
    return added


def reset_demo_data(conn) -> int:
    """Wipe all bookings and conversation history, then add the demo bookings."""
    with conn:
        conn.execute("DELETE FROM bookings")
        conn.execute("DELETE FROM messages")
    return seed_demo_data(conn)
