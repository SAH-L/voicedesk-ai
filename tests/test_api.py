"""API server — FastAPI TestClient with a fake model and a fake voice pipeline."""

from __future__ import annotations

import json
import shutil
import threading

import pytest
from fastapi.testclient import TestClient

from app.server import create_app
from app.state import AppState
from core import profile as profile_mod
from core.llm import StepResult
from core.llm_agent import LLMAgent
from core.profile import activate, load_profile


class FakeModel:
    def step(self, system_prompt, contents, tools=None):
        return StepResult(text="Fake reply.")


class FakePipeline:
    models_loaded = True

    def __init__(self):
        self.state, self.agent, self.turn_lock = "idle", None, None
        self._stop = threading.Event()

    def run(self):
        self._stop.clear()          # like the real pipeline, runnable again after stop
        self.agent.greet()
        self.state = "listening"
        self._stop.wait(5)
        self.state = "idle"

    def stop(self):
        self._stop.set()


@pytest.fixture
def client(tmp_path, monkeypatch):
    profiles = tmp_path / "profiles"
    shutil.copytree(profile_mod.PROFILES_DIR, profiles)
    monkeypatch.setattr(profile_mod, "PROFILES_DIR", profiles)

    def factory(profile, db):
        return LLMAgent(profile, db=db, llm=FakeModel())

    state = AppState(db_path=tmp_path / "t.db", agent_factory=factory,
                     pipeline_factory=FakePipeline, joint_loader=lambda: object())
    state.start()
    with TestClient(create_app(state)) as c:
        c.state = state
        c.profiles_dir = profiles
        yield c
    state.stop_voice()
    activate(load_profile("clinic"))


def test_status_and_profiles(client):
    s = client.get("/api/status").json()
    assert s["profile"] == "clinic" and s["voice_running"] is False
    ids = {p["id"]: p for p in client.get("/api/profiles").json()}
    assert set(ids) >= {"clinic", "hotel", "college"} and ids["clinic"]["active"]
    assert client.get("/api/profiles/hotel").json()["name"] == "Seaview Residency"
    r = client.get("/api/profiles/nope")
    assert r.status_code == 404 and "error" in r.json()


def test_chat_round_trip_saves_two_messages(client):
    r = client.post("/api/chat", json={"text": "hello there"})
    body = r.json()
    assert r.status_code == 200 and body["reply"] == "Fake reply."
    assert {"session_id", "filler", "end_conversation", "debug"} <= set(body)
    msgs = client.get(f"/api/sessions/{body['session_id']}/messages").json()
    assert [m["role"] for m in msgs][-2:] == ["user", "agent"]
    assert msgs[-1]["debug"]["route"] == "llm"
    assert any(s["session_id"] == body["session_id"] for s in client.get("/api/sessions").json())


def test_chat_rejects_empty_text_and_reset_makes_new_session(client):
    r = client.post("/api/chat", json={"text": "  "})
    assert r.status_code == 400 and r.json() == {"error": "text is required"}
    first = client.post("/api/chat/reset").json()
    second = client.post("/api/chat/reset").json()
    assert first["session_id"] != second["session_id"] and second["greeting"]


def test_activate_switches_profile_and_greeting(client):
    r = client.post("/api/profiles/hotel/activate").json()
    assert r["active"] == "hotel" and "Seaview Residency" in r["greeting"]
    assert client.get("/api/status").json()["profile"] == "hotel"
    assert client.post("/api/profiles/nope/activate").status_code == 404


def test_put_broken_profile_is_400_and_file_unchanged(client):
    path = client.profiles_dir / "clinic.json"
    before = path.read_text()
    bad = json.loads(before)
    bad["hours"]["open"] = 99
    r = client.put("/api/profiles/clinic", json=bad)
    assert r.status_code == 400 and "hours.open must be 0-23" in r.json()["error"]
    assert path.read_text() == before


def test_put_valid_profile_writes_and_reactivates(client):
    data = json.loads((client.profiles_dir / "clinic.json").read_text())
    data["description"] = "Edited."
    old_session = client.state.agent.session_id
    assert client.put("/api/profiles/clinic", json=data).status_code == 200
    assert json.loads((client.profiles_dir / "clinic.json").read_text())["description"] == "Edited."
    assert client.state.agent.session_id != old_session
    assert client.put("/api/profiles/hotel", json=data).status_code == 400   # id mismatch


def test_bookings_are_filtered_by_profile_and_can_be_cancelled(client):
    from storage import db

    conn = client.state.connect()
    clinic = db.create_booking(conn, "clinic", "Asha", "Dental", "2030-01-07", "10:00")
    db.create_booking(conn, "hotel", "Meera", "Suite", "2030-01-07", "12:00")
    conn.close()

    assert [b["name"] for b in client.get("/api/bookings").json()] == ["Asha"]
    assert [b["name"] for b in client.get("/api/bookings?profile=hotel").json()] == ["Meera"]

    assert client.post(f"/api/bookings/{clinic['ref']}/cancel?profile=hotel").status_code == 404
    r = client.post(f"/api/bookings/{clinic['ref']}/cancel")
    assert r.json()["status"] == "cancelled"
    assert client.get("/api/bookings?status=active").json() == []


def test_voice_start_stop_status(client):
    assert client.get("/api/voice/status").json()["running"] is False
    started = client.post("/api/voice/start").json()
    assert started["running"] is True
    for _ in range(50):                       # wait for the fake loop to be listening
        if client.get("/api/voice/status").json()["state"] == "listening":
            break
        threading.Event().wait(0.05)
    status = client.get("/api/voice/status").json()
    assert status["state"] == "listening" and status["session_id"]
    assert client.get("/api/status").json()["voice_running"] is True
    assert client.post("/api/voice/stop").json()["running"] is False


def test_switching_profile_restarts_voice(client):
    client.post("/api/voice/start")
    r = client.post("/api/profiles/college/activate")
    assert r.json()["active"] == "college"
    assert client.get("/api/voice/status").json()["running"] is True
    client.post("/api/voice/stop")


def test_server_starts_without_the_nlu_model(tmp_path, monkeypatch):
    """Without the NLU model the hybrid clinic runs on the LLM alone."""
    profiles = tmp_path / "profiles"
    shutil.copytree(profile_mod.PROFILES_DIR, profiles)
    monkeypatch.setattr(profile_mod, "PROFILES_DIR", profiles)

    def no_model():
        raise RuntimeError("model not downloaded")

    state = AppState(db_path=tmp_path / "t.db", joint_loader=no_model)
    state.start()
    try:
        assert state.profile.id == "clinic" and state.joint_nlu is None
        assert type(state.agent) is LLMAgent
    finally:
        activate(load_profile("clinic"))


def test_other_websites_cannot_drive_the_agent(client):
    r = client.post("/api/voice/start", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403 and "error" in r.json()
    assert client.get("/api/voice/status").json()["running"] is False
    ok = client.post("/api/chat", json={"text": "hi"}, headers={"Origin": "http://localhost:5173"})
    assert ok.status_code == 200
