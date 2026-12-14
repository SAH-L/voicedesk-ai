"""
Local API for the web UI — binds to 127.0.0.1 only, no auth (local demo).

Simple polling, no WebSockets. See docs/steps/05-api.md for the endpoint list.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.state import AppState, StateError
from core import profile as profile_mod
from core.profile import ProfileError
from storage import db as storage

logger = logging.getLogger(__name__)

_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"


def create_app(state: Optional[AppState] = None) -> FastAPI:
    state = state or AppState()

    @asynccontextmanager
    async def lifespan(_app):
        if not state.started:
            state.start()
        yield
        if state.voice_running:
            state.stop_voice()

    app = FastAPI(title="Voice agent", lifespan=lifespan)
    app.state.app_state = state
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def _local_pages_only(req: Request, call_next):
        """Other websites open in the same browser must not drive the agent."""
        origin = req.headers.get("origin")
        if origin and urlsplit(origin).hostname not in ("localhost", "127.0.0.1"):
            return JSONResponse({"error": "Requests from other sites are not allowed."},
                                status_code=403)
        return await call_next(req)

    # ── errors: always {"error": "message"} ─────────────────
    @app.exception_handler(StateError)
    async def _state_error(_req, exc: StateError):
        return JSONResponse({"error": str(exc)}, status_code=exc.status)

    @app.exception_handler(HTTPException)
    async def _http_error(_req, exc: HTTPException):
        return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_req, exc: RequestValidationError):
        return JSONResponse({"error": "Invalid request: " + "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())},
            status_code=422)

    @app.exception_handler(Exception)
    async def _unexpected(_req, exc: Exception):
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse({"error": "Something went wrong on the server."}, status_code=500)

    def active_id() -> str:
        return state.profile.id if state.profile else profile_mod.DEFAULT_PROFILE

    def read_db(fn):
        conn = state.connect()
        try:
            return fn(conn)
        finally:
            conn.close()

    # ── profiles ────────────────────────────────────────────
    @app.get("/api/profiles")
    def list_profiles():
        return state.profiles()

    @app.get("/api/profiles/{profile_id}")
    def get_profile(profile_id: str):
        try:
            return profile_mod.load_profile(profile_id).to_dict()
        except ProfileError as e:
            raise HTTPException(404 if "No profile" in str(e) else 400, str(e))

    @app.put("/api/profiles/{profile_id}")
    def put_profile(profile_id: str, data: dict = Body(...)):
        if data.get("id") != profile_id:
            raise HTTPException(400, f"id in the body must be '{profile_id}'")
        try:
            profile = profile_mod.save_profile(data)
        except ProfileError as e:
            raise HTTPException(400, str(e))
        if state.profile and state.profile.id == profile_id:
            state.activate(profile_id)
        return profile.to_dict()

    @app.post("/api/profiles/{profile_id}/activate")
    def activate(profile_id: str):
        return state.activate(profile_id)

    # ── chat ────────────────────────────────────────────────
    @app.post("/api/chat/reset")
    def chat_reset():
        return state.reset_chat()

    @app.post("/api/chat")
    def chat(body: dict = Body(...)):
        text = str(body.get("text") or "").strip()
        if not text:
            raise HTTPException(400, "text is required")
        return state.chat(text)

    # ── voice ───────────────────────────────────────────────
    @app.post("/api/voice/start")
    def voice_start():
        return state.start_voice()

    @app.post("/api/voice/stop")
    def voice_stop():
        return state.stop_voice()

    @app.get("/api/voice/status")
    def voice_status():
        return state.voice_status()

    # ── bookings and history ────────────────────────────────
    @app.get("/api/bookings")
    def bookings(profile: Optional[str] = None, status: Optional[str] = None):
        return read_db(lambda c: storage.find_bookings(
            c, profile or active_id(), status=status))

    @app.post("/api/bookings/{ref}/cancel")
    def cancel(ref: str, profile: Optional[str] = None):
        found = read_db(lambda c: storage.cancel_booking(c, profile or active_id(), ref=ref))
        if not found:
            raise HTTPException(404, f"No active booking {ref} for this profile.")
        return found

    @app.get("/api/sessions")
    def sessions(profile: Optional[str] = None):
        return read_db(lambda c: storage.list_sessions(c, profile))

    @app.get("/api/sessions/{session_id}/messages")
    def messages(session_id: str):
        return read_db(lambda c: storage.get_messages(c, session_id))

    # ── status ──────────────────────────────────────────────
    @app.get("/api/status")
    def status():
        return {"profile": active_id(), "llm": state.llm_status(),
                "nlu_loaded": state.joint_nlu is not None,
                "voice_running": state.voice_running}

    if _DIST.exists():
        app.mount("/", StaticFiles(directory=_DIST, html=True), name="ui")
    return app
