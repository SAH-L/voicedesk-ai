"""
Server state — one active profile, one agent, optionally the voice loop.

A single lock wraps every turn, so text chat and voice never run a turn at
the same time. Reads of bookings / history use their own connections and are
never blocked by a slow LLM call.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

from config import cfg
from core import profile as profile_mod
from core.llm_agent import make_agent
from core.profile import Profile, ProfileError
from storage import db as storage

logger = logging.getLogger(__name__)


class StateError(Exception):
    """Something the caller can't fix by retrying; message is user-readable."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class AppState:
    def __init__(self, db_path=None, agent_factory: Optional[Callable] = None,
                 pipeline_factory: Optional[Callable] = None,
                 joint_loader: Optional[Callable] = None) -> None:
        self.db_path = db_path
        self.lock = threading.RLock()
        self.joint_nlu = None
        self.profile: Optional[Profile] = None
        self.agent = None
        self.started = False
        self.llm_failed = False          # did the last LLM-routed turn fail?

        self._custom_factory = agent_factory is not None
        self._agent_factory = agent_factory or self._default_agent
        self._pipeline_factory = pipeline_factory
        self._joint_loader = joint_loader or self._default_joint_loader
        self._pipeline = None
        self._voice_thread: Optional[threading.Thread] = None
        self._voice_lock = threading.Lock()
        self._stop_voice = threading.Event()

    # ── startup ─────────────────────────────────────────────
    def start(self, profile_id: str = profile_mod.DEFAULT_PROFILE) -> None:
        """Load the NLU model once, activate the default profile."""
        if self.started:
            return
        try:
            self.joint_nlu = self._joint_loader()
        except Exception as e:  # noqa: BLE001 - llm-mode profiles still work
            logger.error("Joint NLU not loaded: %s", e)
        try:
            self.activate(profile_id)
        except StateError as e:
            # No NLU model (e.g. offline, not downloaded): start on a profile
            # that does not need it, so hotel/college still work.
            fallback = next((p["id"] for p in self.profiles() if p["mode"] == "llm"), None)
            if fallback is None:
                raise
            logger.warning("%s Starting on '%s' instead.", e, fallback)
            self.activate(fallback)
        self.started = True

    @staticmethod
    def _default_joint_loader():
        from core.nlu.joint_nlu import JointNLU

        joint = JointNLU()
        joint.load(cfg.nlu.joint_nlu_model_path)
        return joint

    def _default_agent(self, profile: Profile, db):
        return make_agent(profile, db, joint_nlu=self.joint_nlu)

    def connect(self):
        """A fresh connection (for request threads)."""
        return storage.connect(self.db_path)

    # ── profiles ────────────────────────────────────────────
    def activate(self, profile_id: str) -> dict:
        """Switch profile: stop voice, build a fresh agent, restart voice."""
        try:
            profile = profile_mod.load_profile(profile_id)
        except ProfileError as e:
            raise StateError(str(e), 404 if "No profile" in str(e) else 400) from e
        if profile.mode == "nlu" and self.joint_nlu is None and not self._custom_factory:
            raise StateError("The NLU model is not loaded, so this profile can't run.", 503)

        was_running = self.voice_running
        if was_running:
            self.stop_voice()
        with self.lock:
            profile_mod.activate(profile)
            self.profile = profile
            self.agent = self._agent_factory(profile, self.connect())
            greeting = self.agent.greet()
            session_id = self.agent.session_id
        self.llm_failed = False
        if was_running:
            self.start_voice()
        return {"active": profile.id, "session_id": session_id, "greeting": greeting}

    def profiles(self) -> list[dict]:
        out = []
        for pid in profile_mod.profile_ids():
            try:
                p = profile_mod.load_profile(pid)
                out.append({"id": p.id, "name": p.name, "mode": p.mode,
                            "description": p.description,
                            "active": bool(self.profile and p.id == self.profile.id)})
            except ProfileError as e:
                out.append({"id": pid, "name": pid, "mode": "invalid",
                            "description": str(e), "active": False})
        return out

    # ── chat ────────────────────────────────────────────────
    def chat(self, text: str) -> dict:
        with self.lock:
            session_id = self.agent.session_id
            result = self.agent.handle_turn(text)
        d = result.debug
        if d.get("route") in ("llm", "rag_llm", "hybrid", "fallback"):
            self.llm_failed = bool(d.get("error"))
        return {"session_id": session_id, "reply": result.text, "filler": result.filler,
                "end_conversation": result.end_conversation, "debug": d}

    def reset_chat(self) -> dict:
        with self.lock:
            self.agent.reset()
            greeting = self.agent.greet()
            return {"session_id": self.agent.session_id, "greeting": greeting}

    # ── voice ───────────────────────────────────────────────
    @property
    def voice_running(self) -> bool:
        return self._voice_thread is not None and self._voice_thread.is_alive()

    def voice_status(self) -> dict:
        pl = self._pipeline
        state = getattr(pl, "state", "idle") if self.voice_running else "idle"
        return {"running": self.voice_running, "state": state,
                "session_id": self.agent.session_id if self.agent else None}

    def start_voice(self) -> dict:
        with self._voice_lock:
            if self.voice_running:
                return self.voice_status()
            if self._pipeline is None:
                factory = self._pipeline_factory or self._default_pipeline
                self._pipeline = factory()
            pl = self._pipeline
            pl.agent, pl.turn_lock = self.agent, self.lock
            with self.lock:
                self.agent.reset()          # a voice session is a new call
            self._stop_voice.clear()
            self._voice_thread = threading.Thread(
                target=self._voice_main, args=(pl,), name="voice", daemon=True)
            self._voice_thread.start()
        return self.voice_status()

    @staticmethod
    def _default_pipeline():
        from core.pipeline import VoicePipeline

        return VoicePipeline()

    def _voice_main(self, pl) -> None:
        try:
            if not pl.models_loaded:
                pl.state = "loading"
                pl.load_models()           # STT + TTS, first time only
            if not self._stop_voice.is_set():
                pl.run()
        except Exception:  # noqa: BLE001
            logger.exception("Voice loop crashed")
        finally:
            pl.state = "idle"

    def stop_voice(self) -> dict:
        with self._voice_lock:
            self._stop_voice.set()
            if self._pipeline is not None:
                self._pipeline.stop()
            thread = self._voice_thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=10)
        return self.voice_status()

    # ── status ──────────────────────────────────────────────
    def llm_status(self) -> str:
        key = cfg.llm.api_key
        if not key or key == "your-api-key-here":
            return "no_key"
        return "offline" if self.llm_failed else "ok"
