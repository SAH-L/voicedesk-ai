"""TTS — cache policy and sentence splitting."""

from __future__ import annotations

import pytest

from core.tts import _MAX_CHARS, TTS, _is_cacheable


# ── the PII-on-disk regression ──────────────────────────────
@pytest.mark.parametrize("text", [
    "Done. You're booked for Monday at 3 PM, John Smith.",
    "Thank you, Priya Sharma. Your identity is verified.",
    "Your number is 555 123 4567.",
    "Welcome, Rahul Mehta!",
])
def test_caller_specific_phrases_are_never_cached(text):
    """Personalised responses were written to disk as audio, forever, for a
    near-zero hit rate."""
    assert _is_cacheable(text) is False


@pytest.mark.parametrize("text", [
    "Which day works best for you?",
    "One moment please.",
    "What time would you prefer?",
    "Hello! Welcome to Apex Medical Clinic. How can I help you today?",
])
def test_generic_phrases_are_cached(text):
    assert _is_cacheable(text) is True


def test_cache_can_be_disabled(monkeypatch):
    monkeypatch.setattr("config.cfg.tts.cache_enabled", False)
    assert _is_cacheable("One moment please.") is False


# ── sentence splitting ──────────────────────────────────────
def test_splits_on_sentence_boundaries():
    assert TTS._split_into_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]


def test_no_chunk_exceeds_the_xtts_limit():
    """XTTS is unstable past ~250 characters; a comma-less run used to pass
    straight through."""
    long_text = "word " * 200
    for chunk in TTS._split_into_sentences(long_text):
        assert len(chunk) <= _MAX_CHARS


def test_long_sentence_with_commas_splits_cleanly():
    text = ", ".join(["this is a reasonably long clause"] * 20)
    chunks = TTS._split_into_sentences(text)
    assert len(chunks) > 1
    assert all(len(c) <= _MAX_CHARS for c in chunks)


def test_empty_text_yields_nothing():
    assert TTS._split_into_sentences("") == []
    assert TTS._split_into_sentences("   ") == []


# ── macOS `say` fallback engine ─────────────────────────────
def test_say_engine_returns_float_audio(monkeypatch):
    import subprocess

    import numpy as np
    from scipy.io import wavfile

    from core.tts import SayTTS

    def fake_run(cmd, input=None, **kw):
        out = cmd[cmd.index("-o") + 1]
        wavfile.write(out, 22050, (np.ones(2205) * 3000).astype(np.int16))

    monkeypatch.setattr(subprocess, "run", fake_run)
    tts = SayTTS()
    tts.load()
    audio, sr, _ = tts.synthesize("Hello there.")
    assert sr == 22050 and audio.dtype == np.float32 and len(audio) == 2205
    assert 0 < audio.max() < 1


def test_say_failure_returns_empty_audio(monkeypatch):
    import subprocess

    from core.tts import SayTTS

    def boom(*a, **k):
        raise FileNotFoundError("say")

    monkeypatch.setattr(subprocess, "run", boom)
    tts = SayTTS()
    tts.load()
    audio, _, _ = tts.synthesize("Hello")
    assert len(audio) == 0


def test_make_tts_follows_the_engine_setting(monkeypatch):
    from core.tts import SayTTS, TTS, make_tts

    monkeypatch.setattr("config.cfg.tts.engine", "say")
    assert isinstance(make_tts(), SayTTS)
    monkeypatch.setattr("config.cfg.tts.engine", "xtts")
    assert type(make_tts()) is TTS


def test_say_engine_is_rejected_off_macos(monkeypatch):
    import sys

    from config import cfg

    monkeypatch.setattr(cfg.tts, "engine", "say")
    monkeypatch.setattr(sys, "platform", "linux")
    assert any("TTS_ENGINE" in i for i in cfg.validate())
    assert cfg.tts.engine == "xtts"
