"""Profiles — loading, validation, activation."""

from __future__ import annotations

import json

import pytest

from config import cfg
from core import profile as profile_mod
from core.profile import ProfileError, activate, load_profile, parse_profile
from core.nlu.entities import entity_store
from core.response_templates import get_greeting


def _clinic_dict() -> dict:
    return json.loads((profile_mod.PROFILES_DIR / "clinic.json").read_text())


def test_clinic_loads():
    p = load_profile("clinic")
    assert p.mode == "hybrid"
    assert len([c for c in p.catalog if c["type"] == "doctor"]) == 3
    assert len([c for c in p.catalog if c["type"] == "service"]) == 17


def test_broken_hours_give_a_readable_error():
    data = _clinic_dict()
    data["hours"]["open"] = 99
    with pytest.raises(ProfileError, match="hours.open must be 0-23"):
        parse_profile(data, source="clinic.json")


def test_unknown_field_is_a_typo_error():
    data = _clinic_dict()
    data["greeting"] = ["hi"]
    with pytest.raises(ProfileError, match="unknown field"):
        parse_profile(data, source="clinic.json")


def test_bad_json_and_unknown_id(tmp_path, monkeypatch):
    monkeypatch.setattr(profile_mod, "PROFILES_DIR", tmp_path)
    (tmp_path / "bad.json").write_text("{ nope")
    with pytest.raises(ProfileError, match="not valid JSON"):
        load_profile("bad")
    with pytest.raises(ProfileError, match="Available"):
        load_profile("missing")
    with pytest.raises(ProfileError):
        load_profile("../etc/passwd")


def test_activate_updates_business_and_catalog():
    data = _clinic_dict()
    data.update(id="demo", name="Demo Place", address="1 Test Rd", mode="llm")
    data["hours"] = {"open": 10, "close": 20, "days": ["mon", "sat"]}
    data["catalog"] = [{"type": "room", "id": "R1", "name": "Suite"}]
    try:
        activate(parse_profile(data))
        assert cfg.business.name == "Demo Place"
        assert (cfg.business.hours_start, cfg.business.hours_end) == (10, 20)
        assert cfg.business.open_days == (0, 5)
        assert entity_store.items("room")[0]["name"] == "Suite"
        assert entity_store.resolve_doctor("jones") is None
        assert "Demo Place" in get_greeting()
    finally:
        activate(load_profile("clinic"))
    assert entity_store.resolve_doctor("jones")["canonical_name"] == "Dr. Jones"


def test_greeting_uses_the_profile_name():
    assert "Apex Medical Clinic" in get_greeting()


def test_save_profile_rejects_invalid_and_keeps_file(tmp_path, monkeypatch):
    good = _clinic_dict()
    monkeypatch.setattr(profile_mod, "PROFILES_DIR", tmp_path)
    profile_mod.save_profile(good)
    before = (tmp_path / "clinic.json").read_text()
    bad = dict(good, mode="weird")
    with pytest.raises(ProfileError):
        profile_mod.save_profile(bad)
    assert (tmp_path / "clinic.json").read_text() == before
