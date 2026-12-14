"""
Business profiles — everything business-specific lives in profiles/<id>.json.

One profile is active at a time. `activate()` points the rest of the code
(cfg.business, the entity store, templates, the LLM prompt) at it. To switch
profile: `activate(new)` and build a fresh agent.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from config import cfg

PROFILES_DIR = Path(__file__).resolve().parent.parent / "profiles"
DEFAULT_PROFILE = "clinic"

_DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
_ID_RE = re.compile(r"^[a-z0-9_-]+$")
# nlu: trained model only; llm: Gemini only; hybrid: the trained model informs Gemini
_MODES = ("nlu", "llm", "hybrid")


class ProfileError(ValueError):
    """A profile file is missing or invalid. The message says what to fix."""


@dataclass
class Profile:
    id: str
    name: str
    mode: str = "nlu"
    agent_name: str = "the assistant"
    role: str = "receptionist"
    description: str = ""
    address: str = ""
    phone: str = ""
    hours: dict = field(default_factory=lambda: {
        "open": 9, "close": 17, "days": ["mon", "tue", "wed", "thu", "fri"]})
    max_days_ahead: int = 180
    greetings: list = field(default_factory=list)
    goodbyes: list = field(default_factory=list)
    help: list = field(default_factory=list)
    out_of_domain: list = field(default_factory=list)
    facts: list = field(default_factory=list)
    faqs: list = field(default_factory=list)
    catalog: list = field(default_factory=list)
    booking: dict = field(default_factory=lambda: {
        "label": "booking", "item_type": "service",
        "fields": ["item", "date", "time", "name", "phone"]})

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def open_days(self) -> tuple[int, ...]:
        return tuple(_DAYS.index(d) for d in self.hours["days"])

    def fmt(self, template: str) -> str:
        """Fill {name}, {agent_name}, {address} in profile text."""
        return (template.replace("{name}", self.name)
                        .replace("{agent_name}", self.agent_name)
                        .replace("{address}", self.address))


# ── validation ──────────────────────────────────────────────
def _check_str_list(where: str, value) -> None:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ProfileError(f"{where} must be a list of text lines")


def parse_profile(data, source: str = "profile") -> Profile:
    """Validate a profile dict and build a Profile. Raises ProfileError."""
    def err(msg: str):
        raise ProfileError(f"{source}: {msg}")

    if not isinstance(data, dict):
        err("must be a JSON object")
    for key in ("id", "name", "mode"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            err(f"{key} is required")
    if not _ID_RE.match(data["id"]):
        err("id may only contain a-z, 0-9, '-' and '_'")
    if data["mode"] not in _MODES:
        err(f"mode must be one of {', '.join(_MODES)}")

    hours = data.get("hours")
    if not isinstance(hours, dict):
        err("hours is required (open, close, days)")
    o, c = hours.get("open"), hours.get("close")
    if not isinstance(o, int) or isinstance(o, bool) or not 0 <= o <= 23:
        err("hours.open must be 0-23")
    if not isinstance(c, int) or isinstance(c, bool) or not 1 <= c <= 24:
        err("hours.close must be 1-24")
    if c <= o:
        err("hours.close must be after hours.open")
    days = hours.get("days")
    if not isinstance(days, list) or not days or any(d not in _DAYS for d in days):
        err(f"hours.days must be a non-empty list of {', '.join(_DAYS)}")

    mda = data.get("max_days_ahead", 180)
    if not isinstance(mda, int) or isinstance(mda, bool) or mda < 1:
        err("max_days_ahead must be a positive number")

    for key in ("greetings", "goodbyes", "help", "out_of_domain", "facts"):
        if key in data:
            try:
                _check_str_list(key, data[key])
            except ProfileError as e:
                err(str(e))

    faqs = data.get("faqs", [])
    if not isinstance(faqs, list) or not all(
            isinstance(f, dict) and isinstance(f.get("q"), str)
            and isinstance(f.get("a"), str) for f in faqs):
        err("faqs must be a list of {\"q\": ..., \"a\": ...}")

    catalog = data.get("catalog", [])
    if not isinstance(catalog, list):
        err("catalog must be a list")
    for i, item in enumerate(catalog):
        if not isinstance(item, dict):
            err(f"catalog[{i}] must be an object")
        for key in ("type", "id", "name"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                err(f"catalog[{i}].{key} is required")
        if "aliases" in item and not (
                isinstance(item["aliases"], list)
                and all(isinstance(a, str) for a in item["aliases"])):
            err(f"catalog[{i}].aliases must be a list of text")

    booking = data.get("booking")
    if booking is not None:
        if not isinstance(booking, dict) or not isinstance(booking.get("fields", []), list):
            err("booking must be an object with a 'fields' list")
        dt = booking.get("default_time")
        if dt is not None and not (isinstance(dt, str) and re.fullmatch(r"\d{2}:\d{2}", dt)):
            err("booking.default_time must look like 12:00")

    known = set(Profile.__dataclass_fields__)
    unknown = sorted(set(data) - known)
    if unknown:
        err(f"unknown field(s): {', '.join(unknown)}")

    return Profile(**{k: v for k, v in data.items()})


# ── loading ─────────────────────────────────────────────────
def _path(profile_id: str) -> Path:
    if not _ID_RE.match(profile_id or ""):
        raise ProfileError(f"'{profile_id}' is not a valid profile id")
    return PROFILES_DIR / f"{profile_id}.json"


def load_profile(profile_id: str) -> Profile:
    path = _path(profile_id)
    if not path.exists():
        raise ProfileError(f"No profile '{profile_id}'. Available: {', '.join(profile_ids())}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ProfileError(f"{path.name}: not valid JSON ({e.msg} at line {e.lineno})") from e
    profile = parse_profile(data, source=path.name)
    if profile.id != profile_id:
        raise ProfileError(f"{path.name}: id '{profile.id}' must match the file name")
    return profile


def profile_ids() -> list[str]:
    return sorted(p.stem for p in PROFILES_DIR.glob("*.json"))


def list_profiles() -> list[Profile]:
    return [load_profile(pid) for pid in profile_ids()]


def save_profile(data: dict) -> Profile:
    """Validate and write profiles/<id>.json. The file is untouched on error."""
    profile = parse_profile(data, source=f"{data.get('id', 'profile')}.json"
                            if isinstance(data, dict) else "profile")
    path = _path(profile.id)
    path.write_text(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return profile


# ── activation ──────────────────────────────────────────────
_active: Optional[Profile] = None


def activate(profile: Profile) -> None:
    global _active
    from core.nlu.entities import entity_store

    b = cfg.business
    b.name = profile.name
    b.address = profile.address
    b.hours_start = profile.hours["open"]
    b.hours_end = profile.hours["close"]
    b.open_days = profile.open_days
    b.max_booking_days_ahead = profile.max_days_ahead
    entity_store.load(profile.catalog)
    _active = profile


def active() -> Profile:
    """The active profile; loads the default one on first use."""
    if _active is None:
        activate(load_profile(DEFAULT_PROFILE))
    return _active
