"""
Slot normalisers — date, time, phone and service.

Regex + dateutil helpers that turn the joint NLU's raw slot spans (and raw
text, as a fallback) into canonical values: ISO dates, 24h times, 10-digit
phone numbers and catalogue service names.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from typing import Optional

from dateutil import parser as dateutil_parser

from config import cfg

logger = logging.getLogger(__name__)


# ── Date patterns ───────────────────────────────────────────
# NOTE: ordered longest-first at match time. "day after tomorrow" contains
# "tomorrow" as a substring, so a naive dict scan resolved it to +1 day.
_RELATIVE_DATES = {
    "day after tomorrow": 2,
    "the day after tomorrow": 2,
    "next week": 7,
    "tomorrow": 1,
    "today": 0,
    "tonight": 0,
}

_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|"
    "november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)
_MONTH_NAME_RE = re.compile(rf'\b(?:{_MONTHS})\b', re.IGNORECASE)

_NUMERIC_DATE_RE = re.compile(r'\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b')

# Only these shapes are allowed to reach dateutil's fuzzy parser.
_DATE_TOKEN_RE = re.compile(
    r'\b(?:'
    rf'\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTHS})'          # 15 March
    rf'|(?:{_MONTHS})\s+\d{{1,2}}(?:st|nd|rd|th)?'                    # March 15
    r'|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?'                          # 3/14, 3-14-26
    r'|\d{4}-\d{2}-\d{2}'                                           # 2026-08-19
    r')\b',
    re.IGNORECASE,
)

_DAY_NAMES = {
    "monday": 0, "tuesday": 1, "wednesday": 2,
    "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
}

# ── Time patterns ───────────────────────────────────────────
_TIME_12H_RE = re.compile(
    r'\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)\b', re.IGNORECASE
)
_TIME_24H_RE = re.compile(r'\b([01]?\d|2[0-3]):([0-5]\d)\b')
_TIME_OCLOCK_RE = re.compile(r'\b(\d{1,2})\s*o\'?\s?clock\b', re.IGNORECASE)
_MORNING_HINT_RE = re.compile(r'\b(morning|a\.?m\.?)\b', re.IGNORECASE)
_EVENING_HINT_RE = re.compile(r'\b(afternoon|evening|night|p\.?m\.?)\b', re.IGNORECASE)

# ── Phone patterns ──────────────────────────────────────────
# Requires a full 10-digit (optionally +1 prefixed) number. The previous
# pattern made the area code optional, so it matched any bare 7 digits.
_PHONE_RE = re.compile(
    r'(?:\+?1[-.\s]?)?'
    r'\(?\d{3}\)?[-.\s]?'
    r'\d{3}[-.\s]?'
    r'\d{4}(?!\d)'
)
_SPOKEN_DIGITS = {
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}

# ── Service catalogue ───────────────────────────────────────
# Matched on WORD BOUNDARIES. The old substring scan turned "examine" into
# "exam", "repair the trim" into "repair", and "check up on my booking" into
# a booked check-up.
_SERVICES = [
    # Dental
    "dental checkup", "dental cleaning", "teeth cleaning", "teeth whitening",
    "root canal", "dental filling", "dental crown", "dental",
    # Medical
    "general checkup", "annual physical", "physical exam", "consultation",
    "checkup", "check-up", "check up", "follow-up", "follow up", "followup",
    "eye exam", "vision test", "eye test", "blood test", "blood work", "lab work",
    "x-ray", "xray", "ct scan", "mri", "ultrasound",
    "vaccination", "vaccine", "flu shot", "immunization",
    "initial visit", "new patient",
    # Specialties (these are what the joint model was trained on)
    "cardiology", "dermatology", "pediatrics", "paediatrics", "orthopedics",
    "orthopaedics", "neurology", "ophthalmology", "psychiatry",
    "gastroenterology", "gynecology", "gynaecology", "ent",
    # Practitioner nouns — callers routinely name the doctor, not the
    # specialty ("change it to cardiologist"). The entity store maps these
    # onto the canonical service.
    "cardiologist", "dermatologist", "pediatrician", "paediatrician",
    "orthopedist", "orthopaedist", "neurologist", "ophthalmologist",
    "optometrist", "psychiatrist", "psychologist", "gastroenterologist",
    "gynecologist", "gynaecologist", "dentist", "dentistry",
]
# Precompiled longest-first so "dental checkup" wins over "dental".
_SERVICE_RES = [
    (s, re.compile(r'(?<!\w)' + re.escape(s).replace(r'\ ', r'[\s-]') + r'(?!\w)', re.IGNORECASE))
    for s in sorted(_SERVICES, key=len, reverse=True)
]

# A catalogue hit immediately followed by these words is phrasal-verb usage
# ("check up ON my booking"), not a service name.
_SERVICE_VERB_SUFFIX_RE = re.compile(r'\s+(?:on|with|about)\b', re.IGNORECASE)


# ── Extractors ──────────────────────────────────────────────
def _resolve_weekday(text_lower: str, today) -> Optional[tuple[str, float]]:
    """Resolve 'Monday' / 'next Monday' / 'this Friday' to a concrete date.

    'Monday' means the next upcoming Monday (never today's date in the past).
    'next Monday' means that same day — NOT a week further. The old code added
    7 on top of the roll-forward, landing a full week late.
    """
    for day_name, weekday in _DAY_NAMES.items():
        if not re.search(rf'\b{day_name}\b', text_lower):
            continue

        days_ahead = (weekday - today.weekday()) % 7
        if days_ahead == 0:
            # Same weekday as today → assume next week's occurrence.
            days_ahead = 7

        # "next Monday" only shifts an extra week when today IS that weekday
        # would otherwise be ambiguous; the common English reading of
        # "next Monday" is simply the upcoming Monday.
        if re.search(rf'\bweek\s+(?:after|from)\b.*\b{day_name}\b', text_lower):
            days_ahead += 7

        return ((today + timedelta(days=days_ahead)).isoformat(), 0.9)
    return None


def _extract_date(text: str) -> Optional[tuple[str, float]]:
    """Extract and normalise a date to YYYY-MM-DD. Never returns a past date."""
    if not text:
        return None
    text_lower = text.lower()
    today = datetime.now().date()

    # Relative keywords, longest phrase first ("day after tomorrow" before "tomorrow").
    for keyword in sorted(_RELATIVE_DATES, key=len, reverse=True):
        if re.search(rf'(?<!\w){re.escape(keyword)}(?!\w)', text_lower):
            return ((today + timedelta(days=_RELATIVE_DATES[keyword])).isoformat(), 0.95)

    weekday_hit = _resolve_weekday(text_lower, today)
    if weekday_hit:
        return weekday_hit

    # dateutil fuzzy parsing — only when the text contains a real calendar
    # token. Unconstrained fuzzy parsing turned "I want 2 appointments" into a
    # date, so the trigger is restricted to month names and explicit numeric
    # date formats.
    if not _DATE_TOKEN_RE.search(text_lower):
        return None

    try:
        parsed = dateutil_parser.parse(text, fuzzy=True, default=datetime.now())
    except (ValueError, OverflowError, TypeError):
        return None

    parsed_date = parsed.date()
    if parsed_date >= today:
        return (parsed_date.isoformat(), 0.8)

    # The date landed in the past. dateutil defaults missing components to
    # "now", so "March 15" in August means next March, and "the 5th" late in
    # the month means next month. Roll forward on the coarsest missing unit.
    from dateutil.relativedelta import relativedelta

    # An explicit month (name or numeric M/D) means the user meant next year;
    # a bare day-of-month ("the 5th") means next month.
    has_explicit_month = bool(
        _MONTH_NAME_RE.search(text_lower) or _NUMERIC_DATE_RE.search(text_lower)
    )
    try:
        rolled = parsed_date + (relativedelta(years=1) if has_explicit_month
                                else relativedelta(months=1))
    except Exception:
        return None

    if rolled < today:
        logger.debug(f"Date {parsed_date.isoformat()} is in the past — ignoring")
        return None

    # Range validation deliberately lives in guardrails, not here: an
    # out-of-range date should produce a spoken explanation ("that's further
    # ahead than we book"), not a silently dropped slot.
    return (rolled.isoformat(), 0.65)


def _extract_time(text: str) -> Optional[tuple[str, float]]:
    """Extract and normalise a time to HH:MM (24h)."""
    if not text:
        return None

    m = _TIME_12H_RE.search(text)
    if m:
        hour, minute = int(m.group(1)), int(m.group(2) or 0)
        ampm = m.group(3).lower().replace('.', '')
        if not 1 <= hour <= 12 or minute > 59:
            return None
        if ampm == "pm" and hour != 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        return (f"{hour:02d}:{minute:02d}", 0.95)

    m = _TIME_24H_RE.search(text)
    if m:
        return (f"{int(m.group(1)):02d}:{int(m.group(2)):02d}", 0.9)

    # "X o'clock" — resolve AM/PM from surrounding words, then from business
    # hours, instead of the old arbitrary "1-7 means PM" rule which made
    # "7 o'clock" 19:00 (always outside opening hours) but "8 o'clock" 08:00.
    m = _TIME_OCLOCK_RE.search(text)
    if m:
        hour = int(m.group(1))
        if not 1 <= hour <= 12:
            return None
        if _EVENING_HINT_RE.search(text) and hour != 12:
            hour += 12
        elif _MORNING_HINT_RE.search(text):
            pass
        elif hour < cfg.business.hours_start and hour + 12 < cfg.business.hours_end:
            # e.g. "3 o'clock" with hours 8-18 → 15:00
            hour += 12
        return (f"{hour:02d}:00", 0.85)

    # Natural-language windows, clamped into opening hours so they can never
    # produce a time the guardrails must immediately reject.
    text_lower = text.lower()
    open_s, open_e = cfg.business.hours_start, cfg.business.hours_end
    windows = {
        "first thing": open_s,
        "early morning": open_s,
        "morning": max(9, open_s),
        "noon": 12,
        "midday": 12,
        "lunchtime": 12,
        "early afternoon": 13,
        "afternoon": 14,
        "late afternoon": 16,
        "evening": min(17, open_e - 1),
        "tonight": min(17, open_e - 1),
        "night": min(17, open_e - 1),
        "end of day": open_e - 1,
    }
    for keyword in sorted(windows, key=len, reverse=True):
        if re.search(rf'(?<!\w){re.escape(keyword)}(?!\w)', text_lower):
            hour = min(max(windows[keyword], open_s), open_e - 1)
            return (f"{hour:02d}:00", 0.75)

    return None


def _digits_from_spoken(text: str) -> str:
    """Convert spoken digit words to digits ('five five five' → '555')."""
    out = []
    for tok in re.findall(r"[a-z]+|\d", text.lower()):
        if tok.isdigit():
            out.append(tok)
        elif tok in _SPOKEN_DIGITS:
            out.append(_SPOKEN_DIGITS[tok])
    return "".join(out)


def _extract_phone(text: str) -> Optional[tuple[str, float]]:
    """Extract a 10-digit phone number, including spoken-digit form."""
    m = _PHONE_RE.search(text)
    if m:
        digits = re.sub(r'\D', '', m.group())
        if len(digits) >= 10:
            return (digits[-10:], 0.95)

    spoken = _digits_from_spoken(text)
    if len(spoken) >= 10:
        return (spoken[-10:], 0.85)
    return None


def _extract_service(text: str) -> Optional[tuple[str, float]]:
    """Extract a service type using word-boundary matching."""
    for service, pattern in _SERVICE_RES:
        m = pattern.search(text)
        if not m:
            continue
        # "check up on my booking" / "follow up on that" are status queries,
        # not service requests.
        if _SERVICE_VERB_SUFFIX_RE.match(text[m.end():]):
            continue
        return (service, 0.85)
    return None

