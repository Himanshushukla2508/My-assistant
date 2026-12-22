"""Understand deadlines written in everyday words.

The language model is not reliable with dates (it may not even know today's
date), so the model passes the user's words ("next Friday 5pm") and this code
works out the real date. Common phrases are handled by simple rules below;
anything else ("25 Dec", "in 2 hours") goes to the dateparser library.

Rules worth knowing:
- No time given           -> 23:59 that day (end of day).
- Time only ("5pm")       -> today, or tomorrow if that time has passed.
- "Friday" / "this Friday" -> the coming Friday (today if today is Friday).
- "next Friday"           -> the coming Friday, never today.
- "next week"             -> next Monday.
"""

import calendar
import re
from datetime import date, datetime, time, timedelta

DEFAULT_DUE_TIME = time(23, 59)

_EMPTY = {"", "none", "null", "no", "n/a", "na", "-", "no deadline", "no due date", "never", "nothing", "remove", "clear"}

_WEEKDAYS = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}
_WEEKDAY_PATTERN = "|".join(sorted(_WEEKDAYS, key=len, reverse=True))
_NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                 "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}

_TIME_12H = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)(?![a-z])")
_TIME_24H = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_TIME_WORDS = {
    "end of the day": time(18, 0),
    "end of day": time(18, 0),
    "eod": time(18, 0),
    "midnight": time(23, 59),
    "noon": time(12, 0),
    "midday": time(12, 0),
    "morning": time(9, 0),
    "afternoon": time(14, 0),
    "evening": time(18, 0),
    "tonight": time(20, 0),
}
_FILLERS = re.compile(r"\b(at|by|on|before|until|till|due|the|around|about)\b")


def is_empty_due(text: object) -> bool:
    """True when the user means "no deadline"."""
    if text is None:
        return True
    return " ".join(str(text).lower().split()) in _EMPTY


def _extract_time(s: str) -> time | None:
    """Find a time of day: "5pm", "5:30 pm", "17:00", "noon", "evening"... or None."""
    match = _TIME_12H.search(s)
    if match:
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        if not 1 <= hour <= 12 or minute > 59:
            return None
        is_pm = match.group(3).startswith("p")
        if hour == 12:
            hour = 12 if is_pm else 0
        elif is_pm:
            hour += 12
        return time(hour, minute)
    match = _TIME_24H.search(s)
    if match:
        return time(int(match.group(1)), int(match.group(2)))
    for phrase, value in _TIME_WORDS.items():  # longest phrases are listed first
        if re.search(rf"\b{re.escape(phrase)}\b", s):
            return value
    return None


def _remove_time(s: str) -> str:
    """The same text without its time words, so only the date part is left."""
    s = _TIME_12H.sub(" ", s)
    s = _TIME_24H.sub(" ", s)
    for phrase in _TIME_WORDS:
        s = re.sub(rf"\b{re.escape(phrase)}\b", " ", s)
    return " ".join(s.split())


def _add_months(day: date, months: int) -> date:
    """Move a date by whole months (31 Jan + 1 month = 28 or 29 Feb)."""
    index = day.month - 1 + months
    year, month = day.year + index // 12, index % 12 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def _extract_date(s: str, today: date) -> date | None:
    """Find a date with our simple rules ("tomorrow", "next friday", "in 3 days"...) or None."""
    match = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", s)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError:
            return None
    if re.search(r"\bday after tomorrow\b", s):
        return today + timedelta(days=2)
    if re.search(r"\b(tomorrow|tomorow|tmrw|tmr)\b", s):
        return today + timedelta(days=1)
    if re.search(r"\b(today|tonight|eod|end of (the )?day)\b", s):
        return today

    match = re.search(r"\bin\s+(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+(days?|weeks?|months?)\b", s)
    if match:
        raw = match.group(1)
        amount = int(raw) if raw.isdigit() else _NUMBER_WORDS[raw]
        unit = match.group(2)
        if unit.startswith("day"):
            return today + timedelta(days=amount)
        if unit.startswith("week"):
            return today + timedelta(weeks=amount)
        return _add_months(today, amount)

    if re.search(r"\b(end of (the )?week|eow)\b", s):
        return today + timedelta(days=(4 - today.weekday()) % 7)  # Friday
    if re.search(r"\b(this )?weekend\b", s):
        return today + timedelta(days=(5 - today.weekday()) % 7)  # Saturday
    if re.search(r"\bnext week\b", s):
        return today + timedelta(days=7 - today.weekday())  # next Monday
    if re.search(r"\b(end of (the )?month|eom)\b", s):
        return date(today.year, today.month, calendar.monthrange(today.year, today.month)[1])
    if re.search(r"\bnext month\b", s):
        return _add_months(today.replace(day=1), 1)

    match = re.search(rf"\b(?:(next|this|coming)\s+)?({_WEEKDAY_PATTERN})\b", s)
    if match:
        delta = (_WEEKDAYS[match.group(2)] - today.weekday()) % 7
        if match.group(1) in ("next", "coming") and delta == 0:
            delta = 7
        return today + timedelta(days=delta)
    return None


def _dateparser(text: str, now: datetime, date_order: str) -> datetime | None:
    """Ask the dateparser library about phrases our rules do not know ("25 Dec")."""
    try:
        import dateparser
    except ImportError:
        return None
    try:
        return dateparser.parse(
            text,
            languages=["en"],
            settings={
                "PREFER_DATES_FROM": "future",
                "RELATIVE_BASE": now,
                "DATE_ORDER": date_order,
                "RETURN_AS_TIMEZONE_AWARE": False,
            },
        )
    except Exception:
        return None


def parse_due(text: str | None, now: datetime | None = None, date_order: str = "DMY") -> datetime | None:
    """Turn words like "tomorrow 5pm" into a datetime. Returns None if there is no date."""
    if is_empty_due(text):
        return None
    now = now or datetime.now()
    s = " ".join(str(text).lower().split())
    s = re.sub(r"(\d{4}-\d{1,2}-\d{1,2})t(\d)", r"\1 \2", s)  # ISO "2026-12-18T17:00"
    s = re.sub(r"^(?:due\s+)?(?:by|before|on|at|until|till|due)\s+", "", s)

    when_time = _extract_time(s)
    when_date = _extract_date(s, now.date())

    if when_date is None:
        rest = _FILLERS.sub(" ", _remove_time(s)).strip()
        if re.search(r"[a-z0-9]", rest):  # something besides a time is left: try the library
            parsed = _dateparser(rest, now, date_order)
            if parsed is not None:
                when_date = parsed.date()
                if when_time is None and re.search(r"\b(hours?|hrs?|minutes?|mins?)\b", rest):
                    when_time = parsed.time().replace(second=0, microsecond=0)

    if when_date is None and when_time is None:
        return None
    if when_date is None:
        assert when_time is not None
        candidate = datetime.combine(now.date(), when_time)
        return candidate if candidate > now else candidate + timedelta(days=1)
    return datetime.combine(when_date, when_time or DEFAULT_DUE_TIME)


def format_due(due: datetime | None, now: datetime | None = None) -> str:
    """Show a deadline in a friendly way: "today 17:00", "tomorrow", "Fri 18 Dec"."""
    if due is None:
        return "no deadline"
    now = now or datetime.now()
    days = (due.date() - now.date()).days
    if days == 0:
        label = "today"
    elif days == 1:
        label = "tomorrow"
    elif days == -1:
        label = "yesterday"
    elif due.year != now.year:
        label = due.strftime("%d %b %Y")
    else:
        label = due.strftime("%a %d %b")
    if due.time() == DEFAULT_DUE_TIME:
        return label
    return f"{label} {due.strftime('%H:%M')}"
