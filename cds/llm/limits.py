"""Limits on how many explanations can be generated, so a public deployment cannot use up the API key's quota.

Two limits, both counted only for new answers (cached answers and failed requests are free):
  per visitor   CDS_AI_SESSION_LIMIT   explanations per browser session
  per day       CDS_AI_DAILY_LIMIT     explanations per day for the whole app (all visitors together)

Defaults: 3 per visitor and 40 per day on Streamlit Community Cloud; no limit when running on your own computer.
Set either variable to 0 to switch that limit off. On Streamlit Cloud, set them in the app's Settings → Secrets.
"""
from __future__ import annotations

import datetime as dt
import os
import threading

from . import config

CLOUD_DEFAULTS = {"session": 3, "daily": 40}


def _int_env(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, "").strip() or default))
    except ValueError:
        return default


def settings() -> dict:
    """{'session': n, 'daily': n}; 0 means no limit."""
    cloud = config.on_streamlit_cloud()
    return {"session": _int_env("CDS_AI_SESSION_LIMIT", CLOUD_DEFAULTS["session"] if cloud else 0),
            "daily": _int_env("CDS_AI_DAILY_LIMIT", CLOUD_DEFAULTS["daily"] if cloud else 0)}


class DailyCounter:
    """Shared by every visitor of one app process; resets at midnight (server time)."""

    def __init__(self):
        self.day, self.count, self._lock = None, 0, threading.Lock()

    def _roll(self, today: dt.date) -> None:
        if self.day != today:
            self.day, self.count = today, 0

    def used(self, today: dt.date | None = None) -> int:
        with self._lock:
            self._roll(today or dt.date.today())
            return self.count

    def add(self, today: dt.date | None = None) -> None:
        with self._lock:
            self._roll(today or dt.date.today())
            self.count += 1


def check(session_used: int, daily_used: int, limits: dict) -> tuple[bool, str]:
    """Whether one more explanation is allowed, and a sentence for the page."""
    if limits["daily"] and daily_used >= limits["daily"]:
        return False, (f"The daily limit of {limits['daily']} explanations for this demo has been reached. "
                       "It resets tomorrow; meanwhile everything else in the app works.")
    if limits["session"] and session_used >= limits["session"]:
        return False, (f"You have used all {limits['session']} explanations available per visitor in this demo. "
                       "Run the app on your own computer with your own Gemini key for unlimited explanations.")
    parts = []
    if limits["session"]:
        parts.append(f"{limits['session'] - session_used} of {limits['session']} explanations left for you")
    if limits["daily"]:
        parts.append(f"{limits['daily'] - daily_used} left today for all visitors")
    return True, ("Demo limits: " + "; ".join(parts) + ". Reused (cached) answers do not count.") if parts else ""


def counts_against_limit(result: dict) -> bool:
    """True for a new answer from the provider. Failures (busy model, timeout) and cached answers are not counted,
    so a visitor does not lose an explanation to a provider outage."""
    return bool(result.get("ok")) and not result.get("cached")
