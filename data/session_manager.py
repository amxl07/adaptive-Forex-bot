"""
Forex session manager — filters trading to active London/NY hours.
"""
import logging
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger('session_manager')


class SessionManager:
    """
    Manages forex trading session windows.

    Sessions (UTC):
        - Asian:   00:00 - 08:00
        - London:  08:00 - 16:00
        - New York: 13:00 - 22:00
        - Overlap: 13:00 - 17:00 (London + NY)

    Default: only trade during London + NY (08:00 - 22:00 UTC).
    """

    def __init__(
        self,
        session_start: int = 8,
        session_end: int = 22,
        overlap_start: int = 13,
        overlap_end: int = 17,
        prefer_overlap: bool = True,
    ):
        self.session_start = session_start
        self.session_end = session_end
        self.overlap_start = overlap_start
        self.overlap_end = overlap_end
        self.prefer_overlap = prefer_overlap

    def can_trade(self, dt: Optional[datetime] = None) -> bool:
        """Check if current time is within the active trading session."""
        if dt is None:
            dt = datetime.now(timezone.utc)
        hour = dt.hour
        return self.session_start <= hour < self.session_end

    def is_overlap(self, dt: Optional[datetime] = None) -> bool:
        """Check if current time is during London/NY overlap."""
        if dt is None:
            dt = datetime.now(timezone.utc)
        hour = dt.hour
        return self.overlap_start <= hour < self.overlap_end

    def current_session(self, dt: Optional[datetime] = None) -> str:
        """Return the name of the current session."""
        if dt is None:
            dt = datetime.now(timezone.utc)
        hour = dt.hour

        if self.overlap_start <= hour < self.overlap_end:
            return "London+NY Overlap"
        elif 8 <= hour < 16:
            return "London"
        elif 13 <= hour < 22:
            return "New York"
        elif 0 <= hour < 8:
            return "Asian"
        else:
            return "Closed"

    def is_weekend(self, dt: Optional[datetime] = None) -> bool:
        """Check if it's a weekend (no trading)."""
        if dt is None:
            dt = datetime.now(timezone.utc)
        # Markets close Friday ~22:00 UTC, open Sunday ~22:00 UTC
        return dt.weekday() >= 5  # Saturday=5, Sunday=6
