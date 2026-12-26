"""Hourly caps on live model calls, for servers that anyone can reach."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from threading import Lock

WINDOW_S = 3600.0


class LiveCallLimiter:
    """Count live calls per visitor and in total over the last hour; a limit of 0 means none.

    Counts live in this process. A serverless host can run several copies and restart them, so
    this slows abuse down but is not a hard ceiling. The provider's own quota is.
    """

    def __init__(
        self, per_visitor: int, total: int, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.per_visitor = per_visitor
        self.total = total
        self._clock = clock
        self._calls: deque[tuple[float, str]] = deque()
        self._lock = Lock()

    def try_spend(self, visitor: str, calls: int) -> str | None:
        """Record `calls` and return None, or return why they are refused."""
        if not self.per_visitor and not self.total:
            return None
        with self._lock:
            now = self._clock()
            while self._calls and now - self._calls[0][0] >= WINDOW_S:
                self._calls.popleft()
            used = sum(1 for _, who in self._calls if who == visitor)
            if self.per_visitor and used + calls > self.per_visitor:
                return "You've reached this demo's hourly limit for live answers."
            if self.total and len(self._calls) + calls > self.total:
                return "This demo has reached its hourly limit for live answers."
            self._calls.extend((now, visitor) for _ in range(calls))
        return None
