"""Serial rate limiter for arXiv (≤ 1 request / 3 s)."""

from __future__ import annotations

import threading
import time


class RateLimiter:
    def __init__(self, min_interval_s: float = 3.0) -> None:
        self.min_interval_s = min_interval_s
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            gap = self.min_interval_s - (now - self._last)
            if gap > 0:
                time.sleep(gap)
            self._last = time.monotonic()


# Shared limiter for all arXiv HTTP calls in this process.
ARXIV_LIMITER = RateLimiter(min_interval_s=3.0)

# Milder limiter for allowlisted HTML doc seeds (Batch 3).
URL_LIMITER = RateLimiter(min_interval_s=0.5)
