"""Rolling-window rate limiting for LLM requests. No Streamlit dependency."""

import logging
import math
import os
import threading
import time
from collections import deque

logger = logging.getLogger(__name__)

DEFAULT_MAX_REQUESTS = 10
DEFAULT_WINDOW_SECONDS = 60


class RateLimitExceeded(Exception):
    """Raised before dispatch when a caller has used up its requests.

    ``str(exc)`` is a friendly message that is safe to show to the user.
    """

    def __init__(self, retry_after):
        self.retry_after = retry_after
        seconds = max(1, math.ceil(retry_after))
        if seconds < 120:
            wait = f"{seconds} second{'' if seconds == 1 else 's'}"
        else:
            wait = f"{math.ceil(seconds / 60)} minutes"
        super().__init__(f"You've sent a lot of requests. Please try again in about {wait}.")


class RateLimiter:
    """Allow at most ``max_requests`` per key in any ``window_seconds`` period."""

    def __init__(self, max_requests, window_seconds, clock=time.monotonic):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._requests = {}
        self._last_sweep = clock()

    def check(self, key):
        """Return ``(allowed, retry_after_seconds)``. Only allowed requests are recorded."""
        with self._lock:
            now = self._clock()
            if now - self._last_sweep >= self.window_seconds:
                self._sweep(now)
            timestamps = self._requests.setdefault(key, deque())
            while timestamps and now - timestamps[0] >= self.window_seconds:
                timestamps.popleft()
            if len(timestamps) >= self.max_requests:
                return False, timestamps[0] + self.window_seconds - now
            timestamps.append(now)
            return True, 0.0

    def _sweep(self, now):
        """Forget keys whose newest request has expired, so memory stays bounded."""
        self._requests = {
            key: timestamps for key, timestamps in self._requests.items()
            if now - timestamps[-1] < self.window_seconds
        }
        self._last_sweep = now


def _positive_int_env(name, default):
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        logger.warning("%s must be a positive whole number, got %r. Using %d.", name, raw, default)
        return default
    return value


_limiter = None
_limiter_lock = threading.Lock()


def get_limiter():
    """Return the process-wide limiter, built on first use so .env is already loaded."""
    global _limiter
    with _limiter_lock:
        if _limiter is None:
            _limiter = RateLimiter(
                _positive_int_env("RATE_LIMIT_MAX_REQUESTS", DEFAULT_MAX_REQUESTS),
                _positive_int_env("RATE_LIMIT_WINDOW_SECONDS", DEFAULT_WINDOW_SECONDS),
            )
        return _limiter
