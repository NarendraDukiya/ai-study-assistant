"""In-memory sliding-window rate limit per client IP.

Good enough for one API process; several processes would need a shared store (e.g. Redis).
"""

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from api.config import get_settings


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_s: float = 60.0) -> None:
        self.limit, self.window_s = limit, window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> tuple[bool, float]:
        """(allowed, seconds until the next request would be allowed)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= now - self.window_s:
                q.popleft()
            if len(q) >= self.limit:
                return False, q[0] + self.window_s - now
            q.append(now)
            return True, 0.0


_limiter: SlidingWindowLimiter | None = None


def rate_limit(request: Request) -> None:
    """FastAPI dependency: 429 when the client exceeds settings.rate_limit_per_min."""
    global _limiter
    limit = get_settings().rate_limit_per_min
    if limit <= 0:
        return
    if _limiter is None or _limiter.limit != limit:
        _limiter = SlidingWindowLimiter(limit)
    client = request.client.host if request.client else "unknown"
    ok, retry_after = _limiter.allow(client)
    if not ok:
        raise HTTPException(
            429,
            f"rate limit: {limit} requests per minute",
            headers={"Retry-After": str(int(retry_after) + 1)},
        )
