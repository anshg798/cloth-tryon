"""
Simple in-memory rate limiter middleware.
Uses a sliding-window counter per client IP.
For production, swap this out for Redis-backed rate limiting.
"""

import time
import logging
from collections import defaultdict, deque

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("virtual-tryon.ratelimit")


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Sliding-window rate limiter.

    Parameters
    ----------
    requests_per_minute : int
        Maximum number of requests allowed per IP per 60-second window.
    """

    def __init__(self, app, requests_per_minute: int = 20):
        super().__init__(app)
        self.rpm = requests_per_minute
        self.window = 60  # seconds
        # { ip: deque of timestamps }
        self._hits: dict[str, deque] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next):
        # Skip rate-limit for health and docs endpoints
        if request.url.path in ("/health", "/", "/docs", "/redoc", "/openapi.json"):
            return await call_next(request)

        client_ip = self._get_ip(request)
        now = time.monotonic()
        window_start = now - self.window

        hits = self._hits[client_ip]

        # Remove timestamps outside the window
        while hits and hits[0] < window_start:
            hits.popleft()

        if len(hits) >= self.rpm:
            retry_after = int(self.window - (now - hits[0])) + 1
            logger.warning(f"Rate limit exceeded for {client_ip}")
            return Response(
                content='{"error":"Rate limit exceeded","status_code":429}',
                status_code=429,
                media_type="application/json",
                headers={"Retry-After": str(retry_after)},
            )

        hits.append(now)
        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self.rpm)
        response.headers["X-RateLimit-Remaining"] = str(self.rpm - len(hits))
        return response

    @staticmethod
    def _get_ip(request: Request) -> str:
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
        if request.client:
            return request.client.host
        return "unknown"
