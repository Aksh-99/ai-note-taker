"""Monitoring for the web API: request logs, latency, error rate (Step 8.2).

Three questions a running service should be able to answer:
    1. What happened?     One log line per request, as JSON.
    2. Is it slow?        Latency percentiles (p50, p95) per endpoint.
    3. Is it broken?      Error rate: the share of requests that ended in 5xx.

The pieces:
    - `RequestMetrics` keeps the counts in memory. GET /metrics shows them.
    - `MonitoringMiddleware` wraps the whole app. It sees every request go in
      and every reply come out, so no endpoint has to time itself.
    - `JsonLogFormatter` + `configure_logging` write logs as one JSON object
      per line, which log viewers (and `jq`) can filter without regexes.

What is deliberately NOT logged: query strings, uploaded file names, request
bodies, client addresses and the ids inside URLs. We log the route's
template ("/jobs/{job_id}") instead of the real path. That protects privacy,
and it keeps the number of distinct endpoints small: one row per route rather
than one row per job ever uploaded (the "cardinality" problem).

Why in memory, and not Prometheus or a paid service? A single free container
needs no extra service to run. The cost is that request counts reset when the
server restarts; job counts do not, since they come from the files on disk.

No FastAPI imports here: the middleware speaks plain ASGI (explained below).
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
import uuid
from collections import Counter, deque
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from typing import Any

from notetaker.jobs import Job

request_logger = logging.getLogger("notetaker.requests")

# How many recent requests the percentiles and recent error rate look at.
# A cap keeps memory constant however long the server runs.
WINDOW = 1000

# Automated probes: Docker calls /health every few seconds. Counting them
# would swamp the real traffic and make the error rate look better than it
# is, so they are skipped unless they fail.
QUIET_PATHS = frozenset({"/health", "/metrics"})

# Label for requests that match no API route (404s from bots scanning for
# /wp-login.php and the like, plus FastAPI's own /docs pages).
OTHER_ROUTE = "(other)"


def percentile(values: Iterable[float], q: float) -> float | None:
    """The q-th percentile (0 to 100) by the nearest-rank method.

    Sort the n values and take the one at position ceil(q/100 * n), counting
    from 1. The answer is always a latency that really happened, never an
    average of two. None if there are no values.

    Why percentiles and not the mean? Latencies are skewed: 99 requests at
    10 ms and one at 10 s have a mean of 110 ms, which describes nobody.
    p50 says what is typical and p95 how bad the slow tail is.
    """
    ordered = sorted(values)
    if not ordered:
        return None
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def _rate(part: int, whole: int) -> float:
    """part / whole, or 0.0 when nothing has happened yet."""
    return round(part / whole, 4) if whole else 0.0


class RequestMetrics:
    """Thread-safe request counts, latencies and error rates."""

    def __init__(
        self, window: int = WINDOW, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._window = window
        # `clock` is injected so tests can control time. monotonic() only
        # ever moves forward, unlike the wall clock, which can be adjusted.
        self._clock = clock
        self._started = clock()
        # The middleware records on the event-loop thread while /metrics reads
        # on a worker thread, so every access holds this lock.
        self._lock = threading.Lock()
        # {"GET /jobs": Counter({200: 12, 404: 1})}
        self._statuses: dict[str, Counter[int]] = {}
        # The last `window` latencies of each route. A deque with maxlen
        # drops its oldest entry by itself when full (a "ring buffer").
        self._latencies: dict[str, deque[float]] = {}
        # Was each of the last `window` requests (any route) a server error?
        self._recent_errors: deque[bool] = deque(maxlen=window)

    def record(self, route: str, status: int, ms: float) -> None:
        """Count one finished request."""
        with self._lock:
            self._statuses.setdefault(route, Counter())[status] += 1
            self._latencies.setdefault(route, deque(maxlen=self._window)).append(ms)
            self._recent_errors.append(status >= 500)

    def snapshot(self) -> dict[str, Any]:
        """Everything so far as a plain dict, ready to be sent as JSON.

        Only 5xx replies count as errors: those are the server's fault. A 4xx
        (a wrong id, an unsupported file) is the client's mistake, so it is
        reported separately and does not raise the error rate.
        """
        with self._lock:
            # Copy quickly under the lock, do the sorting after releasing it.
            statuses = {route: Counter(c) for route, c in self._statuses.items()}
            latencies = {route: list(d) for route, d in self._latencies.items()}
            recent = list(self._recent_errors)
            uptime = self._clock() - self._started

        total: Counter[int] = Counter()
        routes = {}
        for route in sorted(statuses):
            total += statuses[route]
            routes[route] = _summary(statuses[route], latencies[route])
        everything = [ms for values in latencies.values() for ms in values]
        return {
            "uptime_seconds": round(uptime, 1),
            "requests": {
                **_summary(total, everything),
                "recent_error_rate": _rate(sum(recent), len(recent)),
            },
            "routes": routes,
        }


def _summary(statuses: Counter[int], latencies: list[float]) -> dict[str, Any]:
    count = sum(statuses.values())
    errors = sum(n for status, n in statuses.items() if status >= 500)
    return {
        "count": count,
        "client_errors": sum(n for s, n in statuses.items() if 400 <= s < 500),
        "server_errors": errors,
        "error_rate": _rate(errors, count),
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "max": max(latencies, default=None),
        },
    }


def job_summary(jobs: Iterable[Job]) -> dict[str, Any]:
    """Job counts by status, and the share of finished jobs that failed.

    Request metrics alone would miss a broken Whisper: the upload still gets
    its quick 202 reply, and the failure only happens later on a worker.
    """
    counts = Counter(job.status for job in jobs)
    finished = counts["done"] + counts["failed"]
    return {
        **{name: counts[name] for name in ("queued", "running", "done", "failed")},
        "failure_rate": _rate(counts["failed"], finished),
    }


class MonitoringMiddleware:
    """Time, count and log every HTTP request.

    ASGI in one paragraph: a Python web app is an async function called with
    three things. `scope` is a dict describing the request, `receive` fetches
    the request body, and `send` is called with pieces of the reply: first a
    "http.response.start" message (status code and headers), then one or more
    "http.response.body" messages. Middleware is an app that wraps another
    app. Ours passes the inner app its own `send`, which peeks at the start
    message on its way out.

    Starlette's simpler `BaseHTTPMiddleware` is avoided on purpose: the Gradio
    page streams live updates, and plain ASGI passes a stream straight through.

    Latency here means time to first byte: from the request arriving to the
    reply starting. For a normal endpoint that is the whole wait. For Gradio's
    update streams, which stay open for minutes by design, timing to the end
    would make a healthy page look terribly slow.
    """

    def __init__(
        self,
        app: Any,
        metrics: RequestMetrics,
        ui_path: str | None = None,
    ) -> None:
        self.app = app
        self.metrics = metrics
        self.ui_path = ui_path

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":  # e.g. server startup events, websockets
            await self.app(scope, receive, send)
            return

        # Saved now because the router may edit the scope further in.
        path, method = scope["path"], scope["method"]
        # A short id, also returned in a header, so one reply a user reports
        # can be matched to its log line.
        request_id = uuid.uuid4().hex[:12]
        start = time.perf_counter()
        status: int | None = None
        ms: float | None = None

        async def send_and_watch(message: dict) -> None:
            nonlocal status, ms
            if message["type"] == "http.response.start":
                status = message["status"]
                ms = (time.perf_counter() - start) * 1000
                # ASGI headers are (name, value) pairs of bytes. Build a new
                # message rather than editing the inner app's own.
                headers = [
                    *message.get("headers", []),
                    (b"x-request-id", request_id.encode()),
                ]
                message = {**message, "headers": headers}
            await send(message)

        crash: str | None = None
        try:
            await self.app(scope, receive, send_and_watch)
        except Exception as error:
            # An unhandled bug. Note it, then let it carry on up: Starlette
            # turns it into the 500 reply and uvicorn logs the traceback.
            crash = type(error).__name__
            raise
        finally:
            # `finally` runs on success, on a crash and on cancellation alike.
            if ms is None:
                ms = (time.perf_counter() - start) * 1000
            # A crash is a 500 even if a 200 reply had already started.
            # Otherwise no status means the client hung up before the reply
            # began; nginx's 499 code for that is not the server's fault.
            final = 500 if crash else (status or 499)
            if path not in QUIET_PATHS or final >= 500:
                self._record(
                    f"{method} {self._route(scope, path)}",
                    final,
                    round(ms, 1),
                    request_id,
                    crash,
                )

    def _route(self, scope: dict, path: str) -> str:
        """The route template for this request, e.g. "/jobs/{job_id}"."""
        # The web page makes dozens of kinds of internal requests (scripts,
        # fonts, update streams); they are all shown as one route.
        if self.ui_path and (path + "/").startswith(self.ui_path + "/"):
            return self.ui_path
        # FastAPI stores the matched route in the scope while handling it.
        return getattr(scope.get("route"), "path", None) or OTHER_ROUTE

    def _record(
        self, route: str, status: int, ms: float, request_id: str, crash: str | None
    ) -> None:
        self.metrics.record(route, status, ms)
        fields = {
            "request_id": request_id,
            "route": route,
            "status": status,
            "ms": ms,
        }
        if crash:
            fields["error"] = crash
        level = logging.ERROR if status >= 500 else logging.INFO
        # `extra` attaches data to the log record; JsonLogFormatter turns it
        # into separate JSON keys.
        request_logger.log(
            level, "%s %d %.1fms", route, status, ms, extra={"fields": fields}
        )


class JsonLogFormatter(logging.Formatter):
    """Format each log record as one line of JSON.

    Any code can add its own keys with
    `logger.info("text", extra={"fields": {"job_id": "abc"}})`.
    """

    def format(self, record: logging.LogRecord) -> str:
        when = datetime.fromtimestamp(record.created, timezone.utc)
        entry = {
            "time": when.isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            # json.dumps escapes the newlines, so a traceback is still one line.
            entry["traceback"] = self.formatException(record.exc_info)
        # default=str: a value JSON cannot hold (a Path, say) becomes text
        # instead of making the logger itself crash.
        return json.dumps(entry, default=str)


def configure_logging() -> None:
    """Send the app's logs to stderr as JSON. Safe to call more than once.

    Only `notetaker serve` calls this. Library code should never configure
    logging, because that choice belongs to whichever program runs it.
    """
    logger = logging.getLogger("notetaker")
    logger.setLevel(logging.INFO)
    # Replace rather than add: a second handler would print every line twice.
    for handler in list(logger.handlers):
        if isinstance(handler.formatter, JsonLogFormatter):
            logger.removeHandler(handler)
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    logger.addHandler(handler)
