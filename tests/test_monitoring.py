"""Tests for request logs, latency and error-rate metrics (Step 8.2)."""

from __future__ import annotations

import asyncio
import json
import logging
import sys

import pytest

from notetaker.jobs import Job, JobStore, run_job
from notetaker.monitoring import (
    JsonLogFormatter,
    MonitoringMiddleware,
    RequestMetrics,
    configure_logging,
    job_summary,
    percentile,
)

# ---- percentiles and counters (plain Python) -------------------------------


@pytest.mark.parametrize(
    ("values", "q", "expected"),
    [
        ([], 50, None),
        ([7], 95, 7),
        ([3, 1, 2], 50, 2),
        (range(1, 101), 95, 95),
        (range(1, 101), 100, 100),
        ([5, 6], 0, 5),
    ],
)
def test_percentile(values, q, expected):
    assert percentile(values, q) == expected


def test_empty_snapshot_is_valid_json():
    snap = RequestMetrics().snapshot()
    assert snap["requests"]["count"] == 0
    assert snap["requests"]["error_rate"] == 0.0
    assert snap["requests"]["latency_ms"] == {"p50": None, "p95": None, "max": None}
    json.dumps(snap)


def test_snapshot_separates_client_and_server_errors():
    metrics = RequestMetrics()
    for status, ms in [(200, 10), (200, 20), (404, 30), (500, 40)]:
        metrics.record("GET /jobs", status, ms)
    metrics.record("POST /jobs", 202, 100)
    snap = metrics.snapshot()
    jobs = snap["routes"]["GET /jobs"]
    assert (jobs["count"], jobs["client_errors"], jobs["server_errors"]) == (4, 1, 1)
    assert jobs["error_rate"] == 0.25
    assert jobs["latency_ms"] == {"p50": 20, "p95": 40, "max": 40}
    assert snap["requests"]["count"] == 5
    assert snap["requests"]["error_rate"] == 0.2
    assert snap["requests"]["latency_ms"]["max"] == 100


def test_recent_error_rate_forgets_old_errors():
    metrics = RequestMetrics(window=3)
    metrics.record("GET /x", 500, 9999)
    for _ in range(3):
        metrics.record("GET /x", 200, 1)
    total = metrics.snapshot()["requests"]
    assert total["error_rate"] == 0.25  # since the server started
    assert total["recent_error_rate"] == 0.0  # the last 3 requests
    assert total["latency_ms"]["max"] == 1  # the old slow one is gone too


def test_uptime_uses_the_clock():
    ticks = iter([100.0, 160.5])
    metrics = RequestMetrics(clock=lambda: next(ticks))
    assert metrics.snapshot()["uptime_seconds"] == 60.5


def test_job_summary():
    def job(status):
        return Job(
            id="a", status=status, filename="", title="", created_at="", updated_at=""
        )

    jobs = [job(s) for s in ("done", "done", "done", "failed", "queued")]
    assert job_summary(jobs) == {
        "queued": 1,
        "running": 0,
        "done": 3,
        "failed": 1,
        "failure_rate": 0.25,
    }
    assert job_summary([])["failure_rate"] == 0.0


# ---- the middleware on tiny hand-written ASGI apps --------------------------


def call(app, path="/x", type_="http"):
    """Run one request through the middleware. Returns (metrics, sent, error)."""
    metrics = RequestMetrics()
    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": type_, "path": path, "method": "GET"}
    error = None
    try:
        asyncio.run(MonitoringMiddleware(app, metrics)(scope, None, send))
    except BaseException as caught:  # noqa: BLE001 (CancelledError included)
        error = caught
    return metrics.snapshot(), sent, error


START = {"type": "http.response.start", "status": 200, "headers": []}


def test_crash_is_counted_and_still_raised():
    async def app(scope, receive, send):
        raise RuntimeError("boom")

    snap, _, error = call(app)
    assert isinstance(error, RuntimeError)
    assert snap["requests"]["server_errors"] == 1


def test_crash_after_the_reply_started_is_still_an_error():
    async def app(scope, receive, send):
        await send(START)
        raise RuntimeError("boom")

    assert call(app)[0]["requests"]["server_errors"] == 1


def test_client_hanging_up_is_not_a_server_error():
    async def app(scope, receive, send):
        raise asyncio.CancelledError

    snap, _, error = call(app)
    assert isinstance(error, asyncio.CancelledError)
    assert snap["requests"]["server_errors"] == 0
    assert snap["requests"]["client_errors"] == 1


def test_latency_is_time_to_first_byte():
    async def app(scope, receive, send):
        await send(START)
        await asyncio.sleep(0.3)  # a stream that stays open
        await send({"type": "http.response.body", "body": b""})

    snap, sent, _ = call(app)
    assert snap["requests"]["latency_ms"]["max"] < 250
    assert len(sent) == 2  # every piece of the reply was passed on
    assert START["headers"] == []  # the app's own message was not edited


def test_non_http_traffic_passes_straight_through():
    seen = []

    async def app(scope, receive, send):
        seen.append(scope["type"])

    assert call(app, type_="lifespan")[0]["requests"]["count"] == 0
    assert seen == ["lifespan"]


def test_failing_health_check_is_counted():
    async def app(scope, receive, send):
        await send({**START, "status": 503})

    assert call(app, path="/health")[0]["requests"]["server_errors"] == 1


# ---- JSON logs ---------------------------------------------------------------


def test_json_formatter_adds_fields_and_traceback():
    try:
        raise ValueError("bad\nthing")
    except ValueError:
        record = logging.LogRecord(
            "notetaker.x", logging.ERROR, "f.py", 1, "hi %s", ("you",), sys.exc_info()
        )
    record.fields = {"job_id": "abc"}
    line = JsonLogFormatter().format(record)
    assert "\n" not in line
    entry = json.loads(line)
    assert entry["message"] == "hi you"
    assert entry["level"] == "ERROR"
    assert entry["job_id"] == "abc"
    assert "ValueError" in entry["traceback"]


def test_configure_logging_twice_adds_one_handler():
    logger = logging.getLogger("notetaker")
    before, level = list(logger.handlers), logger.level
    try:
        configure_logging()
        configure_logging()
        ours = [h for h in logger.handlers if isinstance(h.formatter, JsonLogFormatter)]
        assert len(ours) == 1
    finally:
        logger.handlers[:] = before
        logger.setLevel(level)


def test_job_outcomes_are_logged(tmp_path, caplog):
    import io

    def broken(job, audio, out):
        raise RuntimeError("no model")

    store = JobStore(tmp_path)
    good = store.create("secret-name.mp3", io.BytesIO(b"x"))
    bad = store.create("b.mp3", io.BytesIO(b"x"))
    with caplog.at_level(logging.INFO, logger="notetaker"):
        run_job(store, good.id, lambda *a: {"outputs": [], "duration": 60.0})
        run_job(store, bad.id, broken)
    first, second = [r for r in caplog.records if r.name == "notetaker.jobs"]
    assert first.fields["status"] == "done"
    assert first.fields["audio_seconds"] == 60.0
    assert "secret-name" not in JsonLogFormatter().format(first)
    assert second.levelno == logging.ERROR
    assert second.fields["job_id"] == bad.id
    assert "no model" in JsonLogFormatter().format(second)


# ---- inside the real API ------------------------------------------------------


@pytest.fixture
def client(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("multipart")
    from fastapi.testclient import TestClient

    from notetaker.api import create_app

    app = create_app(JobStore(tmp_path / "jobs"), lambda *a: {"outputs": []})
    return TestClient(app, raise_server_exceptions=False)


def test_metrics_endpoint(client):
    for job_id in ("one", "two"):
        client.get(f"/jobs/{job_id}")  # two different ids, both 404
    client.post("/jobs", files={"file": ("a.mp3", b"x")})
    assert client.app.state.queue.join(timeout=30)
    client.get("/wp-login.php")
    client.get("/health")
    client.get("/metrics")
    snap = client.get("/metrics").json()
    # Templates, not real paths; probes are not counted.
    assert set(snap["routes"]) == {"GET /jobs/{job_id}", "POST /jobs", "GET (other)"}
    assert snap["routes"]["GET /jobs/{job_id}"]["client_errors"] == 2
    assert snap["requests"]["count"] == 4
    assert snap["requests"]["error_rate"] == 0.0
    assert snap["jobs"]["done"] == 1
    assert snap["queue"]["workers"] == 1


def test_unhandled_bug_in_an_endpoint_raises_the_error_rate(client, monkeypatch):
    @client.app.get("/broken/{item}")
    def broken(item: str):
        raise RuntimeError("bug")

    assert client.get("/broken/1").status_code == 500
    routes = client.get("/metrics").json()["routes"]
    assert routes["GET /broken/{item}"]["error_rate"] == 1.0


def test_request_log_line_matches_the_reply(client, caplog):
    with caplog.at_level(logging.INFO, logger="notetaker.requests"):
        reply = client.get("/jobs/private-id?token=hunter2")
    (record,) = [r for r in caplog.records if r.name == "notetaker.requests"]
    entry = json.loads(JsonLogFormatter().format(record))
    assert entry["request_id"] == reply.headers["x-request-id"]
    assert entry["route"] == "GET /jobs/{job_id}"
    assert entry["status"] == 404
    assert entry["ms"] >= 0
    assert "hunter2" not in str(entry) and "private-id" not in str(entry)


def test_web_page_requests_are_one_route(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("gradio")
    from fastapi.testclient import TestClient

    from notetaker.api import create_app

    app = create_app(JobStore(tmp_path / "jobs"), lambda *a: {"outputs": []}, ui=True)
    client = TestClient(app)
    assert client.get("/ui/").status_code == 200
    assert client.get("/ui/config").status_code == 200
    assert client.get("/uiX").status_code == 404  # similar name, not the page
    routes = client.get("/metrics").json()["routes"]
    assert routes["GET /ui"]["count"] == 2
    assert routes["GET (other)"]["count"] == 1
