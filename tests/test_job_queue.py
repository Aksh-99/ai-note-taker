"""Tests for the background job queue (notetaker.job_queue, Step 7.2).

Runners here are tiny fakes. Several of them block on a `threading.Event`
(a flag one thread can wait on until another thread sets it), which lets a
test hold a job "running" while it inspects the queue, then release it.
Every wait has a timeout, so a bug makes a test fail instead of hang.
"""

from __future__ import annotations

import io
import threading
import time

import pytest

from notetaker.job_queue import JobQueue, QueueFullError
from notetaker.jobs import JobStore

WAIT = 10.0  # seconds; generous so slow CI machines do not flake


@pytest.fixture
def store(tmp_path):
    return JobStore(tmp_path / "jobs")


def new_job(store, name="a.mp3", **changes):
    job = store.create(name, io.BytesIO(b"audio"))
    return store.update(job.id, **changes) if changes else job


def recording_runner(log):
    """A runner that notes which job it ran and finishes at once."""

    def run(job, audio_path, out_dir):
        log.append(job.id)
        return {"outputs": []}

    return run


class Gate:
    """A runner that blocks until `release()`, reporting when jobs start."""

    def __init__(self):
        self.started = threading.Semaphore(0)  # +1 each time a job starts
        self.go = threading.Event()
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.order = []

    def __call__(self, job, audio_path, out_dir):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.order.append(job.id)
        self.started.release()
        assert self.go.wait(WAIT), "test never released the gate"
        with self.lock:
            self.active -= 1
        return {"outputs": []}

    def wait_started(self, count=1):
        for _ in range(count):
            assert self.started.acquire(timeout=WAIT), "job never started"

    def release(self):
        self.go.set()


def test_runs_jobs_oldest_first_and_marks_them_done(store):
    log = []
    queue = JobQueue(store, recording_runner(log))
    ids = [new_job(store).id for _ in range(5)]
    for job_id in ids:
        queue.submit(job_id)
    assert queue.join(WAIT)
    assert log == ids
    for job_id in ids:
        job = store.get(job_id)
        assert job.status == "done"
        assert job.attempts == 1
    queue.stop()


def test_never_runs_more_than_workers_at_once(store):
    gate = Gate()
    queue = JobQueue(store, gate, workers=2)
    ids = [new_job(store).id for _ in range(5)]
    for job_id in ids:
        queue.submit(job_id)
    gate.wait_started(2)
    time.sleep(0.05)  # give a (buggy) third worker a chance to start
    assert queue.stats() == {"workers": 2, "pending": 3, "running": 2}
    gate.release()
    assert queue.join(WAIT)
    assert gate.max_active == 2
    assert sorted(gate.order) == sorted(ids)
    queue.stop()


def test_queue_position(store):
    gate = Gate()
    queue = JobQueue(store, gate)
    first, *waiting = [new_job(store).id for _ in range(4)]
    assert queue.submit(first) == 0
    gate.wait_started()
    assert [queue.submit(j) for j in waiting] == [0, 1, 2]
    assert queue.position(first) is None  # running, not waiting
    assert [queue.position(j) for j in waiting] == [0, 1, 2]
    assert queue.submit(waiting[1]) == 1  # already waiting: no duplicate
    assert queue.stats()["pending"] == 3
    assert not queue.join(timeout=0.05)  # still busy
    gate.release()
    assert queue.join(WAIT)
    assert all(queue.position(j) is None for j in waiting)
    assert gate.order == [first, *waiting]
    queue.stop()


def test_full_queue_refuses_new_jobs(store):
    gate = Gate()
    queue = JobQueue(store, gate, max_pending=2)
    running, a, b, c = [new_job(store).id for _ in range(4)]
    queue.submit(running)
    gate.wait_started()
    assert not queue.is_full()
    queue.submit(a)
    queue.submit(b)
    assert queue.is_full()
    with pytest.raises(QueueFullError, match="2 jobs are already waiting"):
        queue.submit(c)
    queue.submit(c, force=True)  # recovery may go over the limit
    assert queue.stats()["pending"] == 3
    gate.release()
    assert queue.join(WAIT)
    queue.stop()


def test_running_job_is_not_queued_twice(store):
    gate = Gate()
    queue = JobQueue(store, gate)
    job_id = new_job(store).id
    queue.submit(job_id)
    gate.wait_started()
    assert queue.submit(job_id) == 0
    assert queue.stats()["pending"] == 0
    gate.release()
    assert queue.join(WAIT)
    assert gate.order == [job_id]
    queue.stop()


def test_failing_runner_does_not_stop_the_worker(store):
    def runner(job, audio_path, out_dir):
        if job.title == "bad":
            raise RuntimeError("cannot decode")
        return {"outputs": []}

    queue = JobQueue(store, runner)
    bad = new_job(store, "bad.mp3").id
    good = new_job(store, "good.mp3").id
    queue.submit(bad)
    queue.submit(good)
    assert queue.join(WAIT)
    assert store.get(bad).status == "failed"
    assert store.get(bad).error == "cannot decode"
    assert store.get(good).status == "done"
    queue.stop()


def test_job_deleted_while_waiting_is_skipped(store):
    gate = Gate()
    queue = JobQueue(store, gate)
    first, gone, after = [new_job(store).id for _ in range(3)]
    for job_id in (first, gone, after):
        queue.submit(job_id)
    gate.wait_started()
    store.delete(gone)
    gate.release()
    assert queue.join(WAIT)
    assert gate.order == [first, after]
    assert store.get(after).status == "done"
    queue.stop()


def test_recover_requeues_unfinished_jobs_in_order(store):
    # Fixed timestamps, so "oldest first" does not depend on the clock.
    done = new_job(store, created_at="2026-11-30T10:00:00Z", status="done")
    queued = new_job(store, created_at="2026-11-30T10:01:00Z")
    interrupted = new_job(
        store, created_at="2026-11-30T10:02:00Z", status="running", attempts=1
    )
    crashy = new_job(
        store, created_at="2026-11-30T10:03:00Z", status="running", attempts=2
    )
    log = []
    queue = JobQueue(store, recording_runner(log), max_attempts=2)
    assert queue.recover() == [queued.id, interrupted.id]
    assert queue.join(WAIT)
    assert log == [queued.id, interrupted.id]
    assert store.get(done.id).status == "done"  # untouched
    assert store.get(done.id).attempts == 0
    assert store.get(queued.id).attempts == 1
    assert store.get(interrupted.id).status == "done"
    assert store.get(interrupted.id).attempts == 2
    failed = store.get(crashy.id)
    assert failed.status == "failed"
    assert "stopped during this job 2 times" in failed.error
    queue.stop()


def test_stop_leaves_waiting_jobs_for_the_next_start(store):
    gate = Gate()
    queue = JobQueue(store, gate)
    first, later = new_job(store).id, new_job(store).id
    queue.submit(first)
    queue.submit(later)
    gate.wait_started()
    # stop() waits for the running job, so call it from a helper thread,
    # and only let the job finish once stop() has raised its flag. Otherwise
    # the worker could grab the next job before stop() is even called.
    stopper = threading.Thread(target=queue.stop, kwargs={"timeout": WAIT})
    stopper.start()
    deadline = time.monotonic() + WAIT
    while not queue._stopping and time.monotonic() < deadline:
        time.sleep(0.01)
    gate.release()
    stopper.join(WAIT)
    # The running job was allowed to finish; the waiting one was not started.
    assert store.get(first).status == "done"
    assert store.get(later).status == "queued"
    assert queue.stats()["pending"] == 0

    # A "restarted server": a new queue on the same store picks it up.
    log = []
    restarted = JobQueue(store, recording_runner(log))
    assert restarted.recover() == [later]
    assert restarted.join(WAIT)
    assert log == [later]
    restarted.stop()


def test_start_is_idempotent_and_restartable(store):
    queue = JobQueue(store, recording_runner([]), workers=3)
    queue.start()
    queue.start()
    assert len(queue._threads) == 3
    queue.stop()
    assert queue._threads == []
    job_id = new_job(store).id
    queue.submit(job_id)  # submit starts the workers again
    assert queue.join(WAIT)
    assert store.get(job_id).status == "done"
    queue.stop()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"workers": 0}, "workers"),
        ({"max_pending": 0}, "max_pending"),
        ({"max_attempts": 0}, "max_attempts"),
    ],
)
def test_rejects_bad_settings(store, kwargs, message):
    with pytest.raises(ValueError, match=message):
        JobQueue(store, recording_runner([]), **kwargs)


def test_store_delete_removes_the_folder(store):
    job = new_job(store)
    store.delete(job.id)
    assert not store.job_dir(job.id).exists()
    store.delete(job.id)  # deleting twice is harmless
