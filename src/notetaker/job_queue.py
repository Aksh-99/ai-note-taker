"""A background job queue with worker threads for the web API (Step 7.2).

The problem it solves:
    Step 7.1a ran each job through FastAPI's `BackgroundTasks`, which starts
    the work right after the HTTP reply, with no limit. Five uploads at once
    meant five Whisper transcriptions at once, all fighting over the same CPU
    (or GPU) and memory, so every job got slower and a small free server
    could run out of memory. Jobs that were waiting or running when the
    server stopped were also forgotten: they stayed "queued" forever.

What this module does instead:
    - A first-in, first-out queue of job ids, plus a fixed number of
      "worker" threads (1 by default) that take the oldest id and run it.
      So at most `workers` jobs run at once and the rest wait their turn.
    - `position(job_id)` says how many jobs are ahead, so the API can show
      "you are number 3 in line".
    - `max_pending` caps how many jobs may wait. Past it, `submit` raises
      `QueueFullError` and the API answers 503 "try again later" rather
      than accepting work it cannot get to for hours.
    - `recover()` runs when the server starts: jobs still "queued" on disk
      are queued again, and jobs that were "running" (the server stopped
      mid-job) are retried, but only up to `max_attempts` times. Without
      that limit, a lecture that crashes the server (for example by running
      out of memory) would crash it again on every restart.

The threading pattern used here, in plain words:
    Several threads share one list of waiting ids. A `threading.Condition`
    is a lock plus a "doorbell": a worker holding the lock that finds the
    list empty calls `wait()`, which releases the lock and sleeps until
    another thread rings the bell with `notify()`. `submit` adds an id and
    rings the bell; the sleepers wake, and the first to grab the lock takes
    the job (the others find the list empty again and go back to sleep).
    Every read or change of the shared list happens while holding the lock,
    so two workers can never take the same job.

Why threads and not separate processes or Celery/Redis?
    The heavy work (ffmpeg, CTranslate2 inside faster-whisper, HTTP calls to
    the LLM) happens in native code or waits on the network, both of which
    release Python's global interpreter lock, so threads give real
    parallelism here. A queue living inside the server process needs no
    extra service, which keeps the free Hugging Face Spaces deploy (Step 8.1)
    to a single container. Job state is already on disk (`JobStore`), so
    nothing is lost when the process restarts: `recover()` picks it up.

No FastAPI imports here, so the queue is testable with plain pytest.
"""

from __future__ import annotations

import logging
import threading
from collections import deque

from notetaker.jobs import JobNotFoundError, JobRunner, JobStore, run_job

logger = logging.getLogger(__name__)


class QueueFullError(RuntimeError):
    """Too many jobs are already waiting; the caller should retry later."""


class JobQueue:
    """Run jobs from a `JobStore` on a fixed number of worker threads."""

    def __init__(
        self,
        store: JobStore,
        runner: JobRunner,
        *,
        workers: int = 1,
        max_pending: int | None = None,
        max_attempts: int = 2,
    ) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        if max_pending is not None and max_pending < 1:
            raise ValueError("max_pending must be at least 1 (or None for no limit)")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.store = store
        self.runner = runner
        self.workers = workers
        self.max_pending = max_pending
        self.max_attempts = max_attempts
        # Ids waiting to run, oldest on the left. A deque ("double-ended
        # queue") removes from the left in constant time; a list would
        # shift every remaining item each time.
        self._pending: deque[str] = deque()
        # Ids a worker is running right now.
        self._running: set[str] = set()
        # The lock + doorbell described in the module docstring. Every use of
        # _pending, _running, _threads and _stopping happens inside
        # `with self._cond:`.
        self._cond = threading.Condition()
        self._threads: list[threading.Thread] = []
        self._stopping = False

    # ---- lifecycle ------------------------------------------------------

    def start(self) -> None:
        """Start the worker threads. Calling it again does nothing.

        `submit` also calls this, so the queue works even when the web
        framework never runs its startup hook (as with a plain TestClient).
        """
        with self._cond:
            if self._threads:
                return
            self._stopping = False
            for number in range(self.workers):
                # daemon=True: a worker never keeps the program alive on its
                # own. If the server exits without calling stop(), Python
                # does not hang waiting for a sleeping worker.
                thread = threading.Thread(
                    target=self._work, name=f"notetaker-worker-{number}", daemon=True
                )
                thread.start()
                self._threads.append(thread)

    def stop(self, timeout: float | None = 10.0) -> None:
        """Ask the workers to finish and wait up to `timeout` seconds for them.

        A job that is already running is allowed to finish (Python cannot
        safely kill a thread midway). Jobs still waiting stay "queued" on
        disk, and the next `recover()` queues them again.
        """
        with self._cond:
            self._stopping = True
            self._cond.notify_all()  # wake every sleeping worker so it exits
            threads, self._threads = self._threads, []
            self._pending.clear()
        for thread in threads:
            thread.join(timeout)

    # ---- adding work ----------------------------------------------------

    def submit(self, job_id: str, *, force: bool = False) -> int:
        """Queue a job and return how many jobs are ahead of it (0 = next).

        Raises QueueFullError when `max_pending` jobs are already waiting,
        unless `force` is set (used by `recover`, which must never drop work
        that was accepted before a restart). Submitting an id that is
        already waiting or running does nothing, so a job can never run
        twice at the same time.
        """
        with self._cond:
            if job_id in self._running:
                return 0
            if job_id in self._pending:
                return self._pending.index(job_id)
            if (
                not force
                and self.max_pending is not None
                and len(self._pending) >= self.max_pending
            ):
                raise QueueFullError(
                    f"{len(self._pending)} jobs are already waiting; try again later"
                )
            self._pending.append(job_id)
            ahead = len(self._pending) - 1
            # Ring the doorbell. notify_all rather than notify: join() waits
            # on the same Condition, and a plain notify could wake that
            # waiter instead of a worker, leaving the job unclaimed.
            self._cond.notify_all()
        self.start()
        return ahead

    def is_full(self) -> bool:
        """Would `submit` refuse a new job right now?"""
        with self._cond:
            limit = self.max_pending
            return limit is not None and len(self._pending) >= limit

    def recover(self) -> list[str]:
        """Re-queue jobs left unfinished by a previous run of the server.

        Call it once at startup. Goes through jobs oldest first, so they keep
        their original order:
          - "queued": never started, simply queued again.
          - "running": the server stopped mid-job. Retried if it has been
            attempted fewer than `max_attempts` times, otherwise marked
            "failed" so one bad file cannot crash the server forever.
        Returns the ids that were queued again.
        """
        requeued = []
        # store.list() is newest first; reversed() gives oldest first.
        for job in reversed(self.store.list()):
            if job.status == "running":
                if job.attempts >= self.max_attempts:
                    self.store.update(
                        job.id,
                        status="failed",
                        error=(
                            f"the server stopped during this job {job.attempts} "
                            "times; not retrying it"
                        ),
                    )
                    continue
                self.store.update(job.id, status="queued")
            elif job.status != "queued":
                continue
            self.submit(job.id, force=True)
            requeued.append(job.id)
        if requeued:
            logger.info("re-queued %d unfinished job(s)", len(requeued))
        return requeued

    # ---- looking at the queue -------------------------------------------

    def position(self, job_id: str) -> int | None:
        """How many jobs are ahead of this one, or None if it is not waiting."""
        with self._cond:
            try:
                return self._pending.index(job_id)
            except ValueError:
                return None

    def stats(self) -> dict[str, int]:
        """Counts for monitoring, e.g. {"workers": 1, "pending": 3, "running": 1}."""
        with self._cond:
            return {
                "workers": self.workers,
                "pending": len(self._pending),
                "running": len(self._running),
            }

    def join(self, timeout: float | None = None) -> bool:
        """Wait until nothing is waiting or running. False if `timeout` ran out.

        Mostly for tests and scripts: "submit some jobs, then wait for all of
        them". `wait_for` re-checks the condition every time a worker rings
        the bell after finishing a job.
        """
        with self._cond:
            return self._cond.wait_for(
                lambda: not self._pending and not self._running, timeout
            )

    # ---- the worker loop ------------------------------------------------

    def _work(self) -> None:
        """What each worker thread does until `stop()`: take a job, run it."""
        while True:
            with self._cond:
                # Sleep until there is work or we are told to stop. The
                # `while` (not `if`) guards against waking up to find another
                # worker already took the job.
                while not self._pending and not self._stopping:
                    self._cond.wait()
                if self._stopping:
                    return
                job_id = self._pending.popleft()
                self._running.add(job_id)
            # Run the job OUTSIDE the lock, so other threads can submit,
            # check positions and take other jobs while this one works.
            try:
                run_job(self.store, job_id, self.runner)
            except JobNotFoundError:
                logger.warning("job %s disappeared before it could run", job_id)
            except Exception:  # noqa: BLE001
                # run_job already records runner errors on the job. Anything
                # reaching here is a storage problem; log it and keep the
                # worker alive so the queue does not silently stop.
                logger.exception("worker crashed on job %s", job_id)
            finally:
                with self._cond:
                    self._running.discard(job_id)
                    self._cond.notify_all()  # wake anyone waiting in join()
