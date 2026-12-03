"""Tests for the Gradio web page (notetaker.ui, Step 7.3a).

Most tests call the plain functions (upload checks, status text, job panel)
with a temp job store and a fake runner, so no model, LLM or browser is
involved. A few build the real Gradio page and mount it in the API to check
the wiring; those skip if Gradio is not installed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")

from fastapi.testclient import TestClient  # noqa: E402

from notetaker.api import create_app  # noqa: E402
from notetaker.config import get_settings  # noqa: E402
from notetaker.job_queue import JobQueue  # noqa: E402
from notetaker.jobs import JobStore  # noqa: E402
from notetaker.ui import (  # noqa: E402
    UploadRejected,
    job_choices,
    job_label,
    job_panel,
    status_markdown,
    submit_upload,
)

NOTES_MD = "# Week 1\n\n## Eigenvalues `[00:00]`\n\n- Av = lambda v\n"


def fake_runner(job, audio_path, out_dir):
    """Transcript always; notes.md only if the job asked for notes."""
    (out_dir / "transcript.md").write_text(f"# {job.title}\n\nEigenvalues today.\n")
    (out_dir / "transcript.json").write_text("{}")
    outputs = ["transcript.json", "transcript.md"]
    if "notes" in job.steps:
        (out_dir / "notes.md").write_text(NOTES_MD)
        outputs.append("notes.md")
    return {"outputs": outputs, "duration": 125.0}


def failing_runner(job, audio_path, out_dir):
    raise RuntimeError("ffmpeg could not read the file")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NOTETAKER_OUTPUT_DIR", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def store(tmp_path):
    return JobStore(tmp_path / "jobs")


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "lecture01.mp3"
    path.write_bytes(b"fake audio")
    return path


def make_queue(store, runner=fake_runner, **kwargs):
    return JobQueue(store, runner, **kwargs)


class ParkedQueue(JobQueue):
    """A queue whose workers never start, so jobs stay in line.

    Overriding one method of a class in a test (here `start`) is a simple
    way to freeze behaviour we do not want, which makes queue positions
    deterministic instead of depending on how fast a thread wakes up.
    """

    def start(self) -> None:
        pass


def parked(store, **kwargs):
    return ParkedQueue(store, fake_runner, **kwargs)


# ---- submit_upload --------------------------------------------------------


def test_upload_creates_and_runs_job(store, audio):
    queue = make_queue(store)
    job, ahead = submit_upload(
        store, queue, audio, title=" Week 1 ", steps=["quiz", "notes"]
    )
    assert ahead == 0
    assert job.title == "Week 1"
    assert job.steps == ["notes", "quiz"]  # put in pipeline order
    assert queue.join(timeout=10)
    assert store.get(job.id).status == "done"
    queue.stop()


def test_upload_blank_title_uses_file_name(store, audio):
    queue = parked(store)
    job, _ = submit_upload(store, queue, audio, title="  ")
    assert job.title == "lecture01"
    assert job.steps == []


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "unsupported file type"),
        ({"lecture_date": "13/11/2026"}, "lecture_date"),
        ({"class_days": "funday"}, "not a weekday"),
    ],
)
def test_upload_rejects_bad_input_before_saving(store, tmp_path, kwargs, message):
    queue = parked(store)
    path = tmp_path / ("notes.pdf" if not kwargs else "a.mp3")
    path.write_bytes(b"data")
    with pytest.raises(UploadRejected, match=message):
        submit_upload(store, queue, path, **kwargs)
    assert store.list() == []


def test_upload_needs_a_file(store):
    with pytest.raises(UploadRejected, match="choose a recording"):
        submit_upload(store, parked(store), None)


def test_upload_empty_or_too_large(store, tmp_path):
    queue = parked(store)
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(UploadRejected, match="empty"):
        submit_upload(store, queue, empty)
    big = tmp_path / "big.wav"
    big.write_bytes(b"x" * 2048)
    with pytest.raises(UploadRejected, match="limit"):
        submit_upload(store, queue, big, max_bytes=1024)
    assert store.list() == []


def test_upload_full_queue(store, audio):
    # Nothing is ever taken from a parked line, so it fills up.
    queue = parked(store, max_pending=1)
    submit_upload(store, queue, audio)
    with pytest.raises(UploadRejected, match="queue is full"):
        submit_upload(store, queue, audio)
    assert len(store.list()) == 1


# ---- job list and panel ---------------------------------------------------


def test_job_choices_newest_first(store, audio):
    queue = parked(store)
    first, _ = submit_upload(store, queue, audio, title="First")
    second, _ = submit_upload(store, queue, audio, title="Second")
    choices = job_choices(store)
    assert {value for _, value in choices} == {first.id, second.id}
    label = job_label(first)
    assert label.startswith("First · queued · ")
    when = label.split(" · ")[2]
    assert when.endswith(" UTC") and "T" not in when.removesuffix(" UTC")


def test_panel_without_job(store):
    assert "Pick a lecture" in job_panel(store, None, None).status_md
    assert "no longer exists" in job_panel(store, None, "0" * 32).status_md
    assert "no longer exists" in job_panel(store, None, "../etc").status_md


def test_panel_while_queued_shows_place_in_line(store, audio):
    queue = parked(store)
    submit_upload(store, queue, audio, title="A")
    job, _ = submit_upload(store, queue, audio, title="B")
    panel = job_panel(store, queue, job.id)
    assert panel.status == "queued"
    assert "1 job(s) ahead" in panel.status_md
    assert "Ready when the job is done" in panel.transcript_md
    assert panel.files == []


def test_panel_done_with_notes(store, audio):
    queue = make_queue(store)
    job, _ = submit_upload(store, queue, audio, title="Week 1", steps=["notes"])
    assert queue.join(timeout=10)
    queue.stop()
    panel = job_panel(store, queue, job.id)
    assert panel.status == "done"
    assert "**Status:** Done (2 min 05 s of audio)" in panel.status_md
    assert "Requested: Notes" in panel.status_md
    assert "Eigenvalues today." in panel.transcript_md
    assert panel.notes_md == NOTES_MD
    names = sorted(p.rsplit("/", 1)[-1] for p in panel.files)
    assert names == ["notes.md", "transcript.json", "transcript.md"]
    # Only result files are offered: never the upload or job.json.
    assert not any(n.startswith(("input", "job")) for n in names)


def test_panel_done_without_notes_explains_why(store, audio):
    queue = make_queue(store)
    plain, _ = submit_upload(store, queue, audio)
    assert queue.join(timeout=10)
    assert "not requested" in job_panel(store, queue, plain.id).notes_md

    # Notes asked for, but the stage failed (fail soft, Step 7.1b).
    asked, _ = submit_upload(store, queue, audio, steps=["notes"])
    assert queue.join(timeout=10)
    queue.stop()
    store.update(
        asked.id,
        outputs=["transcript.json", "transcript.md"],
        step_errors=[{"step": "notes", "error": "LLMError: no API key"}],
    )
    panel = job_panel(store, queue, asked.id)
    assert "notes stage failed" in panel.notes_md
    assert "**notes failed:** LLMError: no API key" in panel.status_md


def test_panel_failed_job(store, audio):
    queue = make_queue(store, failing_runner)
    job, _ = submit_upload(store, queue, audio)
    assert queue.join(timeout=10)
    queue.stop()
    panel = job_panel(store, queue, job.id)
    assert panel.status == "failed"
    assert "ffmpeg could not read the file" in panel.status_md
    assert "job failed" in panel.transcript_md


def test_status_markdown_states(store, audio):
    queue = parked(store)
    job, _ = submit_upload(store, queue, audio)
    assert "next in line" in status_markdown(job, 0)
    assert "**Status:** Queued" in status_markdown(job, None)
    running = job.model_copy(update={"status": "running", "steps": ["notes"]})
    assert "transcribing and writing notes" in status_markdown(running, None)
    assert "transcript only" in status_markdown(job, 0)


# ---- the real Gradio page -------------------------------------------------


def _handler(demo, name):
    """Find one of build_ui's event functions by its Python name."""
    fns = demo.fns.values() if isinstance(demo.fns, dict) else demo.fns
    for block_fn in fns:
        if getattr(block_fn.fn, "__name__", "") == name:
            return block_fn.fn
    raise AssertionError(f"no handler named {name}")


def test_build_ui_handlers(store, audio):
    gr = pytest.importorskip("gradio")
    from notetaker.ui import STUDY_OUTPUTS, build_ui

    queue = make_queue(store)
    demo = build_ui(store, queue)
    assert isinstance(demo, gr.Blocks)

    on_upload = _handler(demo, "on_upload")
    out = on_upload(str(audio), "Week 1", ["notes"], "", "", "")
    message, picker = out[0], out[1]
    assert "**Queued** `Week 1`" in message
    job_id = picker["value"]
    assert [v for _, v in picker["choices"]] == [job_id]
    assert queue.join(timeout=10)
    queue.stop()

    picked = _handler(demo, "on_pick")(job_id)
    status, status_md, transcript, notes, files = picked[:5]
    assert status == "done"
    assert notes == NOTES_MD
    assert len(files) == 3

    # Timer tick with an unchanged status only redraws the status line.
    tick = _handler(demo, "on_tick")(job_id, "done")
    assert tick[0] == "done"
    # Left as they are: the 4 panel parts, the picker and the Study tab.
    assert tick[2:] == (gr.skip(),) * (4 + STUDY_OUTPUTS)
    # A changed status redraws everything, including the picker labels.
    changed = _handler(demo, "on_tick")(job_id, "queued")
    assert changed[2] == transcript
    assert changed[5]["value"] == job_id
    assert changed[5]["choices"][0][0].startswith("Week 1 · done · ")
    assert len(changed) == 6 + STUDY_OUTPUTS  # the Study tab is reloaded too

    # A rejected upload explains why and leaves the store alone.
    with pytest.warns(UserWarning, match="choose a recording"):
        bad = on_upload(None, "", [], "", "", "")
    assert "**Not uploaded:** choose a recording" in bad[0]
    assert len(store.list()) == 1


def test_api_with_ui_mounted(store, audio):
    pytest.importorskip("gradio")
    app = create_app(store, fake_runner, ui=True)
    with TestClient(app) as client:
        home = client.get("/", follow_redirects=False)
        assert home.status_code == 307
        assert home.headers["location"] == "/ui/"
        page = client.get("/ui/")
        assert page.status_code == 200
        assert "notetaker" in page.text
        # The API still works next to the page, with the same queue.
        reply = client.post("/jobs", files={"file": ("a.mp3", b"audio")})
        assert reply.status_code == 202
        assert app.state.queue.join(timeout=10)
        assert client.get("/health").json()["status"] == "ok"
        # "/" is not in the API docs.
        assert "/" not in client.get("/openapi.json").json()["paths"]


def test_api_without_ui_has_no_page(store):
    client = TestClient(create_app(store, fake_runner))
    assert client.get("/ui/").status_code == 404
