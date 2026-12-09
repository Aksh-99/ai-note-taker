"""Tests for the demo GIF recorder (Step 8.3b, scripts/record_demo.py).

The browser part needs Chromium and is not run in CI. Everything around it
is tested here: the offline job runner really produces notes, flashcards and
a quiz from the cassette (so the demo cannot silently break when a prompt
changes), the GIF writer works, and the committed GIF is small and linked.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import wave
from datetime import date
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GIF = ROOT / "docs" / "demo.gif"


def load_script():
    """Import scripts/record_demo.py as a module (scripts/ is not a package).

    Registering it in sys.modules before running it matters: @dataclass looks
    the module up there while building the class.
    """
    path = ROOT / "scripts" / "record_demo.py"
    spec = importlib.util.spec_from_file_location("record_demo", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["record_demo"] = module
    spec.loader.exec_module(module)
    return module


rd = load_script()


def png(color: tuple[int, int, int], size=(1280, 800)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_demo_settings_match_the_cassette_recording():
    # The cassette keys are hashes of the exact prompts, which include the
    # title and depend on the chunk size, so these must stay in step.
    options = json.loads((rd.FIXTURES / "options.json").read_text())
    assert options["title"] == rd.DEMO_TITLE
    assert options["chunk_words"] == rd.DEMO_CHUNK_WORDS
    assert options["lecture_date"] == rd.DEMO_DATE
    days = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
    assert [days.index(d) for d in rd.DEMO_CLASS_DAYS.split(",")] == options[
        "class_days"
    ]


def test_silent_wav_has_the_requested_length(tmp_path):
    path = rd.write_silent_wav(tmp_path / "a.wav", seconds=0.5, rate=8000)
    with wave.open(str(path)) as audio:
        assert audio.getnchannels() == 1
        assert audio.getframerate() == 8000
        assert audio.getnframes() == 4000


def test_demo_runner_makes_every_study_file_offline(tmp_path):
    from notetaker.agent import STEP_ORDER
    from notetaker.jobs import JobStore, run_job

    store = JobStore(tmp_path / "jobs")
    wav = rd.write_silent_wav(tmp_path / "lecture.wav")
    with wav.open("rb") as source:
        job = store.create(
            "lecture.wav",
            source,
            title=rd.DEMO_TITLE,
            steps=list(STEP_ORDER),
            lecture_date=date.fromisoformat(rd.DEMO_DATE),
            class_days=[0, 2, 4],
        )
    done = run_job(store, job.id, rd.demo_runner())
    assert done.status == "done", done.error
    assert done.step_errors == []
    for name in ["notes.md", "flashcards.csv", "quiz.json", "tasks.ics"]:
        assert name in done.outputs


def test_frames_to_gif_resizes_and_keeps_timings(tmp_path):
    frames = [rd.Frame(png((255, 0, 0)), 500), rd.Frame(png((0, 0, 255)), 1500)]
    out = rd.frames_to_gif(frames, tmp_path / "x.gif", width=640)
    with Image.open(out) as gif:
        assert gif.format == "GIF"
        assert gif.size == (640, 400)
        assert gif.n_frames == 2
        assert gif.info["loop"] == 0
        durations = []
        for i in range(gif.n_frames):
            gif.seek(i)
            durations.append(gif.info["duration"])
    assert durations == [500, 1500]


def test_frames_to_gif_needs_frames(tmp_path):
    with pytest.raises(ValueError):
        rd.frames_to_gif([], tmp_path / "x.gif")


def test_demo_app_builds_without_a_browser(tmp_path):
    pytest.importorskip("gradio")
    app = rd.build_demo_app(tmp_path, delay=0)
    paths = {getattr(route, "path", "") for route in app.routes}
    assert "/ui" in paths
    assert "/jobs" in paths


def test_committed_gif_is_small_animated_and_in_the_readme():
    assert GIF.is_file(), "run python scripts/record_demo.py"
    assert GIF.stat().st_size <= rd.MAX_GIF_BYTES
    with Image.open(GIF) as gif:
        assert gif.format == "GIF"
        assert gif.width == rd.GIF_WIDTH
        assert gif.n_frames >= 8
    assert "](docs/demo.gif)" in (ROOT / "README.md").read_text()
