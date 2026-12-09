"""Record the demo GIF of the web page for the README (Step 8.3b).

What it does
------------
1. Starts the real app (FastAPI + the Gradio page from Step 7.3) on a free
   local port, in a throwaway folder, with two stand-ins so it runs offline:
     * transcription: instead of running Whisper on the uploaded audio, the
       job copies the sample lecture transcript from tests/fixtures/agent/
       (Whisper itself is measured elsewhere, in reports/);
     * the LLM: replies are replayed from the test cassette (Step 4.4), so
       no API key or Ollama is needed. That cassette is currently seeded
       from hand-written stand-in replies (the page shows "replay:scripted"
       under the notes heading); re-recording it from a free model, see
       tests/fixtures/agent/README.md, and re-running this script puts real
       model output in the GIF with no code change.
   Everything else is the production code path: the upload form, the job
   queue, the LangGraph notes pipeline, the Study tab, the search index.
2. Drives a headless Chromium browser with Playwright like a person would:
   upload a recording, wait for the job, read the notes, flip a flashcard,
   answer a quiz question, index the lecture and ask a question.
3. Takes a screenshot after each step and joins them into docs/demo.gif.

Why a script and not a screen recording?
    A hand-made recording goes stale the first time the page changes, and
    nobody remembers how it was made. A script can be re-run in a minute
    after any UI change, and a reviewer can read exactly what the GIF shows
    and how it was produced. It also doubles as an end-to-end smoke test of
    the page in a real browser, which the unit tests (that call the Python
    handlers directly) do not cover.

Why screenshots and not video?
    A GIF made of a dozen chosen frames, each held for a couple of seconds,
    is small (well under 2 MB) and readable, while a video of the same
    minute is several MB and mostly shows waiting. GitHub plays GIFs inline
    in the README; it does not autoplay videos.

Usage (from the repo root, after `make install`):
    python scripts/record_demo.py              # writes docs/demo.gif
    python scripts/record_demo.py --frames-dir /tmp/frames   # keep the PNGs

Needs Playwright with Chromium (`pip install playwright` and
`playwright install chromium`). CI does not run this script: it only checks
the pieces that need no browser (tests/test_record_demo.py).
"""

from __future__ import annotations

import argparse
import contextlib
import shutil
import socket
import tempfile
import threading
import time
import wave
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "agent"
DEFAULT_OUT = ROOT / "docs" / "demo.gif"

# The sample lecture and the settings its cassette was recorded with
# (tests/fixtures/agent/options.json). The cassette identifies each LLM call
# by a hash of its exact prompt, so the title, chunk size and dates must be
# the same as at recording time or replay stops with a CassetteMiss.
DEMO_TITLE = "18.06 Lecture 21: Eigenvalues"
DEMO_DATE = "2026-11-13"
DEMO_CLASS_DAYS = "mon,wed,fri"
DEMO_CHUNK_WORDS = 200
DEMO_QUESTION = "How do you find the eigenvalues of a matrix?"

# Browser window size in CSS pixels, and the width of the finished GIF.
# Shrinking 1280 -> 960 keeps text readable on GitHub (the README column is
# about 900 px wide) while cutting the file size roughly in half.
VIEWPORT = {"width": 1280, "height": 800}
GIF_WIDTH = 960

# The README test fails if the GIF grows past this, so a careless re-record
# (say, at full resolution) cannot bloat the repo.
MAX_GIF_BYTES = 3 * 1024 * 1024


# ---------------------------------------------------------------------------
# The offline app
# ---------------------------------------------------------------------------


def write_silent_wav(path: Path, seconds: float = 1.0, rate: int = 16000) -> Path:
    """Write a short silent mono WAV file: the "recording" we upload.

    Uses only the standard library `wave` module. Silence is a run of zero
    samples; 16-bit audio stores each sample in 2 bytes.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x00\x00" * int(seconds * rate))
    return path


def fixture_transcribe_runner(delay: float = 0.0):
    """A job runner that stands in for Whisper (see the module docstring).

    It has the same shape as `jobs.transcribe_runner`: given the job, the
    uploaded file and the job folder, it writes transcript.json and
    transcript.md and returns the fields to record on the job. `delay`
    pauses first, so the page has time to show the job as "running".
    """
    from notetaker.export import write_outputs
    from notetaker.transcribe import Transcript

    def run(job, audio_path: Path, out_dir: Path) -> dict:
        time.sleep(delay)
        transcript = Transcript.load_json(FIXTURES / "transcript.json")
        json_path, md_path = write_outputs(transcript, out_dir, title=job.title)
        return {
            "outputs": [json_path.name, md_path.name],
            "duration": round(transcript.duration, 3),
        }

    return run


def demo_runner(delay: float = 0.0):
    """Fixture transcript, then the real notes pipeline on replayed replies."""
    from notetaker.agent import PipelineOptions
    from notetaker.cassette import ReplayClient
    from notetaker.jobs import notes_runner

    options = PipelineOptions(chunk_words=DEMO_CHUNK_WORDS, max_repairs=1, seed=0)
    return notes_runner(
        fixture_transcribe_runner(delay),
        # A lambda is a one-line function; this one makes a fresh replay
        # client for each job, just as the real factory makes a fresh client.
        client_factory=lambda: ReplayClient(FIXTURES / "cassette.json"),
        options=options,
    )


def build_demo_app(workdir: Path, delay: float = 2.0):
    """The production FastAPI app plus Gradio page, wired to the stand-ins.

    The search tab uses the "hashing-256" embedder, which needs no model
    download, and no LLM (client_factory=None), so answers are the best
    matching passage quoted with its lecture and timestamp.
    """
    from notetaker.api import create_app
    from notetaker.jobs import JobStore
    from notetaker.ui import mount_ui
    from notetaker.ui_search import SearchIndex

    store = JobStore(workdir / "jobs")
    app = create_app(store, demo_runner(delay), workers=1)
    return mount_ui(
        app,
        store,
        app.state.queue,
        search=SearchIndex(workdir / "index", embedder_name="hashing-256"),
        client_factory=None,
    )


def free_port() -> int:
    """Ask the operating system for an unused TCP port.

    Binding to port 0 means "any free port"; we read which one we got and
    close the socket again. (There is a tiny race if another program grabs
    it in between, which is fine for a one-off script.)
    """
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def serve(app: Any, port: int) -> Iterator[str]:
    """Run `app` with uvicorn in a background thread; yield its base URL.

    `@contextlib.contextmanager` turns this generator into something usable
    with `with serve(app, port) as url:`. Code before `yield` starts the
    server, code after it (in `finally`, so it runs even on an error) stops
    it. A thread rather than a subprocess keeps the stand-in runners, which
    are Python objects, in the same process as the server.
    """
    import uvicorn

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started:  # uvicorn sets this once it is listening
            if time.monotonic() > deadline or not thread.is_alive():
                raise RuntimeError("the demo server did not start")
            time.sleep(0.1)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


# ---------------------------------------------------------------------------
# Frames -> GIF (pure functions, tested without a browser)
# ---------------------------------------------------------------------------


@dataclass
class Frame:
    """One screenshot (PNG bytes) and how long to show it, in milliseconds."""

    png: bytes
    ms: int


def frames_to_gif(frames: Sequence[Frame], out: Path, width: int = GIF_WIDTH) -> Path:
    """Resize the screenshots and save them as one looping animated GIF.

    A GIF stores at most 256 colours per frame, so each screenshot is
    "quantized": Pillow picks the 256 colours that best represent it and maps
    every pixel to the nearest one. A web page is mostly flat colour and
    text, so this looks almost identical to the original. Each frame gets its
    own palette, which keeps coloured buttons accurate. `loop=0` means
    "repeat forever"; `duration` is the per-frame display time.
    """
    from PIL import Image

    if not frames:
        raise ValueError("no frames to save")
    images = []
    for frame in frames:
        image = Image.open(BytesIO(frame.png)).convert("RGB")
        if image.width != width:
            height = round(image.height * width / image.width)
            # LANCZOS is a high-quality filter for shrinking; it keeps small
            # text sharper than the default.
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        images.append(image.quantize(colors=256, dither=Image.Dither.NONE))
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        out,
        save_all=True,
        append_images=images[1:],
        duration=[frame.ms for frame in frames],
        loop=0,
        optimize=True,
        # disposal=1 keeps the previous frame underneath, the safe choice
        # for full-size opaque frames like ours.
        disposal=1,
    )
    return out


# ---------------------------------------------------------------------------
# The browser walk-through
# ---------------------------------------------------------------------------

# A red ring drawn over the element about to be clicked, so a viewer can
# follow what happens between frames. Injected as plain DOM, no Gradio API.
_SHOW_CLICK_JS = """
(el) => {
  document.querySelectorAll('.demo-click').forEach((d) => d.remove());
  const r = el.getBoundingClientRect();
  const d = document.createElement('div');
  d.className = 'demo-click';
  Object.assign(d.style, {
    position: 'fixed', left: (r.left - 6) + 'px', top: (r.top - 6) + 'px',
    width: (r.width + 12) + 'px', height: (r.height + 12) + 'px',
    border: '3px solid #e5484d', borderRadius: '10px',
    pointerEvents: 'none', zIndex: 99999,
  });
  document.body.appendChild(d);
}
"""
_HIDE_CLICK_JS = (
    "() => document.querySelectorAll('.demo-click').forEach((d) => d.remove())"
)


class Recorder:
    """Small helper around a Playwright page that collects frames."""

    def __init__(self, page: Any) -> None:
        self.page = page
        self.frames: list[Frame] = []

    def shot(self, ms: int) -> None:
        """Screenshot the visible part of the page, shown for `ms` ms."""
        self.page.wait_for_timeout(300)  # let animations settle
        self.frames.append(Frame(self.page.screenshot(), ms))

    def click(self, locator: Any, ms: int = 1200) -> None:
        """Mark the element, take a frame, then really click it."""
        locator.scroll_into_view_if_needed()
        locator.evaluate(_SHOW_CLICK_JS)
        self.shot(ms)
        self.page.evaluate(_HIDE_CLICK_JS)
        locator.click()


def walk_through(page: Any, base_url: str, audio: Path) -> list[Frame]:
    """Use the page like a student would, collecting frames along the way.

    Elements are found the way a person finds them, by their visible role
    and label ("the tab called Notes", "the button called Ask"), which is
    Playwright's recommended style and keeps working when Gradio changes its
    internal HTML.
    """
    from notetaker.ui import POLL_SECONDS

    rec = Recorder(page)
    page.goto(f"{base_url}/ui/")
    page.get_by_role("button", name="Transcribe").wait_for()

    def tab(name: str) -> Any:
        return page.get_by_role("tab", name=name, exact=True)

    # 1. Upload: pick the file, give it a title and the class schedule.
    page.locator("input[type=file]").first.set_input_files(str(audio))
    page.get_by_label("Title").fill(DEMO_TITLE)
    page.get_by_text("More options").click()
    page.get_by_label("Lecture date").fill(DEMO_DATE)
    page.get_by_label("Class days").fill(DEMO_CLASS_DAYS)
    rec.shot(2500)
    rec.click(page.get_by_role("button", name="Transcribe"))
    page.get_by_text("Queued").wait_for()
    rec.shot(1500)

    # 2. Lectures: the job appears, runs and finishes on its own (the page
    # polls every few seconds), then the notes are shown.
    rec.click(tab("Lectures"))
    page.get_by_text("done", exact=False).first.wait_for(timeout=60_000)
    page.get_by_role("heading").filter(has_text="Eigen").first.wait_for()
    # When a job finishes, the page's timer and the lecture picker each
    # reload the Study tab once more. Clicking a flashcard before those
    # updates arrive would be undone by them, so give them one polling
    # interval (plus a margin) to land first.
    page.wait_for_timeout(int(POLL_SECONDS * 1000) + 1500)
    rec.shot(3500)
    page.mouse.wheel(0, 500)
    rec.shot(2500)
    page.mouse.wheel(0, -2000)

    # 3. Study: a flashcard, front then back.
    rec.click(tab("Study"))
    rec.shot(1500)
    rec.click(page.get_by_role("button", name="Show answer"))
    page.get_by_role("button", name="Hide answer").wait_for()
    rec.shot(2500)

    # 4. Quiz: pick the first option and check it.
    rec.click(tab("Quiz"))
    page.get_by_role("radio").first.check()
    rec.click(page.get_by_role("button", name="Check"))
    page.get_by_text("Score").first.wait_for()
    rec.shot(3000)

    # 5. Search: index the finished lecture, then ask a question.
    page.mouse.wheel(0, -2000)
    rec.click(tab("Search"))
    rec.click(page.get_by_role("button", name="Add finished lectures to the index"))
    page.get_by_text("Index updated").wait_for(timeout=60_000)
    page.get_by_label("Question").fill(DEMO_QUESTION)
    rec.click(page.get_by_role("button", name="Ask"))
    # The answer cites lecture + timestamp, e.g. "[18.06 ... @ 01:23]".
    page.get_by_text(DEMO_TITLE).last.wait_for()
    page.wait_for_timeout(500)
    page.get_by_role("button", name="Ask").scroll_into_view_if_needed()
    page.mouse.wheel(0, 250)
    rec.shot(4500)
    return rec.frames


def record(out: Path, frames_dir: Path | None = None) -> Path:
    """Start the offline app, walk through the page, write the GIF."""
    from playwright.sync_api import sync_playwright

    workdir = Path(tempfile.mkdtemp(prefix="notetaker-demo-"))
    try:
        audio = write_silent_wav(workdir / "lecture21.wav")
        app = build_demo_app(workdir)
        with serve(app, free_port()) as url, sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport=VIEWPORT, device_scale_factor=1)
            try:
                frames = walk_through(page, url, audio)
            finally:
                browser.close()
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)
        for i, frame in enumerate(frames):
            (frames_dir / f"frame_{i:02d}.png").write_bytes(frame.png)
    frames_to_gif(frames, out)
    size = out.stat().st_size
    print(f"Wrote {out} ({len(frames)} frames, {size / 1024:.0f} KB)")
    if size > MAX_GIF_BYTES:
        print(f"Warning: larger than {MAX_GIF_BYTES // 1024} KB; tests will fail")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--frames-dir", type=Path, help="also save each frame as a PNG here"
    )
    args = parser.parse_args(argv)
    record(args.out, args.frames_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
