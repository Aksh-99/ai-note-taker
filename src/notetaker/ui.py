"""Browser page for the note taker, built with Gradio (Step 7.3a).

What you get at http://127.0.0.1:8000/ui after `notetaker serve`:

    Upload tab   pick a recording, a title and which study materials to make,
                 press the button, and the job joins the same queue the HTTP
                 API uses (Step 7.2).
    Lectures tab choose a job from the list and see its status (with its place
                 in line while it waits), the transcript, the notes, and
                 download links for every result file. The page checks back
                 every few seconds, so a job turns from "queued" to "done" on
                 screen without pressing anything.

Later sub-steps add flashcards and quiz views (7.3b) and search across
lectures (7.3c).

How it fits with the API:
    Gradio builds a web page out of Python components (a file box, a button,
    a Markdown panel) and calls our Python functions when the user clicks.
    Under the hood a Gradio app is itself a small web app, so we "mount" it
    inside the FastAPI app at /ui: one server, one port, one job store and
    one queue shared by the page and the API. That matters for the free
    Hugging Face Spaces deploy later (Step 8.1), which runs a single process.

Design for testing:
    All the real logic (validating an upload, turning a job into text for the
    page) lives in plain functions at the top of this file that know nothing
    about Gradio. Tests call them directly. `build_ui` at the bottom only
    wires those functions to buttons, and Gradio is imported inside it, so
    importing this module never needs Gradio installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from notetaker.agent import STEP_ORDER
from notetaker.api import AUDIO_EXTENSIONS, parse_job_options
from notetaker.job_queue import JobQueue, QueueFullError
from notetaker.jobs import Job, JobNotFoundError, JobStore, UploadTooLargeError

if TYPE_CHECKING:
    # Only for type hints: lets editors know what `gr.Blocks` is without
    # importing Gradio at runtime (see "Design for testing" above).
    import gradio as gr
    from fastapi import FastAPI

# Where the page lives inside the FastAPI app.
UI_PATH = "/ui"

# How often (seconds) an open page re-reads the selected job's status.
POLL_SECONDS = 3.0

# Short human labels for the pipeline stages shown as checkboxes.
STEP_LABELS = {
    "notes": "Notes",
    "concepts": "Key concepts",
    "flashcards": "Flashcards",
    "quiz": "Quiz",
    "tasks": "Tasks and deadlines",
}


class UploadRejected(ValueError):
    """An upload from the page was refused; the message is shown to the user."""


# ---------------------------------------------------------------------------
# Plain functions (no Gradio): upload and job views
# ---------------------------------------------------------------------------


def submit_upload(
    store: JobStore,
    queue: JobQueue,
    path: str | Path | None,
    *,
    title: str | None = None,
    language: str | None = None,
    steps: list[str] | tuple[str, ...] = (),
    lecture_date: str | None = None,
    class_days: str | None = None,
    max_bytes: int | None = None,
) -> tuple[Job, int]:
    """Save a file chosen on the page as a new job and put it in the queue.

    Gradio first saves the browser upload to a temporary file and hands us
    its `path`. We run the same checks as `POST /jobs`, in the same order
    (cheap checks before copying the file), then copy it into the job store.
    Returns the job and how many jobs are ahead of it in line. Raises
    UploadRejected with a message meant for the user.
    """
    if not path:
        raise UploadRejected("choose a recording to upload first")
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in AUDIO_EXTENSIONS:
        raise UploadRejected(
            f"unsupported file type {suffix or '(none)'!r}; "
            f"use one of {', '.join(sorted(AUDIO_EXTENSIONS))}"
        )
    try:
        # parse_job_options takes the same comma text as the API form field.
        options = parse_job_options(",".join(steps), lecture_date, class_days)
    except ValueError as error:
        raise UploadRejected(str(error)) from None
    if queue.is_full():
        raise UploadRejected("the job queue is full; try again in a minute")
    try:
        with open(path, "rb") as source:
            job = store.create(
                path.name,
                source,
                title=(title or "").strip() or None,
                language=(language or "").strip() or None,
                max_bytes=max_bytes,
                **options,
            )
    except (UploadTooLargeError, ValueError) as error:
        raise UploadRejected(str(error)) from None
    try:
        ahead = queue.submit(job.id)
    except QueueFullError:
        # Someone else took the last place while this file was being copied.
        store.delete(job.id)
        raise UploadRejected("the job queue is full; try again in a minute") from None
    return job, ahead


def readable_time(iso: str) -> str:
    """'2026-12-01T14:02:05Z' -> '2026-12-01 14:02 UTC' for display."""
    return iso.replace("T", " ").removesuffix("Z")[:16] + " UTC"


def job_label(job: Job) -> str:
    """One line for the job picker, e.g. 'Week 1 · done · 2026-12-01 14:02 UTC'."""
    return f"{job.title} · {job.status} · {readable_time(job.created_at)}"


def job_choices(store: JobStore) -> list[tuple[str, str]]:
    """(label, id) pairs for the picker, newest first.

    Gradio dropdowns accept (label, value) pairs: the user sees the label and
    our function receives the value, here the job id.
    """
    return [(job_label(job), job.id) for job in store.list()]


@dataclass
class JobPanel:
    """Everything the Lectures tab shows for one job, as plain data."""

    status: str  # "queued", "running", "done", "failed" or "" (no job)
    status_md: str
    transcript_md: str = ""
    notes_md: str = ""
    files: list[str] = field(default_factory=list)


def _read_output(store: JobStore, job: Job, name: str) -> str | None:
    """Text of a result file the job listed, or None if it has none."""
    if name not in job.outputs:
        return None
    try:
        return store.output_path(job.id, name).read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return None


def status_markdown(job: Job, position: int | None) -> str:
    """A short status block: state, place in line, errors, what was asked for."""
    lines = [f"### {job.title}", ""]
    if job.status == "queued":
        if position is None:
            state = "Queued"
        elif position == 0:
            state = "Queued: next in line"
        else:
            state = f"Queued: {position} job(s) ahead"
    elif job.status == "running":
        state = "Running: transcribing" + (" and writing notes" if job.steps else "")
    elif job.status == "done":
        state = "Done"
        if job.duration:
            minutes, seconds = divmod(round(job.duration), 60)
            state += f" ({minutes} min {seconds:02d} s of audio)"
    else:
        state = "Failed"
    lines.append(f"**Status:** {state}")
    lines.append("")
    lines.append(f"File `{job.filename}`, uploaded {readable_time(job.created_at)}")
    wanted = ", ".join(STEP_LABELS.get(s, s) for s in job.steps) or "transcript only"
    lines += ["", f"Requested: {wanted}"]
    if job.error:
        lines += ["", f"**Error:** {job.error}"]
    for problem in job.step_errors:
        lines += ["", f"**{problem['step']} failed:** {problem['error']}"]
    return "\n".join(lines)


def job_panel(store: JobStore, queue: JobQueue | None, job_id: str | None) -> JobPanel:
    """Build the Lectures tab content for one job id (or a hint if none)."""
    if not job_id:
        return JobPanel("", "_Pick a lecture above, or upload one first._")
    try:
        job = store.get(job_id)
    except JobNotFoundError:
        return JobPanel("", "_That job no longer exists._")
    position = queue.position(job.id) if queue is not None else None
    panel = JobPanel(job.status, status_markdown(job, position))
    if job.status != "done":
        waiting = "_Ready when the job is done._"
        panel.transcript_md = panel.notes_md = waiting
        if job.status == "failed":
            panel.transcript_md = panel.notes_md = "_The job failed; see above._"
        return panel

    panel.transcript_md = (
        _read_output(store, job, "transcript.md") or "_No transcript was written._"
    )
    notes = _read_output(store, job, "notes.md")
    if notes is not None:
        panel.notes_md = notes
    elif "notes" not in job.steps:
        panel.notes_md = "_Notes were not requested for this upload._"
    else:
        panel.notes_md = "_The notes stage failed; see the status above._"
    # Absolute paths of every result file, for Gradio's download list.
    panel.files = [
        str(store.output_path(job.id, name))
        for name in job.outputs
        if (store.job_dir(job.id) / name).is_file()
    ]
    return panel


# ---------------------------------------------------------------------------
# Gradio wiring
# ---------------------------------------------------------------------------


def build_ui(
    store: JobStore, queue: JobQueue, *, max_bytes: int | None = None
) -> gr.Blocks:
    """Lay out the page and connect its buttons to the functions above.

    Gradio's Blocks API reads like nested layout: everything created inside a
    `with gr.Tab(...)` block appears on that tab. An event such as
    `button.click(fn, inputs=[...], outputs=[...])` means: when clicked, call
    `fn` with the current values of `inputs` and put its return values into
    `outputs`, in order.
    """
    import gradio as gr

    def panel_values(job_id: str | None) -> tuple[Any, ...]:
        p = job_panel(store, queue, job_id)
        return p.status, p.status_md, p.transcript_md, p.notes_md, p.files or None

    def on_upload(path, title, steps, lecture_date, class_days, language):
        try:
            job, ahead = submit_upload(
                store,
                queue,
                path,
                title=title,
                language=language,
                steps=steps or [],
                lecture_date=lecture_date,
                class_days=class_days,
                max_bytes=max_bytes,
            )
        except UploadRejected as error:
            # gr.Warning pops up a small message box in the browser.
            gr.Warning(str(error))
            return (f"**Not uploaded:** {error}", gr.skip(), *[gr.skip()] * 5)
        message = (
            f"**Queued** `{job.title}` "
            f"({'next in line' if ahead == 0 else f'{ahead} job(s) ahead'}). "
            "Open the Lectures tab to follow it."
        )
        # Refresh the picker and select the new job, so the Lectures tab is
        # already showing it.
        picker = gr.update(choices=job_choices(store), value=job.id)
        return (message, picker, *panel_values(job.id))

    def on_pick(job_id):
        return panel_values(job_id)

    def on_refresh_list(job_id):
        ids = {value for _, value in job_choices(store)}
        return gr.update(
            choices=job_choices(store), value=job_id if job_id in ids else None
        )

    def on_tick(job_id, last_status):
        """Called by the timer: only redraw when the job's status changed.

        Re-sending the transcript every few seconds would reset the reader's
        scroll position, so unchanged parts are skipped (`gr.skip()` tells
        Gradio to leave that component as it is). The status line is always
        updated, because the place in line can change without the status.
        """
        p = job_panel(store, queue, job_id)
        if p.status == last_status:
            return p.status, p.status_md, gr.skip(), gr.skip(), gr.skip(), gr.skip()
        # The status changed, so the picker labels (which show it) are stale.
        picker_update = gr.update(choices=job_choices(store), value=job_id)
        return (
            p.status,
            p.status_md,
            p.transcript_md,
            p.notes_md,
            p.files or None,
            picker_update,
        )

    with gr.Blocks(title="notetaker", analytics_enabled=False) as demo:
        gr.Markdown(
            "# notetaker\nLecture recordings in, transcripts and study notes "
            "out, using only free and open models. "
            "The same jobs are available through the HTTP API at `/docs`."
        )
        # gr.State holds a per-browser-tab value between events; here the
        # last status we drew, so the timer knows when to redraw.
        last_status = gr.State("")

        with gr.Tab("Upload"):
            audio = gr.File(
                label="Lecture recording",
                file_types=sorted(AUDIO_EXTENSIONS),
                type="filepath",
            )
            title = gr.Textbox(label="Title", placeholder="e.g. Linear Algebra 1")
            steps = gr.CheckboxGroup(
                choices=[(STEP_LABELS.get(s, s), s) for s in STEP_ORDER],
                value=list(STEP_ORDER),
                label="Study materials (need an LLM: Ollama locally, or the "
                "Groq / Hugging Face free tier)",
            )
            with gr.Accordion("More options", open=False):
                language = gr.Textbox(
                    label="Language", placeholder="e.g. en (empty = detect)"
                )
                lecture_date = gr.Textbox(
                    label="Lecture date", placeholder="YYYY-MM-DD, for due dates"
                )
                class_days = gr.Textbox(
                    label="Class days", placeholder="e.g. mon,wed,fri"
                )
            upload_button = gr.Button("Transcribe", variant="primary")
            upload_message = gr.Markdown()

        with gr.Tab("Lectures"):
            with gr.Row():
                picker = gr.Dropdown(
                    choices=job_choices(store), label="Lecture", scale=4
                )
                refresh_button = gr.Button("Refresh list", scale=1)
            status_md = gr.Markdown("_Pick a lecture above, or upload one first._")
            with gr.Tab("Notes"):
                notes_md = gr.Markdown()
            with gr.Tab("Transcript"):
                transcript_md = gr.Markdown()
            with gr.Tab("Downloads"):
                # interactive=False: a download list, not an upload box.
                files = gr.File(
                    label="Result files", file_count="multiple", interactive=False
                )

        panel_outputs = [last_status, status_md, transcript_md, notes_md, files]
        upload_button.click(
            on_upload,
            inputs=[audio, title, steps, lecture_date, class_days, language],
            outputs=[upload_message, picker, *panel_outputs],
        )
        picker.change(on_pick, inputs=picker, outputs=panel_outputs)
        refresh_button.click(on_refresh_list, inputs=picker, outputs=picker)
        # The job list is read again whenever the page is (re)loaded.
        demo.load(on_refresh_list, inputs=picker, outputs=picker)
        timer = gr.Timer(POLL_SECONDS)
        timer.tick(
            on_tick, inputs=[picker, last_status], outputs=[*panel_outputs, picker]
        )
    return demo


def mount_ui(
    app: FastAPI, store: JobStore, queue: JobQueue, *, max_bytes: int | None = None
) -> FastAPI:
    """Add the page to a FastAPI app at /ui, sharing its store and queue.

    `allowed_paths` lets Gradio serve result files from the jobs folder for
    the Downloads tab; by default it refuses any file outside its own temp
    folder, a sensible safety rule. `job_panel` only ever lists files from a
    job's `outputs`, so uploads and job.json are never offered as links.
    (Someone who already knows a job's random 32-character id could still
    fetch its files, which is the same trust level as the API's
    /jobs/{id}/files route: fine for a personal app, and the reason a
    shared deployment would add sign-in.)
    """
    import gradio as gr

    demo = build_ui(store, queue, max_bytes=max_bytes)
    return gr.mount_gradio_app(
        app, demo, path=UI_PATH, allowed_paths=[str(store.root.resolve())]
    )
