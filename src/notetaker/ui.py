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

    Study tab    (inside Lectures, Step 7.3b) flip through the flashcards
                 and download them for Anki, or take the quiz one question
                 at a time with a running score. The logic lives in
                 notetaker.ui_study.

    Search tab   (Step 7.3c) ask a question about every indexed lecture and
                 get an answer with citations to lecture + timestamp. A
                 button adds finished uploads to the search index. The logic
                 lives in notetaker.ui_search.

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

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from notetaker.agent import STEP_ORDER
from notetaker.api import AUDIO_EXTENSIONS, parse_job_options
from notetaker.embeddings import EmbeddingError
from notetaker.job_queue import JobQueue, QueueFullError
from notetaker.jobs import Job, JobNotFoundError, JobStore, UploadTooLargeError
from notetaker.llm import LLMClient
from notetaker.ui_search import (
    SearchIndex,
    default_index_dir,
    index_status_markdown,
    lecture_filter_choices,
    search_lectures,
)
from notetaker.ui_study import (
    CardSession,
    QuizSession,
    answer_question,
    card_markdown,
    feedback_markdown,
    flip_card,
    load_card_session,
    load_quiz_session,
    move_card,
    move_question,
    option_choices,
    question_markdown,
    restart_quiz,
    score_markdown,
    shuffle_cards,
)
from notetaker.vectorstore import VectorStoreError

if TYPE_CHECKING:
    # Only for type hints: lets editors know what `gr.Blocks` is without
    # importing Gradio at runtime (see "Design for testing" above).
    import gradio as gr
    from fastapi import FastAPI

# Where the page lives inside the FastAPI app.
UI_PATH = "/ui"

# How often (seconds) an open page re-reads the selected job's status.
POLL_SECONDS = 3.0

# How many components the Study tab updates when a lecture is (re)loaded:
# card state, card text, flip button, Anki button, then quiz state, question,
# options, feedback and score. on_tick needs the count to skip them all.
STUDY_OUTPUTS = 9

# Shown on the Search tab until the page has loaded the index status.
NO_SEARCH_STATUS = "_Loading the search index..._"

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


def default_client_factory() -> LLMClient:
    """The LLM from settings (.env), built fresh for each question."""
    from notetaker.config import get_settings
    from notetaker.llm import make_client

    return make_client(get_settings())


def build_ui(
    store: JobStore,
    queue: JobQueue,
    *,
    max_bytes: int | None = None,
    search: SearchIndex | None = None,
    client_factory: Callable[[], LLMClient] | None = default_client_factory,
) -> gr.Blocks:
    """Lay out the page and connect its buttons to the functions above.

    `search` is the index the Search tab uses (default: `outputs/index`, next
    to the jobs folder). `client_factory` builds the LLM client for each
    question; tests pass one that returns a FakeLLMClient, and None means
    "no LLM", so answers are quoted passages.

    Gradio's Blocks API reads like nested layout: everything created inside a
    `with gr.Tab(...)` block appears on that tab. An event such as
    `button.click(fn, inputs=[...], outputs=[...])` means: when clicked, call
    `fn` with the current values of `inputs` and put its return values into
    `outputs`, in order.
    """
    import gradio as gr

    search = search or SearchIndex(default_index_dir(store))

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

    # ---- Study tab (Step 7.3b) ------------------------------------------
    # Each handler takes the session object kept in gr.State, calls one of
    # the pure functions from notetaker.ui_study, and returns the new
    # session plus whatever on screen depends on it.

    def card_values(session: CardSession) -> tuple[Any, ...]:
        flip_label = "Hide answer" if session.revealed else "Show answer"
        return session, card_markdown(session), gr.update(value=flip_label)

    def anki_update(session: CardSession) -> Any:
        # A DownloadButton's value is the file it serves; hide the button
        # when the job has no Anki CSV.
        return gr.update(value=session.csv_path, visible=bool(session.csv_path))

    def quiz_values(session: QuizSession) -> tuple[Any, ...]:
        radio = gr.update(
            choices=option_choices(session),
            value=session.chosen,
            # Lock the options once answered, so the first answer counts.
            interactive=session.current is not None and session.chosen is None,
        )
        return (
            session,
            question_markdown(session),
            radio,
            feedback_markdown(session),
            score_markdown(session),
        )

    def study_values(job_id: str | None) -> tuple[Any, ...]:
        cards = load_card_session(store, job_id)
        quiz = load_quiz_session(store, job_id)
        return (*card_values(cards), anki_update(cards), *quiz_values(quiz))

    def on_flip(session):
        return card_values(flip_card(session))

    def on_next_card(session):
        return card_values(move_card(session, 1))

    def on_prev_card(session):
        return card_values(move_card(session, -1))

    def on_shuffle(session):
        return card_values(shuffle_cards(session))

    def on_check(session, choice):
        if session.current is not None and session.chosen is None and choice is None:
            gr.Warning("pick an answer first")
        return quiz_values(answer_question(session, choice))

    def on_next_question(session):
        return quiz_values(move_question(session, 1))

    def on_prev_question(session):
        return quiz_values(move_question(session, -1))

    def on_restart(session):
        return quiz_values(restart_quiz(session))

    # ---- Search tab (Step 7.3c) -----------------------------------------

    def search_status_values(selected: list[str] | None) -> tuple[Any, ...]:
        """Index summary line plus fresh choices for the lecture filter."""
        try:
            choices = lecture_filter_choices(search.load())
        except (VectorStoreError, EmbeddingError):  # the status line says why
            choices = []
        ids = {value for _, value in choices}
        keep = [lid for lid in selected or [] if lid in ids]
        return index_status_markdown(search), gr.update(choices=choices, value=keep)

    def on_index(selected):
        message = search.update_from_jobs(store)
        return (message, *search_status_values(selected))

    def on_ask(question, selected, use_llm, k):
        result = search_lectures(
            search,
            question,
            client_factory,
            k=k,
            lecture_ids=selected,
            use_llm=bool(use_llm),
        )
        return result.markdown

    def on_search_load(selected):
        return search_status_values(selected)

    def on_pick(job_id):
        return (*panel_values(job_id), *study_values(job_id))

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
            # Also leaves the Study tab alone, so a quiz in progress is kept.
            skips = [gr.skip()] * (4 + STUDY_OUTPUTS)
            return (p.status, p.status_md, *skips)
        # The status changed, so the picker labels (which show it) are stale.
        picker_update = gr.update(choices=job_choices(store), value=job_id)
        return (
            p.status,
            p.status_md,
            p.transcript_md,
            p.notes_md,
            p.files or None,
            picker_update,
            # e.g. the job just finished: its flashcards and quiz now exist.
            *study_values(job_id),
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
            with gr.Tab("Study"):
                with gr.Tab("Flashcards"):
                    card_state = gr.State(CardSession())
                    card_md = gr.Markdown("_Pick a lecture above to study it._")
                    with gr.Row():
                        prev_card = gr.Button("Previous")
                        flip_button = gr.Button("Show answer", variant="primary")
                        next_card = gr.Button("Next")
                        shuffle_button = gr.Button("Shuffle")
                    anki_button = gr.DownloadButton(
                        "Download Anki CSV", visible=False, variant="secondary"
                    )
                    gr.Markdown(
                        "_In Anki: File > Import, choose the CSV. Its header "
                        "lines set the deck name, note type and tags._"
                    )
                with gr.Tab("Quiz"):
                    quiz_state = gr.State(QuizSession())
                    question_md = gr.Markdown("_Pick a lecture above to study it._")
                    options = gr.Radio(choices=[], label="Your answer", type="value")
                    with gr.Row():
                        prev_question = gr.Button("Previous")
                        check_button = gr.Button("Check", variant="primary")
                        next_question = gr.Button("Next")
                        restart_button = gr.Button("Start over")
                    feedback_md = gr.Markdown()
                    score_md = gr.Markdown()
            with gr.Tab("Downloads"):
                # interactive=False: a download list, not an upload box.
                files = gr.File(
                    label="Result files", file_count="multiple", interactive=False
                )

        with gr.Tab("Search"):
            search_status = gr.Markdown(NO_SEARCH_STATUS)
            with gr.Row():
                index_button = gr.Button("Add finished lectures to the index")
            index_message = gr.Markdown()
            question = gr.Textbox(
                label="Question",
                placeholder="e.g. What is an eigenvector?",
                lines=2,
            )
            with gr.Row():
                lecture_filter = gr.Dropdown(
                    choices=[],
                    value=[],
                    multiselect=True,
                    label="Only these lectures (empty = all)",
                    scale=3,
                )
                top_k = gr.Slider(
                    1, 10, value=5, step=1, label="Passages to use", scale=1
                )
            use_llm = gr.Checkbox(
                value=client_factory is not None,
                label="Write the answer with the LLM (off = quote the best passage)",
            )
            ask_button = gr.Button("Ask", variant="primary")
            answer_md = gr.Markdown()

        panel_outputs = [last_status, status_md, transcript_md, notes_md, files]
        card_outputs = [card_state, card_md, flip_button]
        quiz_outputs = [quiz_state, question_md, options, feedback_md, score_md]
        study_outputs = [*card_outputs, anki_button, *quiz_outputs]
        assert len(study_outputs) == STUDY_OUTPUTS
        upload_button.click(
            on_upload,
            inputs=[audio, title, steps, lecture_date, class_days, language],
            outputs=[upload_message, picker, *panel_outputs],
        )
        picker.change(on_pick, inputs=picker, outputs=panel_outputs + study_outputs)
        flip_button.click(on_flip, inputs=card_state, outputs=card_outputs)
        next_card.click(on_next_card, inputs=card_state, outputs=card_outputs)
        prev_card.click(on_prev_card, inputs=card_state, outputs=card_outputs)
        shuffle_button.click(on_shuffle, inputs=card_state, outputs=card_outputs)
        check_button.click(on_check, inputs=[quiz_state, options], outputs=quiz_outputs)
        next_question.click(on_next_question, inputs=quiz_state, outputs=quiz_outputs)
        prev_question.click(on_prev_question, inputs=quiz_state, outputs=quiz_outputs)
        restart_button.click(on_restart, inputs=quiz_state, outputs=quiz_outputs)
        refresh_button.click(on_refresh_list, inputs=picker, outputs=picker)
        search_outputs = [search_status, lecture_filter]
        index_button.click(
            on_index,
            inputs=lecture_filter,
            outputs=[index_message, *search_outputs],
        )
        ask_inputs = [question, lecture_filter, use_llm, top_k]
        ask_button.click(on_ask, inputs=ask_inputs, outputs=answer_md)
        # Pressing Enter in the question box asks too.
        question.submit(on_ask, inputs=ask_inputs, outputs=answer_md)
        demo.load(on_search_load, inputs=lecture_filter, outputs=search_outputs)
        # The job list is read again whenever the page is (re)loaded.
        demo.load(on_refresh_list, inputs=picker, outputs=picker)
        timer = gr.Timer(POLL_SECONDS)
        timer.tick(
            on_tick,
            inputs=[picker, last_status],
            outputs=[*panel_outputs, picker, *study_outputs],
        )
    return demo


def mount_ui(
    app: FastAPI,
    store: JobStore,
    queue: JobQueue,
    *,
    max_bytes: int | None = None,
    **options: Any,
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

    # `**options` passes any extra keyword arguments (search, client_factory)
    # straight on to build_ui.
    demo = build_ui(store, queue, max_bytes=max_bytes, **options)
    return gr.mount_gradio_app(
        app, demo, path=UI_PATH, allowed_paths=[str(store.root.resolve())]
    )
