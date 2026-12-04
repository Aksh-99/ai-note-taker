"""Tests for the Search tab of the web page (notetaker.ui_search, Step 7.3c).

A fake runner writes a small, real transcript.json into each job folder, the
same file the Whisper runner writes, so indexing and asking run for real
with the model-free hashing embedder and a FakeLLMClient: no model download,
no network, no browser. The last tests drive the real Gradio handlers; they
skip if Gradio is not installed.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")

from notetaker.ask import MODE_EXTRACTIVE, MODE_LLM  # noqa: E402
from notetaker.config import get_settings  # noqa: E402
from notetaker.job_queue import JobQueue  # noqa: E402
from notetaker.jobs import JobStore  # noqa: E402
from notetaker.llm import FakeLLMClient, LLMConfigError, LLMHTTPError  # noqa: E402
from notetaker.transcribe import Segment, Transcript  # noqa: E402
from notetaker.ui import submit_upload  # noqa: E402
from notetaker.ui_search import (  # noqa: E402
    NO_INDEX_TEXT,
    SearchIndex,
    answer_markdown,
    default_index_dir,
    index_status_markdown,
    lecture_filter_choices,
    search_lectures,
)

EMBEDDER = "hashing-256"

LECTURES = {
    "Linear Algebra 5": [
        "Today we study eigenvalues and eigenvectors of a square matrix.",
        "An eigenvector is a vector that the matrix only stretches, never rotates.",
        "To find eigenvalues we solve the characteristic polynomial.",
    ],
    "ML 2": [
        "Gradient descent updates the weights against the gradient of the loss.",
        "The learning rate controls the step size of each gradient update.",
    ],
}


def make_transcript(texts: list[str], seconds_each: float = 30.0) -> Transcript:
    segments = [
        Segment(
            id=i,
            start=i * seconds_each,
            end=(i + 1) * seconds_each,
            text=t,
            avg_logprob=-0.2,
            no_speech_prob=0.01,
        )
        for i, t in enumerate(texts)
    ]
    return Transcript(
        segments=segments,
        language="en",
        language_probability=1.0,
        duration=len(texts) * seconds_each,
        model="test",
    )


def transcript_runner(job, audio_path, out_dir):
    """Write the transcript for the lecture named by the job's title."""
    make_transcript(LECTURES[job.title]).save_json(out_dir / "transcript.json")
    return {"outputs": ["transcript.json"], "duration": 90.0}


def reply(answer: str, answerable: bool = True) -> str:
    return json.dumps({"answer": answer, "answerable": answerable})


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NOTETAKER_OUTPUT_DIR", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def jobs(tmp_path):
    return JobStore(tmp_path / "outputs" / "jobs")


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "lecture.mp3"
    path.write_bytes(b"fake audio")
    return path


def finish(jobs, audio, *titles):
    """Upload one job per title, run them all, return {title: job id}."""
    queue = JobQueue(jobs, transcript_runner)
    ids = {}
    for title in titles:
        job, _ = submit_upload(jobs, queue, audio, title=title)
        ids[title] = job.id
    assert queue.join(timeout=10)
    queue.stop()
    return ids


@pytest.fixture
def index(jobs):
    return SearchIndex(default_index_dir(jobs), embedder_name=EMBEDDER)


# ---- the index -------------------------------------------------------------


def test_index_sits_next_to_the_jobs_folder(jobs) -> None:
    assert default_index_dir(jobs) == jobs.root.parent / "index"


def test_empty_index(jobs, index) -> None:
    assert index.load() is None
    assert index_status_markdown(index) == NO_INDEX_TEXT
    assert lecture_filter_choices(None) == []
    assert "No finished lectures" in index.update_from_jobs(jobs)
    assert not index.exists()  # nothing to index, so nothing written


def test_update_from_jobs_uses_job_ids_and_titles(jobs, audio, index) -> None:
    ids = finish(jobs, audio, "Linear Algebra 5", "ML 2")
    message = index.update_from_jobs(jobs)
    assert message.startswith("**Index updated:**") and "2 added" in message
    store = index.load()
    assert sorted(store.lectures()) == sorted(ids.values())
    assert lecture_filter_choices(store) == [
        ("Linear Algebra 5", ids["Linear Algebra 5"]),
        ("ML 2", ids["ML 2"]),
    ]
    assert "**2 lecture(s) indexed**" in index_status_markdown(index)
    assert EMBEDDER in index_status_markdown(index)

    # Pressing the button again embeds nothing new (ingest is incremental).
    assert "2 unchanged" in index.update_from_jobs(jobs)


def test_new_upload_is_picked_up_and_the_store_reloads(jobs, audio, index) -> None:
    finish(jobs, audio, "Linear Algebra 5")
    index.update_from_jobs(jobs)
    assert len(index.load().lectures()) == 1
    finish(jobs, audio, "ML 2")
    assert "1 added" in index.update_from_jobs(jobs)
    assert len(index.load().lectures()) == 2  # reloaded, not the cached store


def test_deleted_job_is_pruned(jobs, audio, index) -> None:
    ids = finish(jobs, audio, "Linear Algebra 5", "ML 2")
    index.update_from_jobs(jobs)
    jobs.delete(ids["ML 2"])
    assert "1 removed" in index.update_from_jobs(jobs)
    assert index.load().lectures() == [ids["Linear Algebra 5"]]


def test_unreadable_transcript_is_reported(jobs, audio, index) -> None:
    ids = finish(jobs, audio, "Linear Algebra 5", "ML 2")
    (jobs.job_dir(ids["ML 2"]) / "transcript.json").write_text("{not json")
    message = index.update_from_jobs(jobs)
    assert "1 added" in message and f"could not read `{ids['ML 2']}`" in message


def test_missing_embedding_model_is_a_message(jobs, audio, monkeypatch) -> None:
    from notetaker import ingest
    from notetaker.embeddings import EmbeddingError

    def no_model(*args, **kwargs):
        raise EmbeddingError("sentence-transformers is not installed")

    monkeypatch.setattr(ingest, "make_embedder", no_model)
    finish(jobs, audio, "ML 2")
    message = SearchIndex(default_index_dir(jobs)).update_from_jobs(jobs)
    assert message.startswith("**Could not build the index:**")
    assert "hashing-512" in message


def test_broken_index_is_a_message(jobs, index) -> None:
    index.index_dir.mkdir(parents=True)
    index.manifest.write_text(json.dumps({"format_version": 999}))
    assert index_status_markdown(index).startswith("**Search index unavailable:**")
    result = search_lectures(index, "eigenvector?", None)
    assert result.markdown.startswith("**Search index unavailable:**")


# ---- asking ----------------------------------------------------------------


@pytest.fixture
def indexed(jobs, audio, index):
    ids = finish(jobs, audio, "Linear Algebra 5", "ML 2")
    index.update_from_jobs(jobs)
    return ids


def test_empty_question_and_no_index(index) -> None:
    assert search_lectures(index, "  ", None).markdown == "_Type a question first._"
    assert search_lectures(index, "eigenvector?", None).markdown == NO_INDEX_TEXT


def test_llm_answer_with_timestamped_citations(index, indexed) -> None:
    client = FakeLLMClient(replies=[reply("It is only stretched by the matrix [1].")])
    result = search_lectures(index, "What is an eigenvector?", lambda: client, k=3)
    answer = result.answer
    assert answer.mode == MODE_LLM and answer.llm_calls == 1
    cited = answer.citations[0]
    assert cited.title == "Linear Algebra 5"
    assert cited.lecture_id == indexed["Linear Algebra 5"]
    md = result.markdown
    assert "It is only stretched by the matrix [1]." in md
    assert f"1. **Linear Algebra 5** at `{cited.timestamp}`" in md
    assert "_Answered by fake · fake-model._" in md


def test_lecture_filter_and_stale_filter_values(index, indexed) -> None:
    client = FakeLLMClient(replies=[reply("Step size [1].")])
    only_ml = [indexed["ML 2"], "deleted-job-id"]
    result = search_lectures(
        index, "eigenvectors and step size", lambda: client, lecture_ids=only_ml
    )
    assert {c.lecture_id for c in result.answer.retrieved} == {indexed["ML 2"]}
    # Only stale ids left: the filter is dropped and every lecture is searched.
    result = search_lectures(
        index, "eigenvector", None, lecture_ids=["gone"], use_llm=False
    )
    assert result.answer.citations[0].title == "Linear Algebra 5"


def test_quote_mode_needs_no_llm(index, indexed) -> None:
    def boom():
        raise AssertionError("no client should be built")

    result = search_lectures(index, "What is an eigenvector?", boom, use_llm=False)
    assert result.answer.mode == MODE_EXTRACTIVE
    assert result.answer.warnings == []
    assert "No LLM used" in result.markdown


@pytest.mark.parametrize(
    "factory, reason",
    [
        (None, "the LLM is not available (no LLM is configured"),
        (
            lambda: (_ for _ in ()).throw(LLMConfigError("needs a free key\nmore")),
            "the LLM is not available (needs a free key)",
        ),
    ],
)
def test_falls_back_to_a_quote_when_no_llm(index, indexed, factory, reason) -> None:
    result = search_lectures(index, "What is an eigenvector?", factory)
    assert result.answer.mode == MODE_EXTRACTIVE
    assert result.answer.warnings[0].startswith(reason)
    assert "> Note:" in result.markdown and "Start Ollama" in result.markdown


def test_falls_back_when_the_llm_call_fails(index, indexed) -> None:
    class Down(FakeLLMClient):
        def chat(self, messages, **kwargs):
            raise LLMHTTPError("connection refused")

    result = search_lectures(index, "What is an eigenvector?", Down)
    assert result.answer.mode == MODE_EXTRACTIVE
    assert "the LLM call failed (connection refused)" in result.answer.warnings[0]


def test_falls_back_when_the_reply_is_never_usable(index, indexed) -> None:
    client = FakeLLMClient(replies=["not json at all"])
    result = search_lectures(index, "What is an eigenvector?", lambda: client)
    assert result.answer.mode == MODE_EXTRACTIVE
    assert client.calls  # the model was tried (and repaired) first
    assert "the LLM call failed" in result.answer.warnings[0]


def test_answer_markdown_shortens_long_passages(index, indexed) -> None:
    answer = search_lectures(index, "eigenvector", None, use_llm=False).answer
    md = answer_markdown(answer, excerpt_words=3)
    assert md.count(" ...") == 1
    assert md.endswith("\n")


# ---- the real Gradio handlers ----------------------------------------------


def _handler(demo, name):
    fns = demo.fns.values() if isinstance(demo.fns, dict) else demo.fns
    for block_fn in fns:
        if getattr(block_fn.fn, "__name__", "") == name:
            return block_fn.fn
    raise AssertionError(f"no handler named {name}")


def test_search_handlers_in_gradio(jobs, audio, index):
    pytest.importorskip("gradio")
    from notetaker.ui import build_ui

    ids = finish(jobs, audio, "Linear Algebra 5", "ML 2")
    client = FakeLLMClient(replies=[reply("Gradient descent steps downhill [1].")])
    demo = build_ui(
        jobs,
        JobQueue(jobs, transcript_runner),
        search=index,
        client_factory=lambda: client,
    )

    status, choices = _handler(demo, "on_search_load")([])
    assert status == NO_INDEX_TEXT and choices["choices"] == []

    message, status, choices = _handler(demo, "on_index")(["stale"])
    assert "2 added" in message and "2 lecture(s) indexed" in status
    assert ("ML 2", ids["ML 2"]) in choices["choices"]
    assert choices["value"] == []  # the stale selection was dropped

    md = _handler(demo, "on_ask")("What is gradient descent?", [ids["ML 2"]], True, 2)
    assert "Gradient descent steps downhill [1]." in md
    assert "**ML 2** at `00:00:00`" in md
    md = _handler(demo, "on_ask")("eigenvector", [], False, 5)
    assert "No LLM used" in md and "Linear Algebra 5" in md


def test_page_without_an_llm_defaults_to_quotes(jobs, index):
    pytest.importorskip("gradio")
    from notetaker.ui import build_ui

    demo = build_ui(
        jobs, JobQueue(jobs, transcript_runner), search=index, client_factory=None
    )
    # The checkbox starts unticked when the page has no LLM at all.
    config = demo.config if isinstance(demo.config, dict) else demo.get_config_file()
    checkboxes = [
        c["props"]
        for c in config["components"]
        if c.get("type") == "checkbox" and "LLM" in c["props"].get("label", "")
    ]
    assert checkboxes and checkboxes[0]["value"] is False
