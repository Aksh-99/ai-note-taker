"""Search across lectures on the web page (Step 7.3c).

The Search tab of the page (ui.py) lets a student type a question and get an
answer with citations like "Linear Algebra 5 [00:12:41]", using the Phase 5
search index and `notetaker.ask`. This module holds the logic as plain
Python with no Gradio in it, so the tests can call it directly (the same
"Design for testing" rule as ui.py and ui_study.py).

Where the index lives
    The page keeps its own index in a folder next to the jobs folder:

        outputs/jobs/<job id>/transcript.json   (written by each upload)
        outputs/index/                          (this tab's search index)

    The "Add finished lectures to the index" button runs the Step 5.2 ingest
    over the jobs folder. Ingest is incremental (it fingerprints each
    transcript with a hash), so pressing the button again only embeds new
    uploads. Each job folder is named by the job id, so the job id becomes
    the lecture id, and the job's title (from the upload form) becomes the
    lecture title shown in citations.

Answering without an LLM
    If no LLM is reachable (Ollama not running, no free Groq / Hugging Face
    key), the tab still works: it falls back to the "extractive" answer from
    Step 5.3, the best matching passage quoted word for word with its
    timestamp, and says why. A search page that errors whenever the laptop
    is offline would be frustrating; a quoted passage is still useful.

Thread safety
    A web server handles several browser requests at the same time, each on
    its own thread. Two of them must not change the index at once (two
    ingests writing the same files), and a question must not read a half
    written index. `SearchIndex` uses a lock (`threading.Lock`): a token only
    one thread can hold at a time, taken with `with self._lock:`. Any other
    thread reaching that line waits until the holder is done.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from notetaker.ask import DEFAULT_K, MODE_EXTRACTIVE, Answer, AskError, ask
from notetaker.embeddings import EmbeddingError
from notetaker.ingest import IngestError, find_transcripts, ingest_folder
from notetaker.jobs import JobStore
from notetaker.llm import LLMClient, LLMError
from notetaker.vectorstore import MANIFEST_FILE, VectorStore, VectorStoreError

# Name of the index folder, placed next to the jobs folder.
INDEX_FOLDER = "index"

# How many words of each cited passage the answer shows under "Sources".
EXCERPT_WORDS = 40

# The sentence on the tab when there is no index yet.
NO_INDEX_TEXT = (
    "_No lectures are indexed yet. Upload a lecture, wait until it is done, "
    'then press "Add finished lectures to the index"._'
)

# Signature of the function that builds an LLM client when a question is
# asked. A function (instead of a ready client) means the page can start
# with no LLM configured, and a fix to .env takes effect on the next
# question without restarting anything.
ClientFactory = Callable[[], LLMClient]


def default_index_dir(jobs: JobStore) -> Path:
    """`outputs/jobs` -> `outputs/index`: the page's index sits beside its jobs."""
    return jobs.root.parent / INDEX_FOLDER


@dataclass
class SearchIndex:
    """The page's search index on disk, loaded once and reloaded on change.

    Loading a FAISS index (and the embedding model behind it) takes a moment,
    so the loaded store is kept in memory between questions. It is reloaded
    only when the index folder's manifest file changes, which we detect from
    its modification time ("mtime"): `save()` rewrites the manifest, so a new
    mtime means "someone re-saved the index, read it again".

    `embedder_name` is the model used when the FIRST index is built (None =
    NOTETAKER_EMBEDDING_MODEL from settings). An existing index always keeps
    the model that built it. Tests pass "hashing-256", a small model-free
    embedder, so they never download anything.
    """

    index_dir: Path
    embedder_name: str | None = None
    _store: VectorStore | None = field(default=None, init=False, repr=False)
    _loaded_mtime: float | None = field(default=None, init=False, repr=False)
    # field(default_factory=...) gives every SearchIndex its own lock.
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.index_dir = Path(self.index_dir)

    @property
    def manifest(self) -> Path:
        return self.index_dir / MANIFEST_FILE

    def exists(self) -> bool:
        return self.manifest.is_file()

    def load(self) -> VectorStore | None:
        """The current store, or None when no index has been built yet.

        Raises VectorStoreError / EmbeddingError if the index is broken or
        its embedding model cannot be loaded.
        """
        with self._lock:
            return self._load_locked()

    def _load_locked(self) -> VectorStore | None:
        # Callers already hold the lock (threading.Lock cannot be taken twice
        # by the same thread, so this helper must not take it again).
        if not self.exists():
            self._store, self._loaded_mtime = None, None
            return None
        mtime = self.manifest.stat().st_mtime
        if self._store is None or mtime != self._loaded_mtime:
            self._store = VectorStore.load(self.index_dir)
            self._loaded_mtime = mtime
        return self._store

    def update_from_jobs(self, jobs: JobStore) -> str:
        """Index every finished upload's transcript; return a summary line.

        Jobs whose upload was deleted are pruned from the index, because this
        index belongs to the page and should mirror its job list.
        """
        if not find_transcripts(jobs.root):
            return "_No finished lectures to index yet._"
        # Lecture id = job folder name = job id, so job titles map directly.
        titles = {job.id: job.title for job in jobs.list()}
        with self._lock:
            try:
                report = ingest_folder(
                    jobs.root,
                    self.index_dir,
                    embedder_name=self.embedder_name,
                    titles=titles,
                    prune=True,
                )
            except EmbeddingError as error:
                return (
                    f"**Could not build the index:** {error}. "
                    "Or set NOTETAKER_EMBEDDING_MODEL=hashing-512 for a "
                    "model-free index (less accurate)."
                )
            except (IngestError, VectorStoreError) as error:
                return f"**Could not build the index:** {error}"
            # Force a reload on the next question even if the file system's
            # mtime resolution hid the change (some only store whole seconds).
            self._store = None
        failed = [r for r in report.results if r.status == "failed"]
        lines = [f"**Index updated:** {report.summary()}"]
        for result in failed:
            lines.append(f"- could not read `{result.lecture_id}`: {result.reason}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# What the tab shows
# ---------------------------------------------------------------------------


def lecture_titles(store: VectorStore) -> dict[str, str]:
    """lecture id -> title, from the passages (the index has no other table)."""
    titles: dict[str, str] = {}
    for passage in store.passages:
        titles.setdefault(passage.lecture_id, passage.title or passage.lecture_id)
    return titles


def lecture_filter_choices(store: VectorStore | None) -> list[tuple[str, str]]:
    """(title, lecture id) pairs for the "only search these lectures" box."""
    if store is None:
        return []
    titles = lecture_titles(store)
    return sorted(((title, lid) for lid, title in titles.items()), key=lambda c: c[0])


def index_status_markdown(index: SearchIndex) -> str:
    """One line about the index: how much is searchable, or why nothing is."""
    try:
        store = index.load()
    except (VectorStoreError, EmbeddingError) as error:
        return f"**Search index unavailable:** {error}"
    if store is None or len(store) == 0:
        return NO_INDEX_TEXT
    n_lectures = len(store.lectures())
    return (
        f"**{n_lectures} lecture(s) indexed** ({len(store)} passages, "
        f"embedded with `{store.name}`)."
    )


def answer_markdown(answer: Answer, excerpt_words: int = EXCERPT_WORDS) -> str:
    """The answer, then each cited passage with its lecture and timestamp.

    Unlike `Answer.to_markdown` (made for a terminal), this puts the
    timestamp first and in code style, so it is easy to spot and type into a
    video player's seek bar.
    """
    lines = [answer.text, ""]
    if answer.citations:
        lines += ["**Sources**", ""]
        for c in answer.citations:
            words = c.text.split()
            excerpt = " ".join(words[:excerpt_words])
            if len(words) > excerpt_words:
                excerpt += " ..."
            lines.append(
                f"{c.number}. **{c.title or c.lecture_id}** at `{c.timestamp}` "
                f"(similarity {c.score:.2f}): {excerpt}"
            )
        lines.append("")
    for warning in answer.warnings:
        lines += [f"> Note: {warning}", ""]
    if answer.mode == "llm" and answer.model:
        lines.append(f"_Answered by {answer.provider} · {answer.model}._")
    elif answer.mode == MODE_EXTRACTIVE:
        lines.append("_No LLM used: this is the best matching passage, quoted._")
    return "\n".join(lines).rstrip() + "\n"


@dataclass
class SearchResult:
    """What one press of "Ask" produced: Markdown for the page, plus data."""

    markdown: str
    answer: Answer | None = None


def search_lectures(
    index: SearchIndex,
    question: str | None,
    client_factory: ClientFactory | None,
    *,
    k: int = DEFAULT_K,
    lecture_ids: list[str] | None = None,
    use_llm: bool = True,
) -> SearchResult:
    """Answer a question from the indexed lectures, for the Search tab.

    Never raises for problems a user can cause or fix (empty question, no
    index, no LLM): each becomes a message on the page instead. When the LLM
    cannot be reached or never gives a usable reply, the answer falls back
    to the quoted best passage, with a note saying why.
    """
    question = (question or "").strip()
    if not question:
        return SearchResult("_Type a question first._")
    try:
        store = index.load()
    except (VectorStoreError, EmbeddingError) as error:
        return SearchResult(f"**Search index unavailable:** {error}")
    if store is None or len(store) == 0:
        return SearchResult(NO_INDEX_TEXT)
    # Ignore filter values for lectures no longer in the index (for example
    # a job deleted since the page loaded); an empty filter means "all".
    known = set(store.lectures())
    lecture_ids = [lid for lid in lecture_ids or [] if lid in known] or None
    k = max(1, int(k))

    fallback_reason: str | None = None
    client: Any = None
    if use_llm:
        try:
            if client_factory is None:
                raise LLMError("no LLM is configured for the page")
            client = client_factory()
        except (LLMError, ValidationError) as error:
            fallback_reason = f"the LLM is not available ({_first_line(error)})"

    if use_llm and fallback_reason is None:
        try:
            answer = ask(store, question, client, k=k, lecture_ids=lecture_ids)
            return SearchResult(answer_markdown(answer), answer)
        except (AskError, LLMError) as error:
            fallback_reason = f"the LLM call failed ({_first_line(error)})"

    answer = ask(store, question, k=k, lecture_ids=lecture_ids, use_llm=False)
    if fallback_reason is not None:
        answer.warnings.append(
            f"{fallback_reason}, so this is the best matching passage instead. "
            "Start Ollama, or set a free Groq / Hugging Face key in .env."
        )
    return SearchResult(answer_markdown(answer), answer)


def _first_line(error: Exception) -> str:
    """The first line of an error message: config errors can be very long."""
    text = str(error).strip()
    return text.splitlines()[0] if text else type(error).__name__
