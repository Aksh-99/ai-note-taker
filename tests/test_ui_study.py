"""Tests for the Study tab of the web page (notetaker.ui_study, Step 7.3b).

A fake runner writes a small, valid flashcards.json / flashcards.csv /
quiz.json into the job folder, the same files the real notes stage writes,
so the tests need no model, LLM or browser. The last tests drive the real
Gradio handlers; they skip if Gradio is not installed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")

from notetaker.config import get_settings  # noqa: E402
from notetaker.flashcards import (  # noqa: E402
    Flashcard,
    FlashcardDeck,
    write_flashcards,
)
from notetaker.job_queue import JobQueue  # noqa: E402
from notetaker.jobs import JobStore  # noqa: E402
from notetaker.quiz import Quiz, QuizQuestion, write_quiz  # noqa: E402
from notetaker.ui import submit_upload  # noqa: E402
from notetaker.ui_study import (  # noqa: E402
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
    quiz_score,
    restart_quiz,
    score_markdown,
    shuffle_cards,
)

CARDS = [
    ("What is an eigenvector?", "A vector only scaled by A", 65.0),
    ("What does det(A) = 0 mean?", "A is not invertible", 130.0),
    ("What is the trace?", "The sum of the diagonal", 200.0),
]

QUESTIONS = [
    # (question, options, index of the key, explanation, seconds)
    ("Av = lambda v defines?", ["a norm", "an eigenvector", "a basis"], 1, "", 65),
    ("det(A) = 0 means A is?", ["singular", "orthogonal", "square"], 0, "No inv.", 130),
    ("Trace equals the sum of?", ["rows", "eigenvalues", "columns"], 1, "", 200),
]  # fmt: skip


def make_deck(cards=CARDS) -> FlashcardDeck:
    return FlashcardDeck(
        title="Week 1",
        cards=[
            Flashcard(question=q, answer=a, source_time=t, origin="llm", support=1.0)
            for q, a, t in cards
        ],
        model="fake",
        provider="fake",
        chunks=1,
        llm_calls=1,
    )


def make_quiz(questions=QUESTIONS) -> Quiz:
    return Quiz(
        title="Week 1",
        questions=[
            QuizQuestion(
                question=q,
                options=opts,
                answer=key,
                explanation=why,
                source_time=t,
                origin="llm",
                support=1.0,
            )
            for q, opts, key, why, t in questions
        ],
        model="fake",
        provider="fake",
        chunks=1,
        llm_calls=1,
    )


def study_runner(job, audio_path, out_dir):
    """Transcript, plus flashcards and a quiz when the job asked for them."""
    (out_dir / "transcript.md").write_text("# Week 1\n")
    outputs = ["transcript.md"]
    if "flashcards" in job.steps:
        outputs += [p.name for p in write_flashcards(make_deck(), out_dir)]
    if "quiz" in job.steps:
        outputs += [p.name for p in write_quiz(make_quiz(), out_dir)]
    return {"outputs": outputs, "duration": 60.0}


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


def finished_job(store, audio, steps=("flashcards", "quiz")):
    """Upload, run to the end with study_runner, return the job id."""
    queue = JobQueue(store, study_runner)
    job, _ = submit_upload(store, queue, audio, title="Week 1", steps=list(steps))
    assert queue.join(timeout=10)
    queue.stop()
    return job.id


class Parked(JobQueue):
    def start(self) -> None:  # never run: the job stays queued
        pass


# ---- loading: the reasons there is nothing to study ------------------------


def test_nothing_picked_or_missing_job(store):
    assert "Pick a lecture" in load_card_session(store, None).message
    assert "no longer exists" in load_quiz_session(store, "0" * 32).message


def test_job_not_done_yet(store, audio):
    job, _ = submit_upload(store, Parked(store, study_runner), audio, steps=["quiz"])
    assert "Ready when the job is done" in load_quiz_session(store, job.id).message


def test_not_requested(store, audio):
    job_id = finished_job(store, audio, steps=["quiz"])
    cards = load_card_session(store, job_id)
    assert cards.cards == ()
    assert cards.message == "_No flashcards requested for this upload._"
    assert load_quiz_session(store, job_id).questions  # the quiz is there


def test_stage_failed_shows_reason(store, audio):
    job_id = finished_job(store, audio)
    store.update(
        job_id,
        outputs=["transcript.md"],
        step_errors=[{"step": "quiz", "error": "LLMError: no API key"}],
    )
    assert "quiz stage failed: LLMError: no API key" in (
        load_quiz_session(store, job_id).message
    )
    # flashcards.json is no longer listed in outputs, so it is not read.
    assert "No flashcards were written" in load_card_session(store, job_id).message


def test_invalid_file_is_reported_not_raised(store, audio):
    job_id = finished_job(store, audio)
    store.output_path(job_id, "quiz.json").write_text('{"title": 1}')
    assert "Could not read quiz.json" in load_quiz_session(store, job_id).message


def test_empty_deck_and_quiz(store, audio):
    job_id = finished_job(store, audio)
    folder = store.job_dir(job_id)
    write_flashcards(make_deck(cards=[]), folder)
    write_quiz(make_quiz(questions=[]), folder)
    assert "deck is empty" in load_card_session(store, job_id).message
    assert "quiz is empty" in load_quiz_session(store, job_id).message


# ---- flashcards -------------------------------------------------------------


def test_card_session_flip_and_move(store, audio):
    session = load_card_session(store, finished_job(store, audio))
    assert session.csv_path and session.csv_path.endswith("flashcards.csv")
    text = card_markdown(session)
    assert "**Card 1 of 3**" in text and "What is an eigenvector?" in text
    assert "only scaled" not in text  # answer hidden at first

    shown = flip_card(session)
    assert "> A vector only scaled by A" in card_markdown(shown)
    assert "`[00:01:05]`" in card_markdown(shown)
    assert flip_card(shown).revealed is False  # flips back

    nxt = move_card(shown, 1)
    assert nxt.revealed is False  # a new card starts as a question
    assert "det(A) = 0" in card_markdown(nxt)
    # Wrap around both ends.
    assert move_card(session, -1).current.question == "What is the trace?"
    assert move_card(session, 3).current == session.current
    # The old session is untouched (immutable state).
    assert session.pos == 0 and session.revealed is False


def test_shuffle_is_a_permutation_and_repeatable(store, audio):
    session = move_card(load_card_session(store, finished_job(store, audio)), 2)
    mixed = shuffle_cards(session, seed=3)
    assert sorted(mixed.order) == [0, 1, 2]
    assert mixed.pos == 0
    assert shuffle_cards(session, seed=3).order == mixed.order
    seen = [move_card(mixed, k).current.question for k in range(3)]
    assert sorted(seen) == sorted(q for q, _, _ in CARDS)


def test_empty_card_session_actions_are_safe():
    empty = CardSession(message="_none_")
    for result in (flip_card(empty), move_card(empty, 1), shuffle_cards(empty)):
        assert result == empty
    assert card_markdown(empty) == "_none_"


# ---- quiz -------------------------------------------------------------------


def test_quiz_answer_feedback_and_score(store, audio):
    session = load_quiz_session(store, finished_job(store, audio))
    assert "**Question 1 of 3**" in question_markdown(session)
    assert option_choices(session) == [
        ("A. a norm", 0),
        ("B. an eigenvector", 1),
        ("C. a basis", 2),
    ]
    assert feedback_markdown(session) == ""
    assert "Score appears here" in score_markdown(session)

    right = answer_question(session, 1)
    assert "**Correct:** B. an eigenvector" in feedback_markdown(right)
    assert "`[00:01:05]`" in feedback_markdown(right)
    # Locked: a second answer to the same question is ignored.
    assert answer_question(right, 0) == right
    assert quiz_score(right) == (1, 1, 3)

    wrong = answer_question(move_question(right, 1), 2)
    feedback = feedback_markdown(wrong)
    assert "You picked C. square" in feedback
    assert "**Answer:** A. singular" in feedback
    assert "No inv." in feedback
    score = score_markdown(wrong)
    assert "1 / 2 correct (50%), 1 still to answer" in score
    assert "- Q2: det(A) = 0 means A is? `[00:02:10]`" in score

    done = answer_question(move_question(wrong, 1), 1)
    assert "2 / 3 correct (67%). Quiz finished!" in score_markdown(done)

    # Going back shows the answer given earlier.
    assert move_question(done, -2).chosen == 1


def test_quiz_ignores_bad_choices_and_stops_at_ends(store, audio):
    session = load_quiz_session(store, finished_job(store, audio))
    assert answer_question(session, None) == session
    assert answer_question(session, 7) == session
    assert move_question(session, -1).index == 0
    assert move_question(session, 10).index == 2


def test_restart_clears_answers(store, audio):
    session = load_quiz_session(store, finished_job(store, audio))
    played = move_question(answer_question(session, 0), 2)
    fresh = restart_quiz(played)
    assert fresh.index == 0 and fresh.answers == (None, None, None)
    assert quiz_score(fresh) == (0, 0, 3)


def test_empty_quiz_session_is_safe():
    empty = QuizSession(message="_none_")
    assert option_choices(empty) == []
    assert answer_question(empty, 0) == empty
    assert move_question(empty, 1) == empty
    assert question_markdown(empty) == "_none_"
    assert feedback_markdown(empty) == score_markdown(empty) == ""


# ---- the real Gradio handlers ----------------------------------------------


def _handler(demo, name):
    fns = demo.fns.values() if isinstance(demo.fns, dict) else demo.fns
    for block_fn in fns:
        if getattr(block_fn.fn, "__name__", "") == name:
            return block_fn.fn
    raise AssertionError(f"no handler named {name}")


def test_study_handlers_in_gradio(store, audio):
    pytest.importorskip("gradio")
    from notetaker.ui import STUDY_OUTPUTS, build_ui

    job_id = finished_job(store, audio)
    demo = build_ui(store, JobQueue(store, study_runner))

    picked = _handler(demo, "on_pick")(job_id)
    study = picked[5:]
    assert len(study) == STUDY_OUTPUTS
    cards, card_text, flip_label, anki = study[:4]
    assert "**Card 1 of 3**" in card_text
    assert flip_label["value"] == "Show answer"
    assert anki["visible"] is True and anki["value"].endswith("flashcards.csv")
    quiz, question, radio, feedback, score = study[4:]
    assert "Question 1 of 3" in question
    assert radio["interactive"] is True and radio["value"] is None

    cards, card_text, flip_label = _handler(demo, "on_flip")(cards)
    assert "A vector only scaled by A" in card_text
    assert flip_label["value"] == "Hide answer"
    cards, card_text, _ = _handler(demo, "on_next_card")(cards)
    assert "det(A) = 0" in card_text
    cards, _, _ = _handler(demo, "on_prev_card")(cards)
    assert cards.pos == 0
    assert sorted(_handler(demo, "on_shuffle")(cards)[0].order) == [0, 1, 2]

    with pytest.warns(UserWarning, match="pick an answer"):
        _handler(demo, "on_check")(quiz, None)
    quiz, _, radio, feedback, score = _handler(demo, "on_check")(quiz, 1)
    assert "**Correct:**" in feedback
    assert radio["interactive"] is False  # locked after checking
    assert "1 / 1 correct" in score
    quiz, question, radio, feedback, _ = _handler(demo, "on_next_question")(quiz)
    assert "Question 2 of 3" in question and feedback == ""
    assert radio["interactive"] is True
    quiz, *_ = _handler(demo, "on_prev_question")(quiz)
    assert quiz.index == 0
    quiz, *_ = _handler(demo, "on_restart")(quiz)
    assert quiz.answers == (None, None, None)


def test_study_tab_for_job_without_materials(store, audio):
    pytest.importorskip("gradio")
    from notetaker.ui import build_ui

    job_id = finished_job(store, audio, steps=())
    demo = build_ui(store, JobQueue(store, study_runner))
    study = _handler(demo, "on_pick")(job_id)[5:]
    assert "No flashcards requested" in study[1]
    assert study[3]["visible"] is False  # no Anki button
    assert "No quiz requested" in study[5]
    assert study[6]["interactive"] is False
