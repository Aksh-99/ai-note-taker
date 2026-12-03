"""Flashcard and quiz logic for the web page (Step 7.3b), with no Gradio in it.

The Lectures tab of the page (notetaker.ui) gets a Study sub-tab with:

    Flashcards  one card at a time: read the question, press "Show answer",
                move to the previous / next card or shuffle the deck. A
                button downloads the Anki CSV made in Step 3.5.
    Quiz        one multiple-choice question at a time. Pick an option and
                press "Check": you see right / wrong, the explanation and the
                moment in the lecture to rewatch. A running score and a list
                of missed questions (with timestamps) sit below.

Why a separate module:
    Like the top half of ui.py, everything here is plain Python that knows
    nothing about Gradio, so the tests can drive a whole study session
    (flip, next, shuffle, answer, score) with ordinary function calls.

Why frozen dataclasses:
    A Gradio page keeps per-browser-tab memory in `gr.State`. Each button
    press hands our function the current state and stores whatever we
    return as the new state. We make the state objects immutable
    (`frozen=True`) and have every action return a *new* object via
    `dataclasses.replace`, instead of editing the old one in place. That
    makes each action a pure function, state in -> state out, the same idea
    as a function in math: easy to test, and two browser tabs can never
    accidentally share and change the same object.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TypeVar

from notetaker.export import format_timestamp
from notetaker.flashcards import Flashcard, load_flashcards
from notetaker.jobs import JobNotFoundError, JobStore
from notetaker.quiz import LETTERS, QuizQuestion, load_quiz

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Finding the study files of a job
# ---------------------------------------------------------------------------


def load_job_file(
    store: JobStore,
    job_id: str | None,
    *,
    step: str,
    filename: str,
    loader: Callable[[str], T],
) -> tuple[T | None, str]:
    """Load one study file (e.g. flashcards.json) of a job, or say why not.

    Returns (object, "") on success, or (None, message for the page). The
    message distinguishes the cases a student would want told apart: no
    lecture picked, still processing, the material was never requested,
    or the stage ran and failed (with the reason from the job record).
    """
    if not job_id:
        return None, "_Pick a lecture above to study it._"
    try:
        job = store.get(job_id)
    except JobNotFoundError:
        return None, "_That job no longer exists._"
    if job.status == "failed":
        return None, "_The job failed; see the status above._"
    if job.status != "done":
        return None, "_Ready when the job is done._"
    if step not in job.steps:
        return None, f"_No {step} requested for this upload._"
    for problem in job.step_errors:
        if problem.get("step") == step:
            return None, f"_The {step} stage failed: {problem.get('error', '')}_"
    if filename not in job.outputs:
        return None, f"_No {step} were written for this lecture._"
    try:
        return loader(str(store.output_path(job.id, filename))), ""
    except (OSError, ValueError) as error:
        # ValueError: the file exists but does not match the schema.
        return None, f"_Could not read {filename}: {error}_"


def _at(seconds: float) -> str:
    """Timestamp in the same `[HH:MM:SS]` style as the notes."""
    return f"`[{format_timestamp(seconds)}]`"


# ---------------------------------------------------------------------------
# Flashcards
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CardSession:
    """Where a student is in a flashcard deck.

    `order` is a permutation of card indices (the deck as currently
    shuffled) and `pos` is the place in that order, so the card on screen
    is `cards[order[pos]]`. Shuffling only changes `order`; the cards
    themselves never move.
    """

    cards: tuple[Flashcard, ...] = ()
    order: tuple[int, ...] = ()
    pos: int = 0
    revealed: bool = False
    message: str = ""  # why there are no cards (shown instead of a card)
    csv_path: str | None = None  # the Anki CSV, if the job has one

    @property
    def current(self) -> Flashcard | None:
        return self.cards[self.order[self.pos]] if self.cards else None


def load_card_session(store: JobStore, job_id: str | None) -> CardSession:
    """A fresh session for a job's flashcards.json (first card, answer hidden)."""
    deck, message = load_job_file(
        store,
        job_id,
        step="flashcards",
        filename="flashcards.json",
        loader=load_flashcards,
    )
    if deck is None:
        return CardSession(message=message)
    if not deck.cards:
        return CardSession(message="_The deck is empty: no card passed the checks._")
    job = store.get(job_id)
    csv_path = (
        str(store.output_path(job.id, "flashcards.csv"))
        if "flashcards.csv" in job.outputs
        else None
    )
    cards = tuple(deck.cards)
    return CardSession(cards=cards, order=tuple(range(len(cards))), csv_path=csv_path)


def flip_card(session: CardSession) -> CardSession:
    """Show the answer, or hide it again."""
    if not session.cards:
        return session
    return replace(session, revealed=not session.revealed)


def move_card(session: CardSession, step: int) -> CardSession:
    """Go `step` cards forward (negative = back), wrapping around the ends.

    The modulo (`%`) makes the deck a loop: after the last card comes the
    first, and "previous" on the first card goes to the last. The answer is
    hidden again so the next card starts as a question.
    """
    if not session.cards:
        return session
    return replace(
        session, pos=(session.pos + step) % len(session.cards), revealed=False
    )


def shuffle_cards(session: CardSession, seed: int | None = None) -> CardSession:
    """Put the cards in a new random order and go back to the first one.

    `seed` makes the order repeatable (the tests pass one); the page passes
    None, so each press gives a different order.
    """
    if not session.cards:
        return session
    order = list(range(len(session.cards)))
    random.Random(seed).shuffle(order)
    return replace(session, order=tuple(order), pos=0, revealed=False)


def card_markdown(session: CardSession) -> str:
    """The card on screen: position, question, and the answer once revealed."""
    card = session.current
    if card is None:
        return session.message or "_No flashcards._"
    lines = [
        f"**Card {session.pos + 1} of {len(session.cards)}**",
        "",
        f"### {card.question}",
        "",
    ]
    if session.revealed:
        lines.append(f"> {card.answer}")
        lines += ["", f"From the lecture at {_at(card.source_time)}"]
    else:
        lines.append("_Think of the answer, then press Show answer._")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Quiz
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuizSession:
    """A student's run through a quiz.

    `answers[i]` is the option index chosen for question i, or None if not
    answered yet. Only the first answer to a question counts (it is locked
    after "Check"), so the score cannot be pushed up by retrying.
    """

    questions: tuple[QuizQuestion, ...] = ()
    index: int = 0
    answers: tuple[int | None, ...] = ()
    message: str = ""

    @property
    def current(self) -> QuizQuestion | None:
        return self.questions[self.index] if self.questions else None

    @property
    def chosen(self) -> int | None:
        """The answer given to the question on screen (None = not yet)."""
        return self.answers[self.index] if self.questions else None


def load_quiz_session(store: JobStore, job_id: str | None) -> QuizSession:
    """A fresh session for a job's quiz.json: first question, nothing answered."""
    quiz, message = load_job_file(
        store, job_id, step="quiz", filename="quiz.json", loader=load_quiz
    )
    if quiz is None:
        return QuizSession(message=message)
    if not quiz.questions:
        return QuizSession(
            message="_The quiz is empty: no question passed the checks._"
        )
    questions = tuple(quiz.questions)
    return QuizSession(questions=questions, answers=(None,) * len(questions))


def option_choices(session: QuizSession) -> list[tuple[str, int]]:
    """(label, value) pairs for the answer buttons, e.g. ('B. a matrix', 1).

    Gradio radio buttons show the label and hand our function the value,
    so a click arrives as the option index the quiz file uses.
    """
    question = session.current
    if question is None:
        return []
    return [(f"{LETTERS[i]}. {text}", i) for i, text in enumerate(question.options)]


def answer_question(session: QuizSession, choice: int | None) -> QuizSession:
    """Record `choice` for the question on screen.

    Does nothing if no option was picked, the index is out of range, or the
    question was already answered (answers are locked once checked).
    """
    question = session.current
    if question is None or session.chosen is not None or choice is None:
        return session
    if not 0 <= choice < len(question.options):
        return session
    answers = list(session.answers)
    answers[session.index] = choice
    return replace(session, answers=tuple(answers))


def move_question(session: QuizSession, step: int) -> QuizSession:
    """Go `step` questions forward or back, stopping at the first and last.

    Unlike flashcards there is no wrap-around: a quiz has a beginning and
    an end, and "Next" on the last question simply stays there.
    """
    if not session.questions:
        return session
    last = len(session.questions) - 1
    return replace(session, index=min(max(session.index + step, 0), last))


def restart_quiz(session: QuizSession) -> QuizSession:
    """Clear every answer and go back to question 1."""
    return replace(session, index=0, answers=(None,) * len(session.questions))


def question_markdown(session: QuizSession) -> str:
    """The question on screen with its number."""
    question = session.current
    if question is None:
        return session.message or "_No quiz._"
    total = len(session.questions)
    return f"**Question {session.index + 1} of {total}**\n\n### {question.question}"


def feedback_markdown(session: QuizSession) -> str:
    """Right or wrong for the question on screen, once it has been answered."""
    question = session.current
    if question is None or session.chosen is None:
        return ""
    key = f"{question.answer_letter}. {question.options[question.answer]}"
    if session.chosen == question.answer:
        lines = [f"**Correct:** {key}"]
    else:
        picked = f"{LETTERS[session.chosen]}. {question.options[session.chosen]}"
        lines = [f"**Not quite.** You picked {picked}", "", f"**Answer:** {key}"]
    if question.explanation:
        lines += ["", question.explanation]
    lines += ["", f"Rewatch at {_at(question.source_time)}"]
    return "\n".join(lines)


def quiz_score(session: QuizSession) -> tuple[int, int, int]:
    """(correct, answered, total) so far."""
    answered = [
        (q, a)
        for q, a in zip(session.questions, session.answers, strict=True)
        if a is not None
    ]
    correct = sum(1 for q, a in answered if a == q.answer)
    return correct, len(answered), len(session.questions)


def score_markdown(session: QuizSession) -> str:
    """Running score, then the missed questions with where to rewatch them."""
    if not session.questions:
        return ""
    correct, answered, total = quiz_score(session)
    if answered == 0:
        return f"_Score appears here as you answer ({total} questions)._"
    percent = round(100 * correct / answered)
    lines = [f"**Score:** {correct} / {answered} correct ({percent}%)"]
    if answered < total:
        lines[0] += f", {total - answered} still to answer"
    else:
        lines[0] += ". Quiz finished!"
    missed = [
        (i, q)
        for i, (q, a) in enumerate(
            zip(session.questions, session.answers, strict=True), start=1
        )
        if a is not None and a != q.answer
    ]
    if missed:
        lines += ["", "**Review these moments:**"]
        lines += [f"- Q{i}: {q.question} {_at(q.source_time)}" for i, q in missed]
    return "\n".join(lines)
