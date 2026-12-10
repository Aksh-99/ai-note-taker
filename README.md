# ai-note-taker

[![CI](https://github.com/Aksh-99/ai-note-taker/actions/workflows/ci.yml/badge.svg)](https://github.com/Aksh-99/ai-note-taker/actions/workflows/ci.yml)

Turn a lecture recording into notes, flashcards, a quiz, dated to-dos and a searchable archive. Built end to end on free, open models: no paid API anywhere.

| You give it | You get back |
|---|---|
| A recording (audio or video) | A transcript with timestamps, split at pauses so 90-minute lectures fit in memory |
| The transcript | Structured notes, a glossary, Anki flashcards and a multiple-choice quiz, linked to the moment in the lecture |
| "Problem set 3 is due next Friday" | A to-do list and a calendar file with the real date |
| A question about any lecture | An answer that cites the lecture and timestamp |

![The web page: upload a lecture, read the notes, flip a flashcard, take the quiz and search with timestamp citations](docs/demo.gif)

_The web page, recorded by [`scripts/record_demo.py`](scripts/record_demo.py) on the sample lecture. To run offline it skips Whisper and replays the test fixture's stand-in LLM replies; everything else is the real app._

## How it works

```mermaid
flowchart TD
    rec([Lecture recording]) --> load["Load and split at pauses<br/>ffmpeg, voice activity detection"]
    load --> asr["Transcribe<br/>faster-whisper"]
    asr --> tr[("transcript.json<br/>text + timestamps")]

    tr --> agent
    subgraph agent ["Study agent (LangGraph, free LLM)"]
        direction LR
        notes[Notes] --> concepts[Key concepts] --> cards[Flashcards] --> quiz[Quiz] --> tasks[Deadlines]
    end
    agent --> files([Markdown, JSON, Anki CSV, .ics calendar])

    tr --> index["Embed passages<br/>sentence-transformers + FAISS"]
    index --> ask["Retrieve, then answer<br/>from the passages only"]
    ask --> cited([Answer with timestamp citations])
```

A FastAPI server with a background job queue runs these stages behind a Gradio web page, and Docker packages it all. Three choices shape the design:

- **The LLM writes, code verifies.** Replies must match a schema, flashcard and quiz answers must be grounded in the transcript, and citation timestamps come from the index, so a cited moment always exists.
- **The LLM never does date arithmetic.** It copies the deadline words ("next Friday at 5pm"); plain, tested code turns them into a date.
- **Every stage can be measured.** Each model has an evaluation to go with it: word error rate, technical-term recall, recall@k, or faithfulness to the transcript.

## Quick start

You need Python 3.10+ and [ffmpeg](https://ffmpeg.org/).

```bash
git clone https://github.com/Aksh-99/ai-note-taker.git
cd ai-note-taker
make install
```

**Try it in seconds, with no model download and no API key.** This runs the whole study agent on a sample lecture, replaying recorded LLM replies:

```bash
notetaker agent tests/fixtures/agent/transcript.json -o demo_out \
  --replay-llm tests/fixtures/agent/cassette.json \
  --title "18.06 Lecture 21: Eigenvalues" --chunk-words 200 \
  --lecture-date 2026-11-13 --class-days mon wed fri
```

Then open `demo_out/notes.md`, `demo_out/quiz.md` and `demo_out/tasks.ics`.

**Use it on your own lecture.** Transcription needs no account. Notes need a free LLM, either [Ollama](https://ollama.com) on your machine or a free-tier key ([setup](docs/usage.md#llm-setup-for-notes-flashcards-quizzes-and-the-agent)):

```bash
notetaker transcribe lecture01.mp3                  # writes outputs/lecture01/
notetaker agent outputs/lecture01/transcript.json   # notes, flashcards, quiz, to-dos
```

**Or use the web page**, at http://127.0.0.1:8000/ui:

```bash
notetaker serve
```

`docker compose up --build` starts the same page without installing Python. The [user guide](docs/usage.md) covers every command.

## Results

### Search

How often search finds the right passage, on 26 labeled questions over 4 short demo lectures (20 passages):

<!-- A test checks these numbers against reports/hybrid.json. -->
| Retriever | recall@1 | recall@5 | MRR |
|---|---|---|---|
| Random order | 0.074 | 0.345 | 0.215 |
| Word hashing (baseline) | 0.625 | 0.837 | 0.717 |
| BM25 | 0.644 | **0.913** | **0.782** |
| Hashing + BM25 (rank fusion) | 0.606 | 0.875 | 0.754 |

recall@5 is the share of answers found in the top five passages, which caps how many questions the LLM can answer. MRR averages 1 / rank of the first relevant passage.

BM25 wins, and fusing it with the baseline does not help: both match words, so they tend to miss the same questions. The set is small, and one question moves recall by about 0.04, so smaller gaps are ties. Details are in the [hybrid search report](reports/hybrid.md).

### Still to run

The code for these is written and tested, but they need model downloads or a GPU, so there are no numbers yet:

| Question | How to get the answer |
|---|---|
| Which Whisper size gives the best accuracy for its speed? | [Baseline commands](reports/baseline.md) on MIT OpenCourseWare lectures |
| Does LoRA fine-tuning lower the word error rate on lectures? | [Free-GPU notebook](notebooks/finetune_whisper_small.ipynb) (Colab or Kaggle) |
| What accuracy does int8 quantization cost? | The same notebook |
| Do neural embeddings beat BM25 on paraphrased questions? | [MiniLM command](reports/hybrid.md), on a laptop |

## Engineering

- **Tests:** more than 1,200, with no live LLM calls and no large model downloads. Recorded LLM replies run the real agent, and a tiny random Whisper exercises fine-tuning.
- **CI:** every push runs lint, tests on Python 3.10 and 3.12, and a Docker build that must start and answer requests.
- **Serving:** uploads join a bounded queue that survives restarts. `/metrics` reports p50/p95 latency and error rates.
- **Deployment:** a workflow can publish each tested commit to a free Hugging Face Space. It stays off until a token is added ([setup](docs/usage.md#deploy-your-own-free-demo-hugging-face-spaces)).

| Area | Code in `src/notetaker/` | Built with |
|---|---|---|
| Transcription | `audio.py`, `chunking.py`, `transcribe.py` | ffmpeg, faster-whisper |
| Speech evaluation | `normalize.py`, `wer.py`, `term_recall.py` | jiwer |
| Study material | `notes.py`, `mapreduce.py`, `concepts.py`, `flashcards.py`, `quiz.py`, `faithfulness.py` | Ollama, Groq or Hugging Face free tier; pydantic |
| Agent and deadlines | `agent.py`, `tasks.py`, `dates.py`, `todo.py` | LangGraph |
| Search | `embeddings.py`, `vectorstore.py`, `bm25.py`, `hybrid.py`, `ask.py` | sentence-transformers, FAISS |
| Fine-tuning | `finetune.py`, `finetune_eval.py`, `quantize.py` | PyTorch, PEFT, CTranslate2 |
| Web | `api.py`, `job_queue.py`, `ui.py`, `monitoring.py` | FastAPI, Gradio |

## More

- [User guide](docs/usage.md): every command and setting
- [Case study](docs/case-study.md): the problem, design decisions, metrics and lessons
- [Roadmap](ROADMAP.md): what is done and what is next
- [Dev log](DEVLOG.md): how each piece was built and why
