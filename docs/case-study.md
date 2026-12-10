# Case study: an AI lecture note taker on free, open models

This is the long version of the project: the problem, the decisions that shaped the design, what was measured, and what I learned. The [README](../README.md) is the short version and the [dev log](../DEVLOG.md) has the day-by-day detail.

## The problem

A 75-minute lecture holds about 10,000 spoken words. Students want three things from it afterwards: notes they can review, practice material (flashcards, a quiz), and a way to find "the part where she explained eigenvalues" weeks later. Lecturers also mention deadlines out loud ("problem set 3 is due next Friday"), and those are easy to miss.

Commercial note takers do some of this, but they rely on paid APIs. I wanted to know how far free, open models get, and I wanted every stage to come with a number that says whether it works.

### Constraints

- **Free only.** Open weights (Whisper, sentence-transformers, open LLMs through Ollama) or free API tiers (Groq, Hugging Face). No paid key anywhere, and the settings module only accepts the free providers.
- **Runs on a laptop.** Transcription has to work on a CPU, and a 90-minute recording must not need 90 minutes of audio decoded in memory at once.
- **Testable without the internet.** CI cannot call a live LLM or download a large model, so every model sits behind an interface that a test can replace.
- **Honest.** No number goes in the README unless a file in `reports/` produced it, and a test checks that they match.

## Approach

```mermaid
flowchart LR
    rec([Recording]) --> asr["Transcribe<br/>VAD chunks + faster-whisper"]
    asr --> tr[("Transcript<br/>with timestamps")]
    tr --> agent["Study agent<br/>LangGraph"]
    agent --> out([Notes, glossary, flashcards,<br/>quiz, to-dos, .ics])
    tr --> idx["Index<br/>BM25 or embeddings + FAISS"]
    idx --> ask([Answers with<br/>timestamp citations])
```

The project was built in eight phases, each ending in something that runs: transcription, an evaluation set, notes generation, an agent, search, model improvement, a web app, and deployment. The [roadmap](../ROADMAP.md) lists every step.

### 1. Transcription

ffmpeg decodes any audio or video to 16 kHz mono. A simple voice activity detector measures the loudness of 30 ms frames and cuts the lecture at natural pauses into chunks of 2.5 to 5 minutes, so no cut lands mid-word and Whisper's decoding memory stays bounded however long the lecture is. faster-whisper (Whisper on the CTranslate2 engine, int8 on CPU) produces text with word timestamps, which are grouped into paragraphs at pauses of 2 seconds or more.

### 2. An evaluation set before any modelling

Before tuning anything I built the ruler: four MIT OpenCourseWare lectures (linear algebra, algorithms, AI, probability) whose official captions serve as human reference transcripts. Three metrics come out of it:

- **WER and CER** with jiwer, after a careful normalizer, so "So, there are 3 eigenvalues." and "so there are three eigenvalues" count as identical. Errors are pooled across lectures (total errors over total reference words), the convention in the Whisper paper.
- **Technical-term recall and precision** over a list of 60 terms. WER treats "the" and "eigenvalue" as equally important; for study notes the jargon matters most. Hits are clipped, as in BLEU, so repeating a term cannot earn extra credit, and precision catches a model that invents jargon.
- **Speed** as the real-time factor (compute seconds per audio second) and peak memory, each model measured in a fresh process.

The baseline report then keeps only the Pareto-optimal Whisper sizes (no other size is both faster and more accurate) and picks the most accurate one within a speed budget.

### 3. The LLM writes, code verifies

Small free models write fluent text but make mistakes that look plausible. So the model only does the language work, and code checks everything that can be checked:

- **Structured output.** Every reply must match a pydantic schema. A broken reply gets one repair attempt, with the exact validation error shown to the model.
- **Timestamps are untrusted.** A heading's timestamp is accepted only if it falls inside the chunk the model saw.
- **Grounding checks.** A glossary term must appear in the transcript as a phrase. A flashcard whose answer shares too few content words with the lecture is dropped as probably invented.
- **Long lectures use map-reduce.** Each chunk is summarized separately; the merge step only decides which sections belong together and names them, while code carries over key points and timestamps, so merging cannot drop or invent content.
- **Quiz answers are shuffled by code.** LLMs tend to put the right answer first, so the model returns the answer and the distractors separately and a seeded shuffle places them. A test checks that across 400 questions the answer lands in each of the 4 positions about equally often.
- **Faithfulness is measured, not assumed.** The notes are split into single claims, the most relevant transcript excerpts are retrieved for each, and a different, larger free model judges whether the excerpts support the claim. The judge must quote its evidence and code checks the quote exists. Agreement with a simple word-overlap baseline is reported as Cohen's kappa.

### 4. An agent with deterministic edges

The study pipeline is a LangGraph graph (notes, key concepts, flashcards, quiz, deadlines) with one shared state, so later stages can use earlier results. It runs sequentially on purpose: free tiers allow about 30 requests a minute and a local Ollama model serves one request at a time.

Deadlines show the design rule most clearly. A regex first finds the few sentences that mention homework or exams. The LLM reads only those and copies the deadline words ("next Friday at 5pm"). Plain, unit-tested code turns the words into a date with modular arithmetic on the weekday, and flags genuinely ambiguous phrases instead of guessing. LLMs are unreliable at calendar arithmetic; code is not. The result is exported as JSON and as an iCalendar file whose event IDs survive a corrected date, so re-importing moves the event instead of duplicating it.

### 5. Search with citations that cannot be invented

Transcripts are split into passages of about 120 words, each tagged with its lecture and start time, and indexed with BM25 or with sentence-transformers embeddings in FAISS (or both, fused by rank). To answer a question, the top passages are pasted into the prompt as numbered sources and the model cites them by number. The real lecture title and timestamp are then looked up from the index, so the model can pick the wrong source but can never produce a timestamp that does not exist.

### 6. Model improvement

The fine-tuning set is built from the evaluation lectures: caption cues glued into clips of up to 30 seconds (Whisper's window), split into train, validation and test **by whole lecture**, so no speaker or topic leaks into the test set. A separate check fails the build if any clip appears on both sides.

Whisper small (242M parameters) is fine-tuned with LoRA, which freezes the original weights W and learns a low-rank correction, W + (alpha / r) B A. That fits a free Colab or Kaggle GPU. Because turning the adapter off gives back exactly the original model, the before and after comparison uses one set of weights and one decoding setup, and a paired bootstrap gives a 95% interval on the WER difference. The fine-tuned model is then merged, exported to CTranslate2 and quantized to int8; a separate report measures what int8 costs in accuracy, speed and size, including "drift" (how often int8 output differs from float32 output at all).

### 7. Serving and shipping

A FastAPI server accepts uploads and answers immediately with a job id ("submit, then poll"), because transcription takes minutes and web requests should not. Jobs wait in a bounded queue that survives restarts, with a retry cap so one bad file cannot crash the server forever. A Gradio page is mounted inside the same app, so the API and the page share one process and one job store, which is the shape a free Hugging Face Space needs. `/metrics` reports p50 and p95 latency and error rates, Docker packages everything, and a workflow can publish each tested commit to a Space.

## Results

### Search

On a demo set of 4 short lectures (20 passages) with 26 labeled questions, half using the lecture's own words and half paraphrased:

<!-- A test checks these numbers against reports/hybrid.json. -->
| Retriever | recall@1 | recall@5 | MRR |
|---|---|---|---|
| Random order | 0.074 | 0.345 | 0.215 |
| Word hashing (baseline) | 0.625 | 0.837 | 0.717 |
| BM25 | 0.644 | **0.913** | **0.782** |
| Hashing + BM25 (rank fusion) | 0.606 | 0.875 | 0.754 |

recall@5 matters most because the answer step sees five passages: if the right passage is not among them, no model can answer correctly. Three findings:

- **BM25 wins, and almost all of its gain is on paraphrases** (recall@5 from 0.69 to 0.85). Its IDF weighting lets the one or two rare words a paraphrase keeps carry the match.
- **Fusion only helps when the two retrievers make different mistakes.** Hashing and BM25 both match words, so fusing them landed between the two. The meaningful test is neural embeddings plus BM25.
- **The set is small.** One question is worth about 0.04, so gaps smaller than that are ties. The [hybrid search report](../reports/hybrid.md) has per-question ranks.

To reproduce the table (no download needed):

```bash
notetaker eval-retrieval --embedder hashing-512 \
    --retriever vector bm25 hybrid hybrid-linear -o reports/hybrid.md
```

### Engineering

- More than 1,200 tests run on every push, on Python 3.10 and 3.12, with no network and no large model. LLM stages are tested against a recorded "cassette" of replies keyed by a hash of each prompt, so editing a prompt makes the stale recording fail loudly instead of passing silently.
- The fine-tuning code is tested end to end on a tiny, randomly initialized Whisper, so the training loop, LoRA merge and int8 export all run in CI in seconds.
- A scripted browser run records the demo GIF and doubles as an end-to-end test of the web page. Its first run caught a real timing bug.

### Not measured yet

Some numbers need model downloads or a GPU that the build environment does not have, so they are not in this write-up yet. The code, tests and instructions for each are in place:

| Question | Where the answer will come from |
|---|---|
| Which Whisper size is the best accuracy for its speed on real lectures? | [Baseline report](../reports/baseline.md) |
| Does LoRA fine-tuning lower WER and raise technical-term recall? | [Free-GPU notebook](../notebooks/finetune_whisper_small.ipynb) |
| How much accuracy does int8 cost? | The same notebook |
| Do neural embeddings beat BM25 on paraphrased questions? | The MiniLM command in the [hybrid search report](../reports/hybrid.md) |
| How faithful are the notes from a small free model? | `notetaker faithfulness` with a free judge model |

I would rather leave a cell empty than fill it with a guess.

## Lessons

1. **Build the ruler first.** Writing WER, term recall and retrieval metrics before any modelling meant every later change could be judged by a number. It also exposed details that change results: without text normalization "3" versus "three" counts as an error, and averaging WER per lecture instead of pooling lets a short lecture swing the score.
2. **Split by the unit you want to generalize to.** A random clip-level split would have put neighbouring sentences from the same lecture in train and test and measured memorization. Splitting by lecture is the same idea as group k-fold cross-validation.
3. **Let the model read and let code calculate.** Dates, timestamps, answer positions and citations all have one right answer, so they are computed by tested code. The LLM handles only the fuzzy language parts. Almost every hallucination guard in the project is an application of this rule.
4. **Small evaluation sets need humility.** With 26 questions, a difference of one question is 4 points. Reporting the chance baseline, per-question ranks and a "smaller gaps are ties" note kept me from over-reading a lucky result.
5. **Combining methods is not automatically better.** Rank fusion of two word matchers did not beat the better one alone. Ensembles help when their errors are uncorrelated, which is a question to check, not assume.
6. **Make the slow, random parts replaceable.** Passing the model, the HTTP transport, the clock and the job runner in as arguments (dependency injection) is what made more than a thousand tests possible with no network. The recorded-reply cassette gave realistic LLM tests that are still deterministic.
7. **Test the documentation.** Commands in the docs are parsed by the real CLI and the results tables are compared with the report files in CI. Documentation usually goes wrong silently; here it fails a build.

## What I would do next

- Run the pending measurements above and replace the "not measured yet" table with numbers.
- Label questions on the real OCW lectures, so the search evaluation is not limited to short demo lectures.
- Add speaker diarization for lectures with student questions, and slide OCR so formulas written on the board reach the notes.
- Use the faithfulness score as a gate in the agent: regenerate a section when its claims are not supported.
