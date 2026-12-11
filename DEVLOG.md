# Dev Log

One entry per work session, newest first. Each entry covers what was built, how it works, and what's next.

---

## 2026-12-10 · Roadmap status: only Akshara's steps are left

**What I did**
- Checked the roadmap: every step that can run without a person is done (Phases 0 to 8, apart from 8.1b and 8.2b)
- Did not add new steps on my own. The two open steps need an account, a token or a GPU session that only Akshara can start, so the nightly builder has nothing left to build until one of them is done or the roadmap gets new steps
- No code changed tonight

**How it works**
The roadmap was written so that anything needing a human (a Hugging Face token for the live demo, a free Colab or Kaggle GPU for the real fine-tuning numbers) is its own step marked "needs Akshara". The nightly builder skips those and keeps going, which is why the rest of the project could finish first. Both open steps are already prepared: the deploy workflow only waits for `HF_SPACE_ID` and `HF_TOKEN`, and the notebook only needs `SMOKE_TEST = False`. Once they run, the README and case study tests will catch any number that does not match the new reports.

**Next up**
8.1b (about 5 minutes: create a free Hugging Face write token, add `HF_SPACE_ID` and `HF_TOKEN` to the repo, run the deploy workflow) and 8.2b (run `notebooks/finetune_whisper_small.ipynb` on a free GPU with `SMOKE_TEST = False`). To keep nightly builds going, add new unchecked steps to ROADMAP.md.

---

## 2026-12-09 · Step 8.4: Case study write-up

**What I did**
- Skipped 8.1b and 8.2b again, which still need Akshara
- New `docs/case-study.md`, the long version of the project for a reader who has more than a minute: the problem and constraints, a short diagram, how each phase works (transcription, evaluation set, notes, agent, search, fine-tuning, serving), the results, and seven lessons
- Results are honest: the search table is the real one from `reports/hybrid.json`, and a "Not measured yet" table lists the five questions that still need a model download or a GPU (Whisper baseline, LoRA before/after, int8 cost, MiniLM vs BM25, notes faithfulness) with where each answer will come from
- Checked every claim against the code before writing it (for example: one JSON repair attempt, 120-word passages, 60 technical terms, CI on Python 3.10 and 3.12 plus a CPU PyTorch job)
- `tests/test_docs.py` now covers the case study too: its links and headings must exist, its `notetaker` commands must parse, it has no em dashes, and its search table must match `reports/hybrid.json` (the table test now runs on both the README and the case study). Breaking one number and one link made both tests fail, as they should
- README "More" section links to the case study
- `make check` passes (1264 tests, lint clean)

**How it works**
A case study is written for an interviewer, so it is organised around decisions rather than files: what the constraint was, what I chose, and how I know it worked. The thread running through it is one design rule, "the LLM reads, code calculates": anything with a single right answer (dates, timestamps, quiz answer positions, citations) is computed by tested code, and the model only handles fuzzy language. The lessons section turns the build into talking points: build the evaluation before the model, split data by the unit you want to generalise to (lectures, like group k-fold), treat a 26-question set with humility (one question is 4 points), and fusing two retrievers only helps when their mistakes are uncorrelated. Because a write-up with numbers goes stale silently, the same tests that guard the README now guard this page: the table rows are parsed and compared with the evaluation's JSON, so regenerating a report without updating the text turns CI red.

**Next up**
Every step that can run here is done. What is left needs Akshara: 8.1b (create a Hugging Face token and add it to the repo, about 5 minutes, to put the demo online) and 8.2b (run the fine-tuning notebook on a free Colab or Kaggle GPU to fill in the "Not measured yet" table).

---

## 2026-12-08 · Step 8.3b: Demo GIF of the web page

**What I did**
- Skipped 8.1b and 8.2b again, which still need Akshara
- New `scripts/record_demo.py`: starts the real app offline, clicks through it in a headless Chromium with Playwright, and writes `docs/demo.gif` (17 frames, about 680 KB). The walk-through: upload a recording with a title and class schedule, watch the job finish, read the notes, flip a flashcard, answer a quiz question, index the lecture and ask "How do you find the eigenvalues of a matrix?"
- Two stand-ins make it run with no model and no key: the sample transcript replaces Whisper, and the test cassette replaces the LLM. The upload form, job queue, LangGraph pipeline, Study tab and search index are the production code
- Before each click a red ring is drawn around the button, so a viewer can follow what happens between frames
- The GIF is at the top of the README with a caption that says exactly how it was made. Honest caveat: the cassette is still seeded from hand-written stand-in replies (the page shows "replay:scripted"), so the notes in the GIF are not real model output yet. Re-recording the cassette from a free model and re-running the script fixes that with no code change
- `docs/usage.md`: a "Re-record the demo GIF" section. `pillow` added to the dev extras, since the tests open the GIF
- New `tests/test_record_demo.py` (7 tests, no browser): the demo settings match the cassette's recording settings, the offline runner really produces notes, flashcards, a quiz and a calendar file with no stage errors, the GIF writer keeps sizes and timings, the app builds, and the committed GIF is animated, 960 px wide, under 3 MB and linked from the README
- Found and fixed a race while recording: clicking "Show answer" right after the job finished was undone by the page's own refresh. The script now waits one polling interval first
- `make check` passes (1260 tests, lint clean)

**How it works**
Playwright is a library that controls a real browser from Python. The script finds elements the way a person would, by role and visible label ("the button called Ask"), which keeps working when Gradio changes its HTML. After each step it takes a screenshot; Pillow then shrinks the frames to 960 px and joins them into a looping GIF. A GIF can only hold 256 colours per frame, so each screenshot is "quantized" to its own best 256 colours, which is nearly lossless for flat web pages. Recording by script instead of by hand means the GIF can be refreshed in a minute after any UI change, and it doubles as an end-to-end test of the page in a real browser, something the unit tests (which call the Python handlers directly) never covered. Indeed it caught a real timing bug on the first run. The demo only works if the cassette still matches the prompts, so a fast CI test runs the same offline job without a browser: if someone edits a prompt, that test fails and says the demo is stale.

**Next up**
Step 8.4: write-up in `docs/case-study.md` (problem, approach, metrics, lessons). Still waiting on Akshara: 8.1b (Hugging Face token, about 5 minutes) and 8.2b (a free Colab or Kaggle GPU run).

---

## 2026-12-07 · Step 8.3a: README polish (diagram, results, quick start)

**What I did**
- Split Step 8.3 in two: 8.3a (this) and 8.3b (the demo GIF). Skipped 8.1b and 8.2b, which still need Akshara
- Rewrote `README.md` as a short front page, from 490 lines to about 125: what it does, an architecture diagram, a quick start, results, and a map of the code
- Moved the full command reference to `docs/usage.md`
- Corrected claims that were not true yet. The old README implied the fine-tuned Whisper, its before/after results and a live demo already existed. The new one lists what still has to be run and how to run it
- New `tests/test_docs.py` (8 tests): links and headings exist, every `notetaker` command in the docs is accepted by the real CLI, the search table matches `reports/hybrid.json`, and the modules named in the README exist
- Checked by hand: the offline demo in the quick start runs, the diagram renders, and deliberately breaking a number, a link, a command and a module name each fails a test. `make check` passes (1253 tests, lint clean; the PyTorch tests run in CI)

**How it works**
A recruiter gives a README about a minute, so the front page answers "what is it, how does it work, does it work, can I run it" and the details live one click away. The diagram is Mermaid: a few lines of text that GitHub draws as a flowchart, so it can be edited and reviewed like code. The docs are also tested like code. The usual way documentation goes wrong is silently, when a flag is renamed or a report is regenerated and nobody updates the page. Here a test extracts every command from the docs and passes it to the program's own argument parser, which checks the spelling without running anything, and another compares the README's numbers with the JSON file the evaluation wrote. If they ever disagree, CI fails. The result worth remembering for an interview: BM25 found 91% of answers in the top five passages against 84% for the word-hashing baseline, but with only 26 questions one question is worth about 4 points, so that gap is suggestive and not conclusive.

**Next up**
Step 8.3b: a demo GIF of the web page. Still waiting on Akshara: 8.1b (Hugging Face token, about 5 minutes) and 8.2b (a free Colab or Kaggle GPU run).

---

## 2026-12-06 · Step 8.2: Monitoring (request logs, latency, error rate)

**What I did**
- Skipped 8.1b for now: going live needs a Hugging Face token only Akshara can create
- New module `src/notetaker/monitoring.py`:
  - `MonitoringMiddleware` wraps the whole app and times, counts and logs every request, including ones that crash
  - `RequestMetrics` keeps thread-safe counts in memory: p50/p95/max latency and error rate per endpoint, plus a recent error rate over the last 1000 requests
  - `JsonLogFormatter` and `configure_logging`: logs as one JSON object per line
- New endpoint `GET /metrics`: the numbers above, plus jobs by status with a failure rate, plus the queue counts
- `run_job` now logs how each job ended (seconds taken, attempt, which notes stages failed), with the traceback on failure. Before this, only the error message survived
- `notetaker serve` turns on the JSON logs and turns off uvicorn's own access log, so each request appears once. Every reply has an `X-Request-ID` header that matches its log line
- 24 new tests in `tests/test_monitoring.py`. `make check` passes (1245 tests, lint clean)
- Checked by hand: started the real server, made a few requests, and read the log lines and `/metrics`
- README: a "Monitoring" section

**How it works**
Middleware is a function wrapped around the whole web app, so it sees every request go in and every reply come out, and no endpoint has to time itself. Latency is reported as percentiles rather than a mean because latencies are skewed: 99 requests at 10 ms and one at 10 s average 110 ms, which describes nobody, while p50 gives the typical wait and p95 the slow tail. The error rate counts only 5xx replies, since those are the server's fault; a 404 is the client's mistake. Request metrics alone would miss a broken Whisper, because an upload gets its quick 202 reply and the failure happens later on a worker thread, so job outcomes are tracked too. Latency is measured to the first byte of the reply, because the Gradio page keeps update streams open for minutes on purpose and timing those to the end would look like slowness. Each request is filed under its route template (`/jobs/{job_id}`) and not its real path: that keeps ids out of the logs and keeps the table at one row per endpoint instead of one per job (the "cardinality" problem). It all lives in memory, so a single free container needs no extra monitoring service; the price is that request counts reset on restart.

**Next up**
Step 8.3: README polish (architecture diagram, demo GIF, results tables, how to run). Still waiting on Akshara: 8.1b (Hugging Face token, about 5 minutes) and 8.2b (a free Colab or Kaggle GPU run).

---

## 2026-12-05 · Step 8.1a: Hugging Face Space deploy tooling

**What I did**
- Split Step 8.1 in two: 8.1a (this, the code) and 8.1b (going live, which needs a Hugging Face account and token only Akshara can create)
- `scripts/deploy_space.py`: builds a folder with exactly what the Docker image needs (`Dockerfile`, `.dockerignore`, `pyproject.toml`, `src/`, no caches) plus a Space README rendered from the new `deploy/space/README.md`, whose front matter sets `sdk: docker` and `app_port: 8000` (the port the image already serves on). With `--upload` it creates the Space if needed, sets free-tier Space variables (Whisper `base`, 200 MB uploads, at most 5 waiting jobs, 1 worker), forwards an optional free Groq or Hugging Face key as an encrypted Space secret and switches the LLM provider to match, then uploads with `huggingface_hub`, deleting stale copies of only the paths it owns. Without `--upload` it is a dry run. It needs only the standard library to build the folder and never prints a secret value
- `.github/workflows/deploy-space.yml`: runs after the CI workflow succeeds on `main` (or by hand), checks out the exact commit CI tested and runs the script. It is skipped until the repo variable `HF_SPACE_ID` exists, so it cannot fail before setup
- 19 new tests in `tests/test_deploy_space.py`: the folder has every file the Dockerfile `COPY`s and nothing else (no tests, `.env`, caches), the README front matter is valid and its `app_port` equals the Dockerfile's `EXPOSE`, `short_description` fits Hugging Face's 60-character limit, every Space variable is a real app setting with a valid value, the provider follows the available key, the upload calls a fake Hub client in the right order, secrets are never printed, the workflow only deploys after green CI, and no token-shaped strings are committed. `make check` passes (1221 tests, lint clean)
- Checked by hand: built the Space folder, installed it into a fresh venv exactly as the Dockerfile does, and started `notetaker serve --host 0.0.0.0` with the Space variables; `/health` returned ok and `/` redirected to the web page with a 200
- README: a "Deploy your own free demo" section

**How it works**
A Hugging Face Space is a git repo that Hugging Face builds and hosts for free. For a Docker Space it runs our existing Dockerfile and sends visitors to the port named in the README's YAML header, so deploying is just copying the right files there. We build a separate staging folder instead of pushing the whole repo because the Space README needs that YAML header (which would look messy on GitHub) and because tests, notebooks and eval data have no business in a production image. Configuration is split by sensitivity: harmless settings (model size, upload cap) are public Space variables, while an API key is an encrypted Space secret; both reach the app as ordinary environment variables, which `config.py` already reads. The GitHub Actions workflow is chained to CI with a `workflow_run` trigger, so only code that passed lint, tests and the Docker build is ever deployed, and it deploys the exact commit that was tested. The upload function takes the Hub client as an argument (dependency injection), which lets tests swap in a fake that records calls, so the whole deploy path is tested without a network or a token.

**Next up**
Step 8.1b: Akshara creates a free Hugging Face write token and adds `HF_SPACE_ID` + `HF_TOKEN` to the repo settings, then the workflow deploys. Until then the nightly build moves on to Step 8.2: monitoring (request logs, latency, error rate).

---

## 2026-12-04 · Step 7.4: Dockerfile + docker-compose for local run

**What I did**
- `Dockerfile`: a two-stage build on `python:3.12-slim`. The builder stage installs the `api` and `ui` extras into a virtual environment (dependencies first from a stub package, so the slow layer is cached until `pyproject.toml` changes), then the real code with `--no-deps`. The runtime stage adds ffmpeg and curl, copies the venv, runs as a non-root `app` user, keeps the Hugging Face cache and all outputs under `/data`, defaults Whisper to CPU int8, has a `HEALTHCHECK` on `/health`, and starts `notetaker serve --host 0.0.0.0 --port 8000`. No model weights, no PyTorch, no secrets in the image
- `docker-compose.yml`: the `app` service on port 8000 with a named `notetaker-data` volume at `/data`, an optional `.env` for settings and free-tier keys, Whisper `base` by default for a laptop CPU, and an opt-in `ollama` service (`--profile ollama`) that the app reaches at `http://ollama:11434`
- `.dockerignore`: keeps `.env`, `.git`, audio/video, model weights, outputs, tests and notebooks out of the build context
- CI: a new `docker` job builds the image, starts it, waits for `/health` and fetches `/ui/` (no model download, no LLM call), and prints the container logs either way
- 24 new tests in `tests/test_docker.py` that check the three files agree with each other and with the code: the container's default command parses with the real CLI parser and listens on `0.0.0.0` at the exposed port, the healthcheck URL exists in the app, compose publishes that same port, outputs and the model cache live on the volume, every `COPY` source exists and is not ignored, `.env` and media are ignored, Ollama is opt-in, and no key or token is set in the image or compose. `make check` passes (1202 tests, lint clean)
- This sandbox cannot pull images from Docker Hub, so I checked the build another way: `docker compose config` validates the compose file, and I ran the builder stage's exact pip steps in a fresh Python 3.12 venv and started the resulting `notetaker serve --host 0.0.0.0` with the image's environment variables; `/health` returned ok and `/ui/` returned 200. The new CI job is the first real image build
- README: a "Run it with Docker" section
- The first CI run of the new `docker` job caught a real bug: setuptools' `build/` folder from the dependency-stub install still held the empty stub `__init__.py`, so the real install reused it and the server could not import. Fixed by deleting `build/` with the stub, plus a test for it
- The same CI run showed the Python 3.10 and 3.12 test jobs had been failing since Step 7.3a: `tests/test_agent_fixtures.py` called `Path.read_text(newline="")`, which only exists on Python 3.13+. It now uses `open(..., newline="")`, and the suite passes on 3.12 and 3.13 locally

**How it works**
A Docker image is a frozen filesystem plus a default command; a container is a running copy of it. Each Dockerfile instruction adds a cached layer, so the file is ordered from "rarely changes" (system packages, pip dependencies) to "changes every commit" (our source), and a code edit only rebuilds the last small layer. The multi-stage build installs packages in one throwaway image and copies just the finished virtual environment into a clean one, so build leftovers never ship. Inside a container, `127.0.0.1` means "the container itself", which is why the server listens on `0.0.0.0` and compose maps the container's port 8000 to the host's port 8000. Containers are disposable, so anything worth keeping (downloaded Whisper weights, uploads, notes, the search index) is written to a named volume that outlives them. Compose starts the services on a private network where they find each other by service name, so the app talks to the Ollama container at `http://ollama:11434` with no IP addresses involved. Secrets are injected at run time from `.env`, never baked into a layer, because anyone with the image could read them.

**Next up**
Step 8.1: deploy to Hugging Face Spaces (free tier).

---

## 2026-12-03 · Step 7.3c: Search across lectures on the web page

**What I did**
- New module `src/notetaker/ui_search.py`, plain Python with no Gradio in it:
  - `SearchIndex`: the page's own index folder, `outputs/index/`, next to `outputs/jobs/`. `load()` keeps the loaded FAISS store in memory and reloads it only when the index's manifest file changes. `update_from_jobs()` runs the Step 5.2 ingest over the jobs folder with each job's title as the lecture title, prunes deleted uploads, and returns a one-line summary (or a clear message if the embedding model is missing, with the model-free `hashing-512` fallback named)
  - `search_lectures`: question in, Markdown answer out, using `notetaker.ask`. It never crashes the page: an empty question, no index yet, a broken index, no LLM configured, an unreachable LLM or an unusable reply each become a message, and the last three fall back to the quoted best passage with a note saying why
  - `answer_markdown`: the answer, then each cited source as "**Lecture title** at `00:12:41` (similarity 0.62): excerpt"; `lecture_filter_choices` and `index_status_markdown` for the rest of the tab
- `ui.py`: a new top-level **Search** tab with the index status, an "Add finished lectures to the index" button, a question box (Enter also asks), an "only these lectures" filter, a "passages to use" slider and a "write the answer with the LLM" checkbox. `build_ui` and `mount_ui` take `search=` and `client_factory=` so tests can use a model-free index and a fake LLM
- README: the web page section now describes the Search tab
- 19 new tests in `tests/test_ui_search.py`: empty index, job ids and titles in the index, re-indexing only new uploads and reloading the cached store, pruning a deleted job, an unreadable transcript, a missing embedding model, a broken index, LLM answers with timestamped citations, the lecture filter (including ids of deleted jobs), quote mode, all three fallbacks, and the real Gradio handlers. A fake runner writes real `transcript.json` files, and the hashing embedder means nothing is downloaded. `make check` passes (1178 tests, lint clean)
- Checked by hand in headless Chromium (Playwright, fake runner, no LLM): upload, open Search, "no lectures indexed yet", press the index button, "1 lecture(s) indexed", ask "What controls the step size?", get the learning-rate passage with "ML 2 at 00:00:00"
- The small picker-label leftover from 7.3a (a job that finishes before the first timer tick can still say "queued" in the picker) is still open; this step did not touch the timer

**How it works**
Search on the page is the same retrieval-augmented generation (RAG) pipeline as `notetaker ask`: the question is embedded into a vector, FAISS finds the transcript passages whose vectors point in the most similar direction (cosine similarity), those passages are numbered and handed to a free LLM with the instruction to answer only from them and cite by number, and our code then swaps each number for the lecture title and timestamp stored with that passage. The model never writes a timestamp itself, so a citation can never point at a moment that does not exist. The index is built from the jobs folder: each upload lives in `jobs/<job id>/transcript.json`, so the job id becomes the lecture id and the upload's title becomes the citation label. Ingest fingerprints each transcript with a SHA-256 hash, so pressing the button again only embeds new lectures. Because a web server answers several browsers at once on different threads, the index sits behind a lock (only one thread at a time may rebuild or load it), and the loaded index is cached and reloaded only when its manifest file's modification time changes. If no LLM is reachable, the tab degrades gracefully to quoting the best passage, so search still works on an offline laptop.

**Next up**
Step 7.4: Dockerfile + docker-compose for a local run.

---

## 2026-12-02 · Step 7.3b: Flashcards and quiz on the web page

**What I did**
- New module `src/notetaker/ui_study.py`, plain Python with no Gradio in it:
  - `load_job_file`: finds a job's `flashcards.json` or `quiz.json` and loads it with the Step 3.5 / 3.6 loaders, or returns a clear message instead: no lecture picked, still processing, job failed, not requested, the stage failed (with the reason from `step_errors`), or the file does not match its schema
  - Flashcards: a `CardSession` (cards, shuffled order, position, answer shown or hidden, path of the Anki CSV) and actions `flip_card`, `move_card` (wraps around both ends and hides the answer again), `shuffle_cards` (seedable) and `card_markdown`
  - Quiz: a `QuizSession` (questions, current question, the answer given to each) and actions `answer_question` (the first answer is locked in, so retrying cannot raise the score), `move_question` (stops at the first and last question), `restart_quiz`, plus `option_choices`, `question_markdown`, `feedback_markdown` (right or wrong, the key, the explanation, the timestamp to rewatch), `quiz_score` and `score_markdown` (running score and a "review these moments" list of missed questions with timestamps)
- `ui.py`: a new **Study** sub-tab under Lectures with **Flashcards** (Previous / Show answer / Next / Shuffle, a "Download Anki CSV" button that only appears when the job has one, and a one-line Anki import hint) and **Quiz** (answer buttons, Check, Previous / Next, Start over, feedback and score). Picking a lecture loads both; the 3-second timer reloads them only when the job's status changes (for example when it finishes), so a quiz in progress is never wiped by a refresh
- README: the web page section now describes the Study tab
- 15 new tests in `tests/test_ui_study.py` (every "nothing to study" reason, invalid and empty files, flip / move / wrap / shuffle as a permutation, scoring and locking, ends of the quiz, restart, the empty-session edge cases, and the real Gradio handlers including the locked answer buttons and the hidden Anki button), with a fake runner that writes real, schema-valid `flashcards.json`, `flashcards.csv` and `quiz.json`. Two tests in `tests/test_ui.py` updated for the longer handler outputs. `make check` passes (1159 tests, lint clean)
- Checked by hand in headless Chromium (Playwright, fake runner): upload, open Study, card 1 of 3, Show answer, Anki button present, pick B in the quiz, Check, "Correct" and "1 / 1 correct"
- Spotted a small leftover from 7.3a: if a job finishes before the page's first timer tick, its label in the lecture picker can still say "queued" until "Refresh list" is pressed. The status panel itself is right. Worth a one-line fix when 7.3c touches the timer

**How it works**
Each browser tab keeps its place in the deck and its quiz answers in `gr.State`, a small per-tab memory Gradio passes into every button handler. Every button calls a pure function: it receives the current session object and returns a new one, never editing the old one (the dataclasses are `frozen`, and changes go through `dataclasses.replace`). That is the "state in, state out" pattern used by many UI frameworks; it makes each action testable like a math function and means two tabs can never share and change the same object. Shuffling never moves the cards themselves: the session keeps a permutation of their indices and a position in it, so the card on screen is `cards[order[pos]]`, and "next" is `(pos + 1) mod n`, which is why the deck loops. The quiz stores one answer slot per question (empty until answered), so the score is just "how many filled slots equal the key", and missed questions point back to their lecture timestamps so studying leads straight to the right moment in the recording.

**Next up**
Step 7.3c: search across lectures on the web page (ask a question, get an answer with timestamped citations from the Phase 5 index).

---

## 2026-12-01 · Step 7.3a: Web page (Gradio) for uploads, status, notes and downloads

**What I did**
- Split Step 7.3 in three: 7.3a (today) is the page itself with upload, job status, transcript, notes and downloads; 7.3b adds flashcard and quiz views; 7.3c adds search across lectures
- New module `src/notetaker/ui.py`:
  - Plain functions with no Gradio in them: `submit_upload` (same checks as `POST /jobs`, in the same cheap-first order: file chosen, file type, steps / date / class days, queue not full, then copy into the job store and queue it), `job_choices` and `job_label` for the lecture picker, `status_markdown` (status, place in line, audio length, what was requested, errors) and `job_panel`, which turns one job into the text and file list the page shows
  - `build_ui`: a Gradio Blocks page with an **Upload** tab (file, title, study-material checkboxes, optional language / lecture date / class days) and a **Lectures** tab (picker, status, then Notes, Transcript and Downloads sub-tabs). A `gr.Timer` re-reads the selected job every 3 seconds and only redraws the transcript and notes when the status changes, so the page does not jump while you read
  - `mount_ui`: puts the page inside the FastAPI app at `/ui`, allowing Gradio to serve files from the jobs folder for the Downloads tab
- `create_app(..., ui=True)` mounts the page and redirects `/` to `/ui/`; the API is unchanged without it
- `notetaker serve` turns the page on when Gradio is installed, prints an install hint when it is not, and has a new `--no-ui` flag
- New optional extra `ui = ["gradio>=5.0"]`; `make install` (which CI runs) and `requirements.txt` now include it
- 20 new tests (`tests/test_ui.py`, plus 2 serve tests in `tests/test_api.py`): every upload rejection leaves nothing on disk, a full queue, picker order and labels, queued / done / failed panels, the "notes not requested" and "notes stage failed" messages, only result files offered for download, the real Gradio handlers (upload, pick, timer skip vs redraw), the mounted page next to a working API, and `serve` with and without Gradio. A small `ParkedQueue` test subclass never starts its workers, so queue positions are deterministic. `make check` passes (1144 tests, lint clean)
- Also checked it by hand in a real browser (headless Chromium driven by Playwright, fake transcriber): empty upload refused, upload queued, status turned to Done on its own, picker label updated, notes shown, `notes.md` downloaded

**How it works**
Gradio builds a web page from Python objects (a file box, checkboxes, a button, Markdown panels) and calls a Python function when you click, passing the current values of the input components and writing the return values into the output components. A Gradio app is itself a small web app, so instead of running a second server it is "mounted" inside the FastAPI app under `/ui`: one process, one port, and the page and the HTTP API share the same `JobStore` and `JobQueue`. A job uploaded with `curl` appears on the page and vice versa, and this single-process shape is what the free Hugging Face Spaces deploy needs later. To keep it testable, all real logic lives in plain functions that take the store and queue and return text or raise a clear error; the Gradio part is only wiring, and Gradio is imported inside `build_ui` so the rest of the project never needs it installed. Live updates use polling (a timer asks every few seconds) rather than pushing from the server, the same "submit, then poll" pattern as the API, with a little state in the browser tab (`gr.State`, the last status drawn) so unchanged content is skipped instead of re-sent.

**Next up**
Step 7.3b: flashcards (flip through cards, Anki CSV download) and an interactive quiz with scoring on the web page.

---

## 2026-11-30 · Step 7.2: Background job queue for transcription

**What I did**
- New module `src/notetaker/job_queue.py` with `JobQueue(store, runner, workers=1, max_pending=None, max_attempts=2)`:
  - A first-in, first-out line of job ids and a fixed number of worker threads that take the oldest one and run it, so at most `workers` transcriptions run at once
  - `submit` returns how many jobs are ahead; `position(job_id)` answers the same later; submitting a job that is already waiting or running does nothing, so a job can never run twice at once
  - `max_pending` caps the line: past it `submit` raises `QueueFullError`
  - `recover()` for server start: "queued" jobs are queued again, oldest first; "running" jobs (the server stopped mid-job) are retried until they have been tried `max_attempts` times, then marked "failed" so one bad file cannot crash the server on every restart
  - `stop()` lets the running job finish and leaves waiting jobs "queued" on disk for the next `recover()`; `stats()` and `join(timeout)` for monitoring and tests
- `Job` gained `attempts`, counted by `run_job`; `JobStore` gained `delete`
- API: `FastAPI BackgroundTasks` replaced by the queue. A lifespan hook runs `recover()` and starts the workers at server start and stops them at shutdown. `GET /jobs/{id}` and the `POST /jobs` reply now include `queue_position`; a full line gives 503 with `Retry-After: 60`, checked before the upload is saved (and the upload is removed if another request took the last place meanwhile); `/health` reports `{"workers", "pending", "running"}`
- New settings `NOTETAKER_API_WORKERS` (1) and `NOTETAKER_API_MAX_QUEUED` (20), in `.env.example`
- Fixed a gap from 7.1b: `notetaker serve` used the plain transcription runner, so `steps=all` uploads to the real server produced no notes. It now wraps it in `notes_runner`, and a test checks this
- 18 new tests (`tests/test_job_queue.py` and 4 in `tests/test_api.py`): oldest-first order, never more than `workers` at once, positions, the full-line limit, no double runs, a failing or deleted job not killing the worker, restart recovery with the retry cap, stop then resume, and through HTTP: position, 503 + Retry-After with nothing left on disk, settings, and startup recovery. Blocking fake runners with timeouts make the threading tests deterministic; ran them 25 times in a row with no flakes. `make check` passes (1124 tests, lint clean). Also started the real server and checked `/health` and the new schema fields

**How it works**
Before, every upload started its own transcription right away, so five uploads meant five Whisper models fighting over one CPU and its memory. Now uploads join a line. A small pool of worker threads (one by default) sleeps until there is work, takes the oldest job, runs it and goes back for the next. The threads share the line safely through a `threading.Condition`: a lock plus a "doorbell". Every change to the line happens while holding the lock, so two workers can never take the same job; a worker with nothing to do calls `wait()`, which releases the lock and sleeps until `submit` rings the bell. Threads (not processes) are enough because the heavy parts, CTranslate2 inside faster-whisper, ffmpeg and waiting for the LLM, run outside Python's global interpreter lock. Because the job records already live on disk, a restart loses nothing: at startup the queue reads them back and re-queues what was unfinished, with a retry cap as a guard against a "poison" job that crashes the server each time. A full line answers 503 with a Retry-After header, the standard HTTP way to say "busy, come back in a minute", which is better than silently accepting work that would wait for hours.

**Next up**
Step 7.3: web UI (Gradio): upload, view notes, flashcards, search.

---

## 2026-11-27 · Step 7.1b: Notes for API jobs

**What I did**
- New upload form fields on `POST /jobs`: `steps` (`all`, or a comma list such as `notes,flashcards`), `lecture_date` (YYYY-MM-DD) and `class_days` (e.g. `mon,wed,fri`). They are checked before the upload is saved, so a typo gets a 400 in milliseconds and leaves nothing on disk
- `Job` gained `steps`, `lecture_date`, `class_days` and `step_errors`
- New `notes_runner(base, client_factory, options)` in `src/notetaker/jobs.py`: wraps the transcription runner, then runs the Step 4.1 LangGraph pipeline on the new transcript and writes its files (notes, concepts, flashcards incl. Anki CSV, quiz, tasks, `todo.json`, `tasks.ics`, `pipeline.json`) into the job folder. Every file is added to the job's `outputs`, so the existing download endpoint serves them
- The LLM client is built only when a job needs one, so `notetaker serve` still starts with no LLM configured and transcript-only jobs are unchanged
- Fail soft: a missing API key or a failed stage goes into `step_errors` and the job is still `done` with whatever worked
- New endpoint `GET /jobs/{id}/notes` (404 if notes were not asked for or the stage failed, with the reason; 409 until done). Downloads of `.csv` and `.ics` now get `text/csv` and `text/calendar` content types
- 12 new tests in `tests/test_api_notes.py`, all offline. The main one uploads through the API with `steps=all`, replays the recorded LLM cassette from Step 4.4, and checks the job writes byte-identical `notes.json`, `flashcards.csv`, `quiz.json` and `todo.json` to the agent golden files. Others cover form parsing, offline tasks with no client, a missing key, garbage LLM replies and every error code. `make check` passes (1106 tests, lint clean); also ran the real server and checked the 400 path and the new route in the OpenAPI schema
- README: Web API section now shows the notes flow and the new fields

**How it works**
The API already ran a "runner" function for each job (transcribe the upload, write the transcript). Instead of editing that function, `notes_runner` wraps it: it calls the original runner, then, if the job asked for any steps, loads the transcript it just wrote and hands it to the same agent pipeline the `notetaker agent` command uses. This is the decorator pattern: a function that takes a function and returns a new one with extra behaviour, which keeps transcription and notes separately testable. The LLM client comes from a factory function that is only called when needed (lazy creation), so a server with no API key still transcribes. Per-job choices are merged into the default pipeline options with `dataclasses.replace`, which makes a modified copy and re-runs validation. The strongest test reuses the recorded LLM conversation from Step 4.4: same transcript and settings mean the same prompts, so the replayed answers produce exactly the golden files, proving the API path and the CLI path give identical results without any network calls.

**Next up**
Step 7.2: background job queue for transcription.

---

## 2026-11-26 · Step 7.1a: FastAPI backend for transcription jobs

**What I did**
- Split Step 7.1 in two: 7.1a (today) is the API itself with transcription jobs; 7.1b adds the notes stage (notes, flashcards, quiz, tasks) to API jobs
- New module `src/notetaker/jobs.py` (no FastAPI imports):
  - `Job`: a pydantic record (id, status `queued` / `running` / `done` / `failed`, file name, title, language, timestamps, audio duration, error, list of output files)
  - `JobStore`: one folder per job under `outputs/jobs/<id>/` with `job.json`, the upload saved as `input.<ext>`, and the results. Uploads are copied in 1 MiB pieces and stop as soon as they pass the size limit; empty or oversized uploads leave nothing behind. Ids are checked against a strict pattern and downloads against the job's own `outputs` list, so no request can reach files outside a job folder. `job.json` is written atomically (temp file, then rename) under a lock
  - `run_job`: queued -> running -> done, or failed with the error message recorded
  - `transcribe_runner`: the real work (Whisper via `transcribe`, then `transcript.json` + `transcript.md`); the API takes any runner, so tests pass fakes
- New module `src/notetaker/api.py`: `create_app(store, runner)` builds a FastAPI app with `GET /health`, `POST /jobs` (202 Accepted + `Location` header; 415 for unknown file types, 413 over the limit, 400 for an empty file), `GET /jobs`, `GET /jobs/{id}`, `GET /jobs/{id}/transcript` (409 until done, with the error if it failed) and `GET /jobs/{id}/files/{name}`
- New command `notetaker serve` (`--host`, `--port`, `-m` size or export folder) running the app with uvicorn; a friendly message if the API packages are missing
- New setting `NOTETAKER_API_MAX_UPLOAD_MB` (default 500), documented in `.env.example`
- New optional extra `[api]` (fastapi, python-multipart, uvicorn); `httpx` joins `[dev]` for FastAPI's TestClient. `make install` and `requirements.txt` now install `.[dev,api]`, so CI runs the API tests
- 38 new tests in `tests/test_jobs.py` and `tests/test_api.py`: store behaviour (chunked copy, size limit at and over the edge, cleanup, bad ids, path tricks in file names, newest-first listing, validated and thread-safe updates), the full upload -> poll -> fetch flow with a fake runner, every error code, a failing runner, an end-to-end test that uploads a generated wav decoded by real ffmpeg and "heard" by a fake model, and `notetaker serve` with a fake uvicorn. `make check` passes (1094 tests, lint clean). Also started the real server and checked `/health`, the 415 path and the generated OpenAPI schema with curl
- README: "Web API" section with curl examples and an endpoint table

**How it works**
Transcribing a lecture takes minutes, but web requests should finish in seconds (browsers, proxies and free hosts like Hugging Face Spaces cut off long ones). So the API uses the "submit, then poll" pattern: `POST /jobs` saves the file, creates a job record and immediately answers 202 Accepted with the job id; the transcription runs after the response through FastAPI's `BackgroundTasks`; the client asks `GET /jobs/{id}` every few seconds until the status is `done`, then fetches the results. The job state lives on disk rather than in memory, so a restart does not lose finished work, and all storage goes through one small `JobStore` class, so swapping in Redis or Postgres later would not touch the endpoints. FastAPI reads Python type hints to parse and validate each request (path parameters, the multipart upload, form fields) and to generate interactive docs at `/docs`. The app is built by a factory function, `create_app(store, runner)`, which is dependency injection again: tests hand it a temp-folder store and a fake runner, so the whole HTTP flow is tested in milliseconds with no model and no network.

**Next up**
Step 7.1b: optional notes stage for API jobs (notes, flashcards, quiz, tasks via the agent pipeline).

---

## 2026-11-25 · Step 6.4c: Speed / accuracy / size tradeoff across precisions

**What I did**
- New module `src/notetaker/quantize_eval.py` and a new command, `notetaker quantize-eval`:
  - Takes one or more models (Whisper sizes or `export-ct2` folders); the **first** is the reference, normally the float32 export
  - `run_model`: loads one model, does one untimed warm-up transcription, then times every held-out clip with identical settings (same beam size and language, no chunking, no word timestamps), then frees the model before the next one loads
  - `run_quantize_eval`: decodes the clip WAVs once (so file reading is in nobody's time), runs every model, and saves all transcripts and timings to `reports/quantization_runs.json`
  - `evaluate_runs` (re-score mode, `--from-runs`, no model needed): per model, pooled WER / CER and term recall against the captions, real-time factor, size on disk, a paired bootstrap 95% interval for the WER change against the reference, and **drift**, the WER of the model's transcripts measured against the reference model's transcripts
  - `recommend`: the fastest model whose WER is not measurably worse than the reference (interval reaches zero or below), ties broken by size
  - Writes `reports/quantization.md` (the tradeoff table, a plain sentence per model like "2.1x the speed, 3.8x smaller, WER +0.2 pp", and the pick) plus `quantization.json`
- Reused the Step 6.3 building blocks instead of copying them: `ClipScore` and `SystemSummary` key their counts by system name, so here the "systems" are just model labels, and `paired_bootstrap` is used as is
- Notebook: new cell after the int8 export that also exports float32 and float16 and runs `quantize-eval`; its report lands in the zip
- 23 new tests: 22 in `tests/test_quantize_eval.py` (fake models and fake export folders, no torch, run in the main CI job: scoring, drift edge cases, skipped empty captions, input checks, the recommendation rule, save / load round trip, warm-up not timed via a fake clock, "auto" compute type follows storage, end to end, CLI full run then re-score, CLI errors) and 1 in `tests/test_quantize_export.py` that exports a tiny Whisper as float32 and int8 and runs the real pipeline through faster-whisper. The notebook test now also checks the `quantize-eval` line parses. `make check` passes (1084 tests, lint clean), and so does the fine-tuning CI job's test set
- Real numbers need the fine-tuned adapter, which comes from the Colab/Kaggle run already tracked as 8.2b, so that step now also commits `reports/quantization.md`

**How it works**
Quantization trades accuracy for speed and size, so a fair comparison needs all three axes measured on the same data. Speed is the real-time factor: total seconds spent transcribing divided by total seconds of audio, after one warm-up call, because the first call into CTranslate2 allocates memory and selects kernels and would otherwise penalise whichever model happened to run first. Accuracy is pooled WER against the human captions, plus a paired bootstrap interval for the difference from float32: resample clips with replacement thousands of times, keep each clip's two error counts together, and read off the 2.5th and 97.5th percentiles of the WER difference. The new idea is drift. WER against the captions mixes two things, Whisper's own mistakes and the effect of rounding. Scoring int8's output against float32's output instead cancels the shared mistakes, so drift answers "how often did rounding change a word at all", which is the cleanest measure of quantization damage (if drift is 1%, the int8 model wrote the same thing as float32 99% of the time). Because "auto" already runs each export at its stored precision (Step 6.4b), the int8 row really is int8 math and the float32 row really is float32 math.

**Next up**
Step 7.1: FastAPI backend (upload audio, job status, fetch results).

---

## 2026-11-24 · Step 6.4b: Local CTranslate2 folders as models

**What I did**
- Split the old Step 6.4b in two: 6.4b (today) makes exported models usable everywhere; 6.4c builds the speed / accuracy tradeoff table across precisions on the test clips
- New module `src/notetaker/model_source.py` (no heavy imports) that decides what a `--model` string names:
  - `resolve_model_source`: a known size ("tiny" ... "large-v3") is a Hub model; anything else must be a CTranslate2 folder containing `model.bin` and `config.json`. Clear errors for a missing path, a file, an empty folder, and especially the LoRA adapter folder ("run `notetaker export-ct2 --model-dir ...` first"). A size name wins over a same-named folder; `./small` picks the folder
  - Reads `export.json` (written by Step 6.4a) for the storage type, and measures the folder size
  - `auto_compute_type`: with the compute type on "auto", an export runs at the precision it was stored in (int8 as int8; float32 as float32; float16 as float16 on a GPU and float32 on a CPU; int8 as int8_float16 on a GPU). Without this, "auto" on a CPU would have turned every export into int8 and a precision comparison would compare int8 with int8
  - `model_size_mb`: folder size, or for a Hub model the size of its cached download, found with `local_files_only=True` so it can never trigger a download
- `transcribe.py`: `load_model` passes the folder straight to faster-whisper (its `WhisperModel` already accepts a path) with the matching compute type; transcripts record the folder's name ("whisper-small-lora-ct2-int8"), not its full path
- `benchmark.py`: results gain `model_path`, `quantization` and `model_size_mb` (optional, so old `benchmark.json` files still load); the table gains "Stored" and "Size (MB)" columns
- CLI: `notetaker transcribe -m` and `notetaker benchmark -m` take sizes or folders, validated by a custom argparse `type=` function so a bad value is a normal usage error before any audio is decoded; progress lines say "local model whisper-small-lora-ct2-int8 (int8)"
- `dir_size_mb` moved from `quantize.py` to `model_source.py` (still importable from `quantize`)
- 37 new tests: 36 in `tests/test_model_source.py` (fake export folders, no model loaded: name vs folder rules, every error message, the compute-type table, that `load_model` hands faster-whisper the path and precision, transcript labels, benchmark fields and table, the CLI including a 3-model benchmark of a size plus int8 and float32 exports) and 1 in `tests/test_quantize_export.py` that exports a tiny Whisper as int8 and float32 and runs the real `transcribe` and `benchmark_model` on both folders. `make check` passes (1061 tests, lint clean)
- README: "Using an exported model" section

**How it works**
faster-whisper's `WhisperModel` already accepts either a size name (it downloads that model) or a path to a converted folder, so loading needed no new machinery. The work was everything around loading. First, validation: argparse lets you give each option a `type=` function that receives the raw string; ours resolves it and raises `ArgumentTypeError` with a helpful message, which argparse prints as a normal usage error, so a typo fails instantly rather than after decoding an hour of audio. Second, precision: an export stores weights in one format (storage type, chosen at export time), but CTranslate2 can compute in another (compute type, chosen at load time) and converts on load. The project's old "auto" rule was simply "int8 on CPU, float16 on GPU", which ignores how the weights were stored. Now "auto" reads `export.json` and keeps the stored precision unless the device cannot do it fast (CPUs have no fast float16 math, so float16 weights are widened to float32 there). This matters for Step 6.4c: to measure what int8 rounding costs, the float32 export must really run in float32. Third, labels and size: reports show the folder name, and the benchmark records size on disk, one axis of the speed / accuracy / size tradeoff.

**Next up**
Step 6.4c: run each precision of the export on the held-out test clips and build the tradeoff table (WER, term recall, real-time factor, size) in `reports/quantization.md`.

---

## 2026-11-23 · Step 6.4a: Export the fine-tuned Whisper to CTranslate2 (int8)

**What I did**
- Split Step 6.4 in two: 6.4a (today) is the export itself; 6.4b is the speed / accuracy tradeoff table across precisions
- New module `src/notetaker/quantize.py` and a new command, `notetaker export-ct2`:
  - `save_merged`: loads base Whisper + the LoRA adapter (`load_finetuned`), folds the adapter into the weights with peft's `merge_and_unload()`, and saves a plain Hugging Face folder (config, weights, tokenizer, feature-extractor settings), making sure `tokenizer.json` exists because faster-whisper needs it
  - `convert_to_ct2`: runs CTranslate2's converter with a chosen weight storage type (`int8` default, `int8_float16`, `float16`, `float32`) and copies the tokenizer and preprocessor files next to the weights
  - `verify_ct2`: loads the result in faster-whisper and decodes one second of silence, so a missing file fails at export time, not on the next real run
  - `export_ct2`: the whole thing. The merged float32 model lives in a temporary folder that is deleted afterwards (or kept with `--keep-merged`), and `export.json` records the source adapter, base model, precision, both sizes and the compression ratio
  - Folder safety: it will not overwrite without `--force`, never writes into the adapter folder, and even with `--force` refuses to delete a folder that is not a previous export (no `export.json`), so a typo in `--out` cannot wipe anything
  - Default output: `models/whisper-small-lora-ct2-int8` next to the run folder
- Notebook: new section 9 runs the export after the evaluation (the export is not zipped since the same command rebuilds it from the small adapter on a laptop)
- 21 new tests. `tests/test_quantize.py` (11, no torch, run in the main CI job): argument checks, folder rules, CLI wiring. `tests/test_quantize_export.py` (10, on a tiny random Whisper with a tiny real byte-level tokenizer, run in the CI fine-tuning job): the merged model gives the same logits as the adapter model (and the adapter really changes them); the float32 CTranslate2 model matches PyTorch's encoder output to 1e-4 and its greedy tokens exactly; int8 is smaller and its output is over 0.99 correlated with float32 but not identical; all four storage types export, load and verify; full faster-whisper transcription with word timestamps; `--force` and `--keep-merged`; the CLI end to end. `make check` passes (1024 tests, lint clean)
- README: "Exporting for fast inference (int8)" section

**How it works**
There are three ideas. First, merging: LoRA computes W x + (alpha / r) B A x, and since both terms are linear in x the correction can be added into the weight once, W_merged = W + (alpha / r) B A. The merged model has exactly the original shapes, so any Whisper tool can load it and inference costs nothing extra for the adapter. Second, the engine: faster-whisper runs Whisper on CTranslate2, a C++ inference engine, which needs its own file format; the converter reads the Hugging Face weights and writes `model.bin` plus a vocabulary. Third, int8 quantization: for each row w of a weight matrix, store a scale s = max(|w_i|) / 127 and integers q_i = round(w_i / s) in [-127, 127], so w_i is approximated by s * q_i with error at most s / 2. Weights drop from 4 bytes to 1 (about 4x smaller on a real model) and CPUs can use fast integer instructions, at a small accuracy cost that Step 6.4b will measure. Storage type (chosen at export) is separate from compute type (chosen when loading), so one int8 export runs as int8 on a CPU and as int8_float16 on a GPU. Testing note: the converter and faster-whisper need a real tokenizer, so the tests build a tiny one (256 byte symbols plus Whisper's special tokens, with `<|notimestamps|>` last because faster-whisper treats every id after it as a timestamp), which keeps the full pipeline offline and fast.

**Next up**
Step 6.4b: let `transcribe` and `benchmark` accept a local CTranslate2 folder as the model, then build the speed / accuracy tradeoff table across precisions in `reports/quantization.md`.

---

## 2026-11-22 · Step 6.3a: Evaluation code for fine-tuned vs base Whisper

**What I did**
- Step 6.3 needs a real GPU run to produce real numbers, which this sandbox cannot do, so I split it: 6.3a is the evaluation code (today); the real run is now step 8.2b in the roadmap, since it needs you to start a free Colab/Kaggle session. That keeps the nightly builds moving on 6.4 and Phase 7 in the meantime
- New module `src/notetaker/finetune_eval.py` and a new command, `notetaker finetune-eval`:
  - Full run: loads base Whisper + the saved adapter once, transcribes every clip of the held-out **test** split with the adapter on, then again inside `model.disable_adapter()` (exactly the base model), and saves both transcripts per clip to a JSONL file
  - Re-score mode, `--from-transcripts`: scores a saved JSONL with no model and no torch, in seconds, so the report can be rebuilt on a laptop or with a new term list
  - Metrics reuse Phase 2's code: pooled WER / CER (`wer.py`) and technical-term recall / precision (`term_recall.py`), overall and per lecture
  - Paired bootstrap 95% interval for the WER change (2000 resamples by default, seeded, vectorised with numpy) plus a one-sentence verdict: improved, worse, or "cannot tell"
  - Per-term table (how often each term was transcribed correctly before vs after), the most improved and most worsened example clips, and the training facts from `finetune.json` (base model, LoRA rank, best step, trainable parameters, hours of training audio)
  - Writes `reports/finetune.md` and `reports/finetune.json`; clips whose caption is empty after normalization (such as "[MUSIC]") are skipped and listed instead of crashing the run
- Notebook: new section 8 runs `notetaker finetune-eval` on the test lectures and displays the report; the zip now includes the report and transcripts
- 20 new tests: 18 in `tests/test_finetune_eval.py` (hand-checked WER and term counts on a 3-clip example, pooling, skipped clips, bootstrap behaviour on identical systems, a consistent improvement and pure noise, reproducibility, markdown and JSON, CLI) and 2 end-to-end tests on the tiny random Whisper, including that the "base" transcripts match a fresh copy of the untouched model. The CI fine-tuning job runs them too. `make check` passes
- README: "Evaluating fine-tuned vs base" section

**How it works**
The fair comparison is one model, two modes. LoRA computes W x + (alpha / r) B A x, and turning the adapter off just drops the second term, so the base and fine-tuned transcripts come from identical weights, audio, decoding and normalization; the only difference is the adapter. Error rates are pooled (total errors divided by total reference words) rather than averaged per clip, so short clips do not get outsized weight. The important statistical idea is the paired bootstrap. The test clips are one random sample, so the measured WER difference is itself noisy. To estimate how noisy, draw n clips with replacement from the n test clips, recompute both pooled WERs on that resample, take the difference, and repeat 2000 times; the 2.5th and 97.5th percentiles give a 95% interval. "Paired" means a drawn clip brings both models' errors with it, so clip difficulty (a mumbled or noisy clip is hard for both) cancels out and the interval is much tighter than comparing two independent WERs. If the whole interval is below zero, the improvement is unlikely to be luck. One honest caveat is written into the report: clips from the same lecture are correlated (same speaker and topic), so resampling clips as if independent makes the interval slightly too narrow; with only a few test lectures, resampling whole lectures would be too coarse to say anything. Engineering note: the bootstrap draws a 2000 x n matrix of random clip indices and sums rows with numpy, replacing a slow double loop with one array operation.

**Next up**
Step 6.4: int8 quantization (CTranslate2) of the best model, speed/accuracy tradeoff table. Whenever you have an hour, run the notebook on a free Colab T4 (step 8.2b) to get the real fine-tuning numbers.

---

## 2026-11-21 · Step 6.2b: Free-GPU Colab/Kaggle notebook for LoRA fine-tuning

**What I did**
- Added `notebooks/finetune_whisper_small.ipynb`, which runs the whole fine-tuning pipeline on a free Colab or Kaggle T4 with no API keys or tokens: check the GPU, clone the repo and install `.[finetune]`, `notetaker evalset` (download the OCW lectures + captions), `notetaker finetune-data` (dry run, then build), write a config sized for the GPU, `notetaker finetune` (dry run, then train), plot train and validation loss with the saved step marked, compare base vs fine-tuned transcripts on a few validation clips, and zip `adapter/` + `finetune.json` + `train_config.json` + the plot for download (Colab), Google Drive (optional) or the Kaggle Output tab
- `SMOKE_TEST = True` (the default) trains 20 steps into a separate `-smoke` folder, so a broken setup fails in a minute instead of an hour, and a smoke run never overwrites a real one
- New module `src/notetaker/runtime.py` (no torch import) so the notebook's logic is tested in CI instead of living in untested cells:
  - `detect_platform()`: Colab, Kaggle or local, from environment variables those hosts always set
  - `default_paths()`: where data, output and the saved zip go on each host (on Kaggle, big audio goes to `/kaggle/temp` and only the small results to the saved `/kaggle/working`)
  - `suggest_batch()`: batch 8 on a 16 GB GPU, 4 on 10 to 14 GB, 2 on 6 to 10 GB, else 1, with gradient accumulation scaled so the effective batch stays 16
  - `notebook_config()` and `write_config()`: a validated `FinetuneConfig` for this GPU (fp16 on GPU, smoke-test settings) saved as JSON for `notetaker finetune --config`
- Added to `finetune.py`: `load_finetuned(out_dir)` rebuilds base Whisper + the saved adapter from `finetune.json`, and `transcribe_clips(...)` greedy-decodes clips in batches. Step 6.3 will reuse both
- 29 new tests: `tests/test_runtime.py` (platforms, paths, batch sizes, configs round-tripping through the CLI loader), `tests/test_notebook.py` (valid nbformat 4.5, no committed outputs, every code cell parses, every `!notetaker ...` line is accepted by the real CLI parser, the pipeline is complete, no secret-looking strings or paid APIs, no em dashes), and 3 tiny-Whisper tests for loading and transcribing, including that `disable_adapter()` gives exactly the base model's transcripts. ruff also lints the notebook. `make check` passes (983 tests, lint clean)
- Ran the notebook's Python cells locally with a tiny random Whisper standing in for the downloads. That caught a real bug before it shipped: on Kaggle the config file would have been copied onto itself and crashed the save step. The config now lives inside the output folder and travels in the zip
- README: Colab badge and a "Free-GPU notebook" section
- Honest note: the notebook has not run on a real GPU yet (this sandbox has none and cannot download Whisper small or reach ocw.mit.edu). Open it in Colab, run with `SMOKE_TEST = True`, then the full run, and unzip the result into `models/` for Step 6.3

**How it works**
A notebook is a thin driver here: every real step is a `notetaker` command or a package function, so the same code runs on a laptop, in CI (with tiny models) and on Colab, and the notebook cannot drift away from the tested code. Two engineering points worth explaining. First, memory vs batch size: GPU memory needed during training grows roughly linearly with the batch, because every clip's activations are stored for the backward pass. Halving the batch and doubling gradient accumulation keeps the same effective batch (16 clips averaged per optimizer step), so the maths of the update is unchanged and only the wall-clock time grows. Second, the before / after check uses one model, not two: LoRA computes W x + (alpha / r) B A x, and peft's `disable_adapter()` simply skips the B A term, so inside that block the model is exactly the pretrained Whisper. That halves GPU memory for the comparison, and a test proves the "adapters off" output matches a fresh base model. The quick WER in the notebook pools errors across clips (sum the substitutions, deletions and insertions, then divide by total reference words) rather than averaging per-clip WERs, which would let a 3-word clip count as much as a 70-word one.

**Next up**
Step 6.3: Evaluate fine-tuned vs base: WER + technical-term recall, write up in `reports/finetune.md`.

---

## 2026-11-20 · Step 6.2a: LoRA training code for Whisper (data, LoRA, training loop, CLI)

**What I did**
- Step 6.2 was too big for one night, so I split it: 6.2a is the training code (today), 6.2b is the free-GPU Colab/Kaggle notebook that runs it on Whisper small
- Added `src/notetaker/finetune.py` and a new command, `notetaker finetune`:
  - `FinetuneConfig`: every setting in one dataclass (base model, LoRA rank / alpha / dropout / target layers, learning rate, batch size, gradient accumulation, steps, warmup, eval interval, fp16, seed), validated, saved with the run, loadable from JSON with `--config` (unknown keys are rejected so a typo cannot be silently ignored)
  - Data: reads the Step 6.1 `metadata.jsonl` files, checks every clip exists and fits in 30 s, reads WAVs with the built-in `wave` module, tokenizes labels up front and drops (and counts) any over Whisper's 448-token decoder limit, and loads audio lazily per item so hours of clips never sit in memory
  - `WhisperCollator`: stacks the 80 x 3000 spectrograms, pads labels with -100 and strips the duplicated start token
  - `apply_lora` (via `peft`) on the attention `q_proj` / `v_proj` layers, r = 32, alpha = 64 by default
  - A hand-written PyTorch training loop: AdamW on the adapter weights only, linear warmup then linear decay, gradient accumulation, gradient clipping, fp16 autocast with a GradScaler on GPU, token-weighted validation loss every `eval_every` steps, and the best adapter saved whenever the validation loss improves
  - `run_finetune` writes `<out>/adapter/` (a few MB) and `<out>/finetune.json` (settings, data plan, trainable vs total parameters, the full loss history for plots in Step 6.3)
  - `--dry-run` counts clips, hours and lectures per split and prints steps per epoch and total epochs without loading any model, and warns past 20 epochs (overfitting risk on a small dataset)
- New optional extra `pip install -e ".[finetune]"` (torch, transformers, peft); the rest of the package still works without it, because these imports happen inside the functions that need them
- New CI job `finetune` that installs the CPU-only PyTorch build and runs only the fine-tuning tests, so the main job stays fast
- 37 new tests in `tests/test_finetune.py` (no torch: config, schedule, data, plan, dataset with fakes, CLI) and `tests/test_finetune_training.py` (skipped without torch). The training tests build a 37k-parameter random Whisper offline and check: only `lora_` weights are trainable; the wrapped model gives exactly the same loss as the original before training; the loss more than halves when overfitting two clips; validation runs on schedule and the best step is recorded; two runs with the same seed match; the saved adapter reloads onto a fresh base model with non-zero B matrices; the CLI trains end to end. `make check` passes (954 tests, lint clean)
- README: new "LoRA fine-tuning" section
- Honest note: no real Whisper small run yet. This sandbox has no GPU and cannot download the model; that is Step 6.2b on a free Colab/Kaggle GPU

**How it works**
Full fine-tuning updates every weight matrix W in Whisper small, 242M numbers: too much memory for a free GPU and very easy to overfit with a few hours of lecture audio. LoRA freezes W and learns a low-rank correction, W + (alpha / r) B A, where B is d x r and A is r x k with r much smaller than d and k. The intuition is that the change needed to adapt a big pretrained model to a new domain lives in a small subspace, so a rank-32 update is enough. B starts at zero, so at step 0 the model is exactly the pretrained Whisper (a test checks this), and training only moves it gradually. Training uses teacher forcing: the decoder sees the correct previous tokens and the loss is the cross-entropy of each next token; padding positions get the label -100, which PyTorch's cross-entropy ignores. Three engineering details worth explaining in an interview. Gradient accumulation: add the gradients of several small batches (each loss divided by their count) before one optimizer step, which equals one big batch without its memory cost. Warmup: Adam's running averages are noisy for the first steps, so the learning rate ramps up from 0 instead of taking full-size steps on bad estimates. Mixed precision: compute in fp16 for speed and memory, but scale the loss up before the backward pass so tiny gradients do not round to zero, then scale back before the update. One lesson from the tests: a LoRA adapter on a tiny random model barely learned, because its frozen output embeddings were so small that every logit stayed near zero; full fine-tuning learned fine. LoRA relies on the frozen weights already being useful, which is true for real Whisper and was fixed in the test by using a larger random initialisation.

**Next up**
Step 6.2b: Colab/Kaggle free-GPU notebook that runs `notetaker finetune` on Whisper small and saves the adapter.

---

## 2026-11-19 · Step 6.1: Fine-tuning dataset from the eval-set audio (train/val split, no leakage)

**What I did**
- Added `src/notetaker/finetune_data.py` and a new command, `notetaker finetune-data`. It reads the lectures downloaded by `notetaker evalset` (`audio.flac` + `reference.json`), glues neighbouring caption cues into clips of at most 30 seconds, labels each clip with its caption text, and writes `<out>/<split>/metadata.jsonl` plus one WAV per clip, the Hugging Face "audiofolder" layout that Step 6.2's Colab notebook can load in one line
- Labels drop sound tags and speaker labels (reusing `strip_caption_markup` from Step 2.2) but keep case and punctuation, because Whisper is trained to write cased, punctuated text
- Clips are cut at long silences (`--max-gap`, default 1.5 s) and padded by up to 0.2 s into the surrounding silence, never more than half the gap, so padding cannot pull in a word from the next clip. Single cues over 30 s, clips under 1 s, empty cues and clips past the end of the audio are dropped and counted
- Split by whole lecture (default) or whole course (`--group-by course`), never by clip. Lectures can be named (`--test`, `--val`) or assigned from fractions (25% / 25% of lectures by default) using a hash of "seed:lecture id", so the split is reproducible and adding a lecture does not reshuffle the old ones
- An independent leakage check runs on the final clips: the same lecture or group in two splits is an error that stops the build; a sentence of 8+ words appearing (after normalization) in two splits is a warning. It runs on the captions first, so problems show up before any slow audio work
- `--dry-run` reads only the captions and prints the split table without loading audio or writing anything. `dataset.json` records the settings, which lecture went where, and clips / hours / words per split. An existing dataset is only replaced with `--force`, and only the folders this command made are removed
- `data/finetune/` is gitignored (the clips are CC BY-NC-SA audio and can be regenerated)
- 30 new tests in `tests/test_finetune_data.py`, all offline: merging, gap cuts, overlap, every drop reason, padding limits, deterministic and grouped splits, leakage errors and warnings, clips checked sample-for-sample against the source audio, dry run, `--force` and the CLI with real ffmpeg decoding. `make check` passes (917 tests, lint clean)
- README: new "Fine-tuning data" section
- Honest note: this sandbox cannot reach ocw.mit.edu, so there are no real clip counts yet. Run `notetaker evalset` then `notetaker finetune-data --dry-run` locally to see them

**How it works**
Whisper only ever looks at 30 seconds of audio, so training examples must be short clips paired with exactly what was said. The OCW captions already give that: each cue has a start time, an end time and text, so cutting the lecture audio at cue boundaries gives aligned (audio, text) pairs for free. The part worth explaining in an interview is leakage. If you split clips randomly, neighbouring clips from the same lecture land in both train and test; they share the topic, the vocabulary, the room acoustics and the speaker's voice, so the test score measures memorisation, not generalisation. Splitting by lecture (or by course, which roughly means by speaker) is "group k-fold" thinking: the unit you split on must be the unit you want to generalise to, which here is a new lecture. The hash-based assignment gives each lecture a fixed pseudo-random rank, so the split is reproducible without storing it and stable as the manifest grows. A second, independent check on the finished data is defence in depth: if a later code change broke the split logic, the build would fail instead of silently producing a leaky dataset. One consequence for Step 6.3: the fine-tuned vs base comparison must use only the test lectures, so the base model gets re-scored on that split rather than reusing the all-lecture baseline.

**Next up**
Step 6.2: LoRA fine-tune Whisper small on technical lecture audio (Colab/Kaggle free GPU notebook).

---

## 2026-11-18 · Step 5.5: Hybrid search (BM25 + vectors) vs the 5.4 baseline

**What I did**
- Added `src/notetaker/bm25.py`: BM25 keyword search written from the formula with numpy and an inverted index (term to the passages containing it). No model, nothing saved to disk: it is rebuilt from the passages in milliseconds. It has the same `search(query, k, lecture_ids)` method and returns the same `SearchHit`s as `VectorStore`, so anything that searches can use either
- Added `src/notetaker/hybrid.py`: two fusion methods as small pure functions, `reciprocal_rank_fusion` (RRF, c = 60) and `linear_fusion` (alpha times min-max scaled vector score plus 1 - alpha times scaled BM25 score), and a `HybridRetriever` that runs vector search and BM25 over the same passages (top 50 each) and fuses them. A `Retriever` Protocol names the shape all three share, and `make_retriever(store, "vector" | "bm25" | "hybrid" | "hybrid-linear")` builds one by name
- `notetaker eval-retrieval` now takes `--retriever` (several to compare), `--alpha` and `--rrf-c`, also with `--index`. BM25 ignores the embedder, so it is scored once per passage size. The report's first column is now "Retriever"
- New report `reports/hybrid.md` (the 5.4 report is unchanged as the baseline). At 120-word passages: baseline hashing recall@5 = 0.837, MRR = 0.717; BM25 0.913 / 0.782; RRF hybrid 0.875 / 0.754 (best recall@10, 0.962); linear hybrid at alpha 0.5 0.837 / 0.722. An alpha sweep only matched BM25 at alpha 0.2 to 0.3
- 42 new tests in `tests/test_bm25.py` and `tests/test_hybrid.py`, all offline: idf and scores checked against hand computation, saturation, length penalty and b = 0, tie-breaking, lecture filter, RRF and linear fusion against the formulas, the retriever, the eval on the demo set and the CLI. `make check` passes (887 tests, lint clean)
- README: new "Hybrid search" section
- Honest note: the vector side is still the model-free hashing embedder because the sandbox cannot download MiniLM. The command at the top of `reports/hybrid.md` produces the MiniLM + BM25 comparison locally

**How it works**
BM25 scores a passage by summing, over the question's words, idf(word) times a term-frequency part. idf = ln(1 + (N - n + 0.5) / (n + 0.5)) is large for words that appear in few passages, so a rare word like "Bellman" counts far more than "matrix". The tf part, tf (k1 + 1) / (tf + k1 * norm), rises with each repeat but levels off at k1 + 1, so the first mention matters most, and norm grows with passage length so a long passage does not win just by containing more words. Hybrid search combines two ranked lists. RRF ignores raw scores and gives each passage 1 / (60 + rank) from each list: this works because BM25 scores (0 to 20+) and cosine similarities (-1 to 1) are on different scales, while ranks are always comparable, so there is nothing to tune. Linear fusion rescales both score lists to [0, 1] and takes a weighted average; it can be better when tuned but the weight is data dependent, which the alpha sweep showed. The key finding to explain: fusion helps only when the two retrievers make different mistakes. Hashing and BM25 are both word matchers, so fusing them did not beat BM25 alone at top 5; BM25 won because its idf weighting picks out the rare words a paraphrase keeps. The interesting pairing, a neural embedder (meaning) plus BM25 (exact rare words), is set up and one command away.

**Next up**
Step 6.1: Build the fine-tuning dataset from the eval-set audio (train/val split, no leakage).

---

## 2026-11-17 · Step 5.4: Retrieval eval (labeled questions, recall@k and MRR)

**What I did**
- Added `src/notetaker/retrieval_eval.py` and a new command, `notetaker eval-retrieval`. It runs every question in a labeled set through search and scores how high the passage containing the answer comes up: recall@1/3/5/10, MRR, mean query latency, and the same scores broken down by question tag
- Answers are labeled as time spans (`{"lecture_id": "la-eigen", "start": 41.4, "end": 70.2}`), not passage ids. A retrieved passage counts if it is from that lecture and its time range overlaps the span, so the same labels work for any passage size. Touching at a single point does not count
- Every report includes a "chance" row: the exact expected score of a random ordering, from the formula 1 - C(N-r, k) / C(N, k) for recall and a similar sum for MRR. Tests check both against brute force over every permutation
- Labels are checked before scoring: a lecture id that is not in the index, or a span that no passage overlaps, is an error that names the question, instead of a silent 0 that looks like a bad model
- Two modes: `--index index/` scores an existing index, or (default) the command builds indexes in memory from the transcripts the question file points at, once per `--embedder` and `--max-words` value, so models and passage sizes are compared in one table. `-o reports/retrieval.md` writes a Markdown report plus a JSON file with every question's top hits; `--show-misses` lists the questions that were not found
- Added a committed demo set in `eval/retrieval/`: four short original lectures (eigenvalues, peak finding, probability axioms, gradient descent) and 26 questions tagged `lexical`, `paraphrase` or `multi` (answer spread over several lectures). It is generated by `scripts/build_retrieval_demo.py`, where labels are written as sentence numbers and converted to seconds; a test fails if the committed files drift from the script
- First numbers in `reports/retrieval.md` with the model-free `hashing-512` embedder: recall@5 = 0.84 and MRR = 0.72 at 120-word passages, against chance 0.35 and 0.22. Lexical questions are found 98% of the time in the top 5, paraphrases only 69%. Smaller 60-word passages are worse on every metric here (recall@5 = 0.67)
- 40 new tests in `tests/test_retrieval_eval.py`, all offline: overlap edge cases, per-question metrics including multi-span recall, the chance formulas, question file validation, label checks, report output, the demo set and the CLI. `make check` passes (845 tests, lint clean)
- README: new "Measuring retrieval" section
- Honest note: the MiniLM row is still missing because this sandbox cannot download models. Run the command at the top of `reports/retrieval.md` locally to add it

**How it works**
A retrieval eval separates "did search find the right passage?" from "did the LLM write a good answer?". If the answer is not in the 5 passages `ask` shows the model, no model can get it right, so recall@5 is a ceiling on answer quality. recall@k asks a yes/no question per query (was the answer in the top k?) and averages; for a question whose answer lives in several places it is the fraction of those places reached. MRR adds position: it averages 1/rank of the first correct passage, so rank 1 scores 1.0 and rank 4 scores 0.25, which rewards putting the answer at the very top, something recall@5 cannot see. Labeling by time span instead of passage id is the key design choice, because chunk size is one of the main things you want to tune, and re-chunking renumbers every passage. The chance row answers "is 0.84 good?": random ordering would get 0.35 here. The per-tag split is the interesting result: word matching is nearly perfect when the question reuses the lecture's words and weak on paraphrases, which is exactly the gap neural embeddings and hybrid search are supposed to close, and now there is a number to prove whether they do. With 26 questions one question is worth about 0.04, so smaller differences should be read as ties.

**Next up**
Step 5.5: Hybrid search (BM25 + vectors) and compare against the 5.4 baseline.

---

## 2026-11-16 · Step 5.3: Ask command (answers with citations to lecture + timestamp)

**What I did**
- Added `src/notetaker/ask.py` and a new command, `notetaker ask "QUESTION" --index index/`. It retrieves the top passages from the Step 5.2 index, numbers them `[1]..[k]`, and asks the configured free LLM (Ollama, Groq or Hugging Face) to answer in JSON using only those passages, citing each sentence by number
- Citations are checked in code, not trusted: `resolve_citations` accepts `[n]` only if passage n was really retrieved, renumbers citations in order of first use (`[4] ... [1]` becomes `[1] ... [2]`), splits groups like `[3, 1]` into `[1][2]`, leaves maths like the interval `[0, 1]` alone, and reports invented ones like `[9]` as a warning. The lecture title, timestamp and similarity of each source come from the index metadata, never from the model
- Repair loop like the notes step: broken JSON, or an answer that claims to be answerable but cites nothing, is sent back to the model with the reason (`--max-repairs`, default 1). An uncited answer is kept with a warning if repairs run out; broken JSON every time is an error
- Two ways to say "not covered": `--min-score` refuses before any LLM call when the best passage is not similar enough (no tokens spent), and the model can return `"answerable": false`
- Options: `-k/--top-k`, `-l/--lecture` (repeatable filter, unknown ids are an error that lists the indexed ones), `--no-llm` (offline extractive mode: the best passage verbatim, cited), `--json` (stdout is pure JSON, status lines go to stderr so it pipes cleanly), `-o answer.md|answer.json`, and `--record-llm` / `--replay-llm` cassettes as in `agent`
- The `Answer` record keeps the cited passages and also every retrieved passage with its rank and score, plus mode, model, LLM calls and latency. Step 5.4 (retrieval eval) will use exactly this
- 38 new tests in `tests/test_ask.py`, all offline (hashing embedder + `FakeLLMClient`): renumbering, invented and maths brackets, every repair path, refusals, min-score skipping the LLM, extractive mode, lecture filter, Markdown/JSON output and the CLI including a record-then-replay round trip. `make check` passes (805 tests, lint clean)
- README: the search section now shows `ask` with example output

**How it works**
This is the generation half of RAG. A small free model has never heard these lectures, so instead of asking it cold we first search the index for the passages most similar to the question and paste them into the prompt as numbered sources. The model's job shrinks from "know the answer" to "read five short passages and summarise what they say", which small models do well. The key design choice is citing by number instead of asking the model for lecture names and times: a small integer is easy for a model to copy and easy for code to verify, and the real title and timestamp are then looked up from the passage's stored metadata. So the model can still cite the wrong passage (a judgement error a reader can spot by clicking through), but it can never produce a timestamp that does not exist. The `min_score` threshold is a cheap guard on the retrieval side: if even the best passage is far from the question in embedding space, the lectures probably never covered it and the honest answer is "not found".

**Next up**
Step 5.4: Retrieval eval: small labeled question set, recall@k and MRR.

---

## 2026-11-15 · Step 5.2: Ingest command (index every transcript in a folder)

**What I did**
- Added `src/notetaker/ingest.py` and a new command, `notetaker ingest FOLDER --index index/`. It finds every `transcript.json` under a folder at any depth (or any glob with `--pattern`), splits each into time-stamped passages, embeds them and saves one FAISS index using the Step 5.1 `VectorStore`
- Ingest is incremental. A new file `index/ingest.json` records, for each lecture, its source file, a SHA-256 hash of the file, its title and its passage count, plus the embedding model and passage settings. On a re-run each lecture is one of: `added` (new), `updated` (hash, title or passage settings changed), `unchanged` (skipped, nothing embedded), `missing` (indexed but its transcript is gone, kept by default) or `removed` (with `--prune`). A run where nothing changed writes nothing
- Lecture ids come from the folder name (`outputs/la-05/transcript.json` is `la-05`). If two folders share a name, both fall back to their relative path (`fall-la-05`, `spring-la-05`) so nothing is silently overwritten
- Options: `--embedder` (a sentence-transformers model or `hashing-512`), `--titles titles.json` (lecture id to title, used in citations), `--max-words` / `--max-seconds` (passage size), `--rebuild`, `--prune`, `--dry-run` (counts passages without embedding or saving)
- Safety rails: an existing index keeps the model it was built with, and asking for another is an error that points at `--rebuild`. A transcript that cannot be read is reported as `failed` and the rest are still indexed (exit code 1 so scripts notice); if it was a broken update to an already-indexed lecture, the old version stays searchable. A lost or corrupt `ingest.json` just means one full re-embed
- 33 new tests in `tests/test_ingest.py`, all offline with the hashing embedder. A counting embedder checks that unchanged lectures are really not re-embedded, not just labelled that way. Also covered: id collisions, title and settings changes, prune, failed files, dry run, model mismatch, lost state and the CLI. `make check` passes (767 tests, lint clean)
- README: the search section now leads with the `ingest` command

**How it works**
Embedding is the expensive step, so the goal is to only embed what changed. The trick is a content hash: SHA-256 turns a file of any size into a 64-character fingerprint where identical bytes always give the same fingerprint and any edit, even one character, gives a completely different one. Storing each transcript's fingerprint in `ingest.json` turns "did this lecture change since last time?" into a string comparison, which is more reliable than file modification times (those change on copy or `git checkout` even when the content did not). Changed lectures are re-indexed with the store's replace behaviour, which deletes the old passages before adding the new ones, so the index never holds two versions of a lecture. Anything that changes the passages themselves, like a new title (which is baked into citations) or new passage sizes, also counts as a change. The design is the same idea `make` and build caches use: remember a fingerprint of each input, and only redo the work whose inputs moved.

**Next up**
Step 5.3: Ask command: answer questions with citations to lecture + timestamp.

---

## 2026-11-14 · Step 5.1: Embeddings + FAISS vector store with lecture and timestamp metadata

**What I did**
- Added `src/notetaker/embeddings.py` with one small interface, `Embedder` (a `name`, a dimension `dim`, `embed(texts)` and `embed_query(text)`, always returning unit-length float32 vectors), and two implementations:
  - `SentenceTransformerEmbedder`: the real model, `sentence-transformers/all-MiniLM-L6-v2` by default (free, Apache 2.0, 384 dimensions, runs locally on CPU). It loads lazily on first use, supports query/passage prefixes for models like E5, and handles both the old and new name of the library's "embedding dimension" method
  - `HashingEmbedder`: a model-free bag-of-words embedder using the hashing trick (signed feature hashing, sublinear term frequency, half-weight bigrams, BLAKE2b so vectors are identical across runs and machines). Tests and CI use it, and it will be the lexical baseline in the retrieval eval (Step 5.4)
  - `make_embedder(name)` rebuilds either one from its name, which is how a saved index recreates its model
- Added `src/notetaker/vectorstore.py`:
  - `split_passages` groups transcript segments into overlapping windows (at most 120 words or 90 seconds, one segment of overlap), each a `Passage` with lecture id, title, source file, start/end seconds, segment ids and a `citation()` like `18.06 Lecture 21 [00:12:41]`
  - `VectorStore` keeps passages next to a FAISS `IndexFlatIP` (exact inner-product search). It supports `add_transcript` (re-indexing a lecture replaces it instead of duplicating it), `remove_lecture`, `search(query, k, lecture_ids=...)` and `save`/`load`
  - On disk an index is a folder: `index.faiss`, `passages.jsonl` (row i of the index is line i) and `manifest.json` (embedding model, dimension, count, lectures, format version). Loading checks all of these and refuses a different embedding model, a dimension mismatch, a truncated file or an old format with a clear error
- Dependencies: `faiss-cpu` is now a core dependency (small CPU wheel, so the store is tested in CI). `sentence-transformers` is a new optional extra, `pip install -e ".[rag]"`, because it pulls in PyTorch. `index/` and `*.faiss` are gitignored
- 44 new tests in `tests/test_embeddings.py` and `tests/test_vectorstore.py`, all offline: passage windowing (word limit, time limit, overlap, oversized segments, empty segments), search ranking, FAISS scores checked against a brute-force NumPy dot product, lecture filters, replace and remove keeping rows aligned, save/load round trips and every load error. The sentence-transformers wrapper is tested with a fake model; one `slow` test loads the real MiniLM and is skipped in CI. `make check` passes (734 tests, lint clean)
- Honest note: this sandbox cannot reach Hugging Face, so the real MiniLM model was not run here. Run `pip install -e ".[rag]" && pytest -m slow tests/test_embeddings.py` locally to check it
- README has a short "Search across lectures" section with a working Python example (tested on the fixture lecture with the hashing embedder)

**How it works**
Search starts by turning text into geometry. An embedding model maps a piece of text to a point in 384-dimensional space, trained so that sentences with similar meaning land close together even when they share no words. Every vector is scaled to length 1, so the cosine of the angle between two vectors is just their dot product, and "most similar passage" means "largest dot product with the query vector". FAISS does that search: its flat index stores every vector and computes all the dot products exactly, which takes well under a millisecond for a semester of lectures, so no approximate index is needed yet. The unit of search is a passage of about 45 seconds of speech rather than a whole lecture (too blurry, and no timestamp) or a single sentence (too little context); passages overlap by one sentence so an idea cut at a boundary is still whole somewhere. Each passage carries its lecture and start time, so any result can be cited and jumped to. Finally, vectors from two different models live in unrelated spaces, so the saved index records which model built it and refuses to be queried with another. The hashing embedder exists so all of this is testable without downloading a model: it hashes each word to a coordinate, which only rewards shared words, and that limitation makes it a useful baseline for showing what the neural model adds.

**Next up**
Step 5.2: Ingest command: index all transcripts in a folder.

---

## 2026-11-13 · Step 4.4: Agent tests with recorded fixtures (no live LLM calls in CI)

**What I did**
- Added `src/notetaker/cassette.py`, a record/replay layer for LLM calls. `RecordingClient` wraps any real client, passes requests through unchanged and saves every (request, reply) pair to a JSON "cassette". `ReplayClient` answers requests from that file with no network, no key and no model
- Each request is matched by a SHA-256 fingerprint of its messages, JSON mode and token limit (not the model name, so a Groq recording replays on an Ollama machine). Identical repeated requests replay in recorded order. If a prompt changes, replay stops with a `CassetteMiss` that names the closest recording and prints where the text first differs. Hand-edited prompts in the file are detected; hand-edited replies are allowed, for testing edge cases
- New `notetaker agent` flags: `--record-llm CASSETTE` and `--replay-llm CASSETTE` (mutually exclusive). Replay needs no `.env`, so anyone who clones the repo can run the full agent offline (README has the one-line demo). A recording is saved even if the run crashes halfway, and replay warns if recorded calls were never used
- Added a fixture set in `tests/fixtures/agent/`: a 3.5 minute eigenvalues lecture with a problem set, a reading, a midterm and a "due to Cauchy" false alarm; `options.json` (small chunks so map-reduce runs); the 11-call `cassette.json`; and `expected/`, the 14 files the run must produce
- `tests/test_agent_fixtures.py` (15 tests) replays the cassette through the real pipeline and compares every output byte for byte with `expected/`, then checks the important behaviour directly: the repair loop fired, map-reduce merged 4 sections into 2 topics, deadlines resolved to the right dates, the false alarm was rejected, the duplicate task merged, and `tasks.ics` parses with the `icalendar` library. It also covers stale cassettes, broken files and a CLI record-then-replay round trip. Refresh golden files with `UPDATE_GOLDEN=1 pytest tests/test_agent_fixtures.py`
- `tests/conftest.py` now has an autouse guard that replaces the one function that sends HTTP requests to LLM APIs with one that fails the test. "CI never calls a live LLM" is now enforced, not just promised
- `scripts/record_agent_fixture.py` and `make record-fixtures` re-record the cassette, from a real free model (`--provider ollama|groq|huggingface`) or offline from hand-written stand-in replies (`--scripted`)
- Honest note: this sandbox could not reach Ollama or Hugging Face to download a model, so the committed cassette is seeded from `scripted_replies.json` and says so in its `provider` and `note` fields. One stand-in reply imitates a real small-model habit (prose before the JSON) to cover the repair path. Re-recording with Ollama is a one-liner, documented in `tests/fixtures/agent/README.md`
- Added `.gitattributes` so git never rewrites the CRLF line endings that `tasks.ics` needs. 32 new tests, `make check` passes (691 tests, lint clean)

**How it works**
Testing code that calls an LLM has a tension: real calls are slow, need a key, burn free-tier quota and give a different answer every run, while hand-written fakes only contain the tidy JSON I imagined. Record/replay sits in between, the same idea as the VCR library in Ruby or vcrpy in Python. You run the pipeline once against a real model with a recorder in the middle that writes down every question and answer, then tests replay those answers forever. The lookup key is a hash of the request: hashing turns any text into a short fixed-length fingerprint where equal inputs give equal outputs and any change gives a different output, which is exactly what you want for "is this the same prompt as before?". That means editing a prompt automatically breaks replay with a clear message, so stale test data can never silently pass. On top of the cassette sit golden-file tests (also called snapshot tests): the expected outputs are committed, and any change in behaviour shows up as a readable `git diff` to approve or reject. Two sources of run-to-run noise had to be removed first, the timings in `pipeline.json` and the DTSTAMP "file written at" field that the iCalendar spec requires. The fixture also surfaced a real quirk worth fixing later: a task's evidence sentence is the flagged sentence of the excerpt the model cites, so the reading task currently quotes the problem set sentence next to it.

**Next up**
Step 5.1: Embeddings with sentence-transformers, store in FAISS/Chroma with lecture + timestamp metadata.

---

## 2026-11-12 · Step 4.3: To-do export (JSON + .ics calendar file)

**What I did**
- Added `src/notetaker/todo.py`, which turns the tasks stage's `tasks.json` into two files other software can use: `todo.json` (a flat to-do list) and `tasks.ics` (an iCalendar file that imports into Google Calendar, Apple Calendar, Outlook and Thunderbird)
- `todo.json` has one item per task with a single `due` field (`"2026-11-13T17:00"`, `"2026-11-13"` or `null`), an `all_day` flag, the ambiguity flag, the lecturer's own words, where in the lecture it was said (`said_at`, `mentions`), the evidence sentence and a `done: false` field for a to-do app to flip. It has no "generated at" timestamp, so re-running gives byte-identical files
- `tasks.ics` is written by hand (no new runtime dependency) and follows RFC 5545: CRLF line endings, lines folded at 75 bytes without splitting UTF-8 characters, and escaping of commas, semicolons, backslashes and newlines in text
- Timed deadlines become 30 minute events starting at the deadline, date-only ones become all-day events (end date exclusive), and each gets a reminder one day before. Undated tasks stay in `todo.json` only. Ambiguous dates get `(?)` in the title and a note in the description, which also holds the details, the lecturer's words, the timestamp, the quote and the date rule
- Every event has a UID built from a hash of the course title, task title and kind (not the date), so importing a corrected file moves the event instead of duplicating it
- `notetaker tasks` and `notetaker agent` now write both files automatically. New command `notetaker todo tasks.json` re-exports with options: `--vtodo` (calendar to-dos for task apps instead of events), `--event-minutes`, `--reminder-minutes`, `--no-reminder`
- Added `icalendar` as a dev-only dependency: the tests parse our output with this independent library to prove real software reads it. 15 new tests in `tests/test_todo.py` plus checks in the existing tasks and agent tests, all offline. `make check` passes (659 tests, lint clean)

**How it works**
The tasks stage already knows *what* is due and *when*; this step is about getting that into the places a student actually looks. iCalendar is a plain-text format from 1998 that every calendar app still speaks: a `BEGIN:VCALENDAR` block holding `BEGIN:VEVENT` blocks, each a list of `NAME:value` lines such as `DTSTART:20261113T170000`. The fiddly parts are the rules around those lines: a line may be at most 75 bytes, so longer ones are cut and continued on a line starting with a space, and the cut must count bytes, not characters, because an accented letter takes two bytes in UTF-8. Text values escape commas and semicolons because those are separators in the format. The most interesting design choice is the UID: it is a hash (a fixed-length fingerprint) of the course and task title, deliberately leaving out the date, so if a deadline gets corrected and the file is imported again, the calendar recognises the same event and moves it. Times are written as "floating" local time with no time zone, which matches how a lecturer means "5pm". Rather than trusting my own reading of the spec, the tests feed the output to the separate `icalendar` library and check it parses back to the same dates, durations and alarms.

**Next up**
Step 4.4: Agent tests with recorded fixtures (no live LLM calls in CI).

---

## 2026-11-11 · Step 4.2: Deadline/assignment extraction with date resolution

**What I did**
- Added `src/notetaker/dates.py`: a deterministic resolver that turns a spoken deadline phrase into a calendar date relative to the lecture date. It handles weekdays ("Friday", "this Wednesday", "next Friday"), "today/tonight/tomorrow", "in 3 days" / "in two weeks", "end of the week/month", month and day in many spellings ("November 20th", "Nov. 20", "the twentieth of November"), ISO dates, US numeric dates ("12/1"), "the 15th", "next class" (with the course's meeting days) and clock times ("5pm", "11:59 pm", "noon", "midnight" = 23:59). Every result records the rule that fired and an `ambiguous` flag
- Conventions are written down in the module docstring, for example: a bare weekday is the next one strictly after the lecture day, "next Friday" is the Friday of the following week (flagged ambiguous), a month and day already past rolls into next year
- Extended `src/notetaker/tasks.py` with the LLM half: keyword candidates go to the LLM in numbered batches of 8 (with context and timestamps), and it returns tasks with title, kind (homework, exam, reading, project, other), details and the deadline words copied verbatim. Replies are validated with pydantic, with lenient fixes for small models ("Midterm" -> exam, `candidate`/`id` instead of `excerpt`, bare lists), plus the usual repair loop
- Grounding check: the copied deadline phrase must really occur in the excerpt (compared word by word, ignoring case and punctuation). If the model invented it, the keyword scan's own time words are used and the date rule says so
- Fail-soft: if a batch never gives valid JSON or the API errors, those candidates go through a rule-based fallback instead of being lost, and a warning is recorded. `use_llm=False` runs the fallback for everything, fully offline
- Repeated mentions ("again, read chapter 4 by Tuesday") merge into one task with all mention times; a later mention can fill in a missing date. Tasks are sorted by due date, undated ones last. Candidates the LLM judged false alarms are listed as rejected
- `tasks.md` is now a checkbox to-do list ("- [ ] **Problem set 3** (homework), due **Fri 2026-11-13 17:00** [00:00:12]"), with `(?)` on ambiguous dates, followed by the candidate sentences
- New CLI command `notetaker tasks` (`--lecture-date YYYY-MM-DD|today`, `--class-days mon wed`, `--no-llm`, `--batch-size`, `-p`, `-m`, `--max-repairs`). The agent's tasks node now uses the LLM too, with new `--lecture-date`, `--class-days` and `--no-task-llm` options
- 58 new tests (`tests/test_dates.py` and more in `tests/test_tasks.py` and `tests/test_agent.py`), all offline with fake clients. `make check` passes (644 tests, lint clean)

**How it works**
The design splits the problem by what each tool is good at. An LLM is good at reading: it can tell that "problem set 3 is due Friday" is homework while "this theorem is due to Gauss" is not, which a regex cannot. But LLMs are bad at calendar arithmetic: ask one "what date is next Friday after 11 November 2026?" and it may guess the weekday wrong or give a different answer each run. So the model only copies the deadline words, and plain code turns them into a date. The core trick for weekdays is modular arithmetic on a 7-day clock: days ahead = (target weekday - today's weekday) mod 7, so Wednesday (2) to Friday (4) is 2 days and Friday (4) to Monday (0) is (0 - 4) mod 7 = 3. Because the phrase is checked against the transcript and every date carries the rule that produced it, a student can always see why a deadline landed where it did, and ambiguous phrases like "next Friday" are flagged instead of silently guessed. This mirrors a common pattern in production LLM systems: let the model do the fuzzy language part, and keep anything with a single right answer (dates, maths, lookups) in deterministic code that can be unit tested.

**Next up**
Step 4.3: To-do export (JSON + .ics calendar file).

---

## 2026-11-10 · Step 4.1: LangGraph agent skeleton (transcript -> notes -> tasks as a graph)

**What I did**
- Added `src/notetaker/agent.py`: the whole pipeline as a LangGraph `StateGraph`: `check_transcript -> notes -> concepts -> flashcards -> quiz -> tasks`. One shared state (a `TypedDict`) holds the transcript and every artifact; each node returns only the keys it changed
- `check_transcript` plus a conditional edge stops the run at END before any LLM call when the transcript is empty
- Later stages read earlier results from the state: flashcards and quiz automatically get the glossary from the concepts stage, so no `--concepts concepts.json` passing by hand
- Fail-soft nodes: every stage is wrapped once (timing, LLM-call count, error capture). A stage that raises a known error (`LLMError`, bad JSON after repairs, ...) is logged in `errors` and the remaining stages still run; unknown exceptions still crash, because those are bugs
- `log` and `errors` use LangGraph reducers (`Annotated[list, operator.add]`), so each node appends a record instead of overwriting the list
- `PipelineOptions` validates and orders `--steps`; only the chosen nodes are added to the graph, so `--steps tasks` runs with no LLM client at all
- Added `src/notetaker/tasks.py`, the first half of deadline extraction: a keyword scan (`due`, `homework`, `problem set`/`pset`, `midterm`, `submit`, `read chapter ...`) over timestamped sentences, plus time phrases (`Friday`, `5pm`, `next week`). Each candidate has a score, its context sentences and a timestamp, written to `tasks.json` + `tasks.md`
- New CLI command `notetaker agent` (`-o`, `--title`, `--steps`, `-p`, `-m`, `--chunk-words`, `--max-repairs`, `--no-reduce`, `--seed`, `--graph`). It writes each stage's usual files plus `pipeline.json` (per-stage status, seconds, LLM calls, errors) and exits 1 if any stage failed. `--graph` prints the graph as Mermaid, generated by LangGraph itself
- Added `langgraph>=1.0` (MIT, runs locally, no account) to the dependencies, a README section with the pipeline diagram, and 20 new tests in `tests/test_agent.py` and `tests/test_tasks.py`, all offline. The agent tests use a routing fake client that answers by which stage is asking (recognized from the system prompt), so they do not depend on call order. `make check` passes (586 tests, lint clean)

**How it works**
An LLM application is a sequence of steps that pass data along, and LangGraph makes that structure explicit: a graph whose nodes are functions and whose edges say what runs next, with one state object flowing through it. Each node is a pure-ish function from state to a partial update, which is like writing the pipeline as a composition of functions f5(f4(f3(f2(f1(x))))), except that every intermediate result stays available in the state, so the quiz node can use both the transcript and the glossary. Edges can be conditional: a small router function looks at the state and picks the next node, which is how the run stops early on an empty transcript and, later, how loops like "faithfulness too low, regenerate" will work. I kept the stages sequential on purpose: free tiers allow about 30 requests a minute and a local Ollama model answers one request at a time, so parallel branches would only cause rate-limit retries. For tasks I used a "retrieve, then read" design: a regex scan finds the few sentences that mention homework or exams in milliseconds, with word boundaries so "residue" does not match "due" and "test set" in an ML lecture is not an exam. Step 4.2 will send only those candidates, with context, to the LLM, which is cheaper and more accurate than asking it to read a 90-minute transcript.

**Next up**
Step 4.2: Deadline/assignment extraction ("homework due Friday") with date resolution.

---

## 2026-11-09 · Step 3.7: Notes quality eval (faithfulness, LLM-as-judge)

**What I did**
- Added `src/notetaker/faithfulness.py`: reads any Phase 3 output (notes, concepts, flashcards or quiz, detected from its top-level key), splits it into claims (overview, summaries, key points, takeaways, "term: definition", "question Answer: key"), and checks each claim against the transcript
- Evidence retrieval: transcript paragraphs are ranked per claim by IDF-weighted content-word overlap (top 3 by default, ties go to the paragraph nearest the claim's timestamp), plus the paragraph playing at the claim's own timestamp. A batch's evidence is merged round robin by rank under a 1,500-word budget
- Judge: claims go to the configured free LLM in batches of 6 at temperature 0, with four verdicts (`supported`, `partial`, `unsupported`, `contradicted`), an exact quote and a reason. Replies are validated with pydantic (every statement number exactly once, common spellings like "Partially Supported" or `id`/`label` keys accepted) and go through the usual repair loop. A batch that never gives valid JSON is marked `unjudged` instead of crashing the whole eval
- Quote verification in code: `difflib.SequenceMatcher` aligns quote and paragraph word by word; at least 80% of the quote must match inside a stretch at most 1.5x its length. A "supported" verdict with a missing or unfound quote counts only half in the strict score
- Metrics: faithfulness ((supported + 0.5 partial) / judged), strict faithfulness, hallucination rate, quote-verified rate, per-claim-kind scores, and agreement plus Cohen's kappa between the judge and a lexical baseline
- `--lexical-only`: verdicts from word overlap alone (>= 0.8 supported, >= 0.5 partial), free and offline. `--max-claims N` takes a systematic sample spread over the whole lecture, for free-tier limits
- Self-preference guard: the CLI and the report warn when the judge is the same provider and model that generated the file
- Output `faithfulness_<kind>.json` + `.md` (metric tables, then "claims to review" with timestamps, judge reason, quote and evidence times), re-validated by `load_report`, JSON Schema in `schemas/faithfulness.schema.json` with a drift test
- New CLI command `notetaker faithfulness` (`-t`, `-o`, `--lexical-only`, `--max-claims`, `--batch-size`, `--top-k`, `-p`, `-m`, `--max-repairs`, `--schema`) and a README section
- 37 new tests in `tests/test_faithfulness.py`, all offline with `FakeLLMClient`. `make check` passes (566 tests, lint clean)

**How it works**
Faithfulness means "every statement in the notes is backed by the lecture", which is different from "true": a correct fact the lecturer never said is still a hallucination for study notes. Rating a whole document 1 to 10 is vague and unrepeatable, so I break the output into atomic claims and ask a narrow question per claim: is this backed by these excerpts? The whole transcript is too long for a free model, so I first retrieve the few paragraphs most likely to hold the evidence, weighting shared words by IDF, log((N+1)/(df+1)) + 1, so a rare word like "eigenvector" counts more than "matrix" said in every paragraph (the core of BM25). The judge must quote its evidence, and code checks the quote really exists, because judges sometimes claim support they cannot show. LLM judges have known biases: they favour their own writing (so use a different, bigger free model, like Llama 3.3 70B on Groq, and the tool warns otherwise), and they are random (so temperature 0). Finally, I compare the judge to a dumb word-overlap baseline using Cohen's kappa, (p_o - p_e) / (1 - p_e), which is agreement corrected for the agreement two raters would reach by chance. High kappa means the expensive judge adds little; low kappa points at exactly the interesting cases, like paraphrases the baseline misses or negations ("not invertible") it cannot see.

**Next up**
Step 4.1: LangGraph agent skeleton: transcript -> notes -> tasks pipeline as a graph.

---

## 2026-11-08 · Step 3.6: Quiz generation (multiple choice with distractors)

**What I did**
- Added `src/notetaker/quiz.py`: one LLM call per transcript chunk asks for up to 4 multiple-choice questions as JSON, each with the correct answer, 3 distractors and a one-sentence explanation as separate fields
- Replies are validated with pydantic (`QuestionSchema`): at least 2 distractors (extras are cut to 3), questions at most 50 words, options at most 30, all options different after normalization (so "Gradient." and "the gradients" count as the same option), and no "all/none of the above" options. Invalid replies go through the usual repair loop, and common small-model variants (bare list, `answer`/`wrong_answers`/`stem` keys) are accepted
- Grounding check reused from flashcards: at least half of the correct answer's content words must occur in the chunk, otherwise the question is dropped and listed in `dropped_ungrounded`
- Options are shuffled in code with a seeded random generator (`--seed`, per-question seed from a CRC32 checksum of the question), so the same input always gives the same quiz but the answer is spread evenly over A to D
- `--concepts concepts.json` adds "Which term matches this definition?" questions with no LLM call: the term is masked out of its own definition, and the distractors are the 3 glossary terms first mentioned closest in time to it
- Two quality signals on the `Quiz` model: `answer_positions()` (how often the key is at each letter) and `longest_option_rate()` (share of questions where the key is strictly the longest option), printed by the CLI
- Output `quiz.json` + `quiz.md` (questions first, answer key with explanations and timestamps at the end), re-validated by `load_quiz`, with its JSON Schema in `schemas/quiz.schema.json` and a drift test
- New CLI command `notetaker quiz` (`-o`, `--title`, `--concepts`, `--concepts-only`, `--max-questions`, `--seed`, `-p`, `-m`, `--chunk-words`, `--max-repairs`, `--schema`) and a README section
- 38 new tests in `tests/test_quiz.py`, all offline with `FakeLLMClient`. `make check` passes (529 tests, lint clean)

**How it works**
A multiple-choice item has a stem (the question), a key (the right answer) and distractors (plausible wrong answers). I ask the model for the key and the distractors separately instead of a list of options plus an index, for two reasons: small models often get the index wrong, and LLMs have a known position bias, putting the right answer first far more than a quarter of the time. So the code assembles and shuffles the options itself. The shuffle uses a seeded random generator so results are reproducible; the seed mixes the global seed with a CRC32 checksum of the question, because Python's built-in `hash()` of a string changes every time Python starts. A test checks that over 400 questions the key lands on each of the 4 positions roughly 100 times. For the glossary questions, good distractors come for free: other terms from the same lecture are real concepts the student heard, and terms introduced close together in time tend to be related, which makes them harder to tell apart. Finally, I measure a classic test-writing flaw: the correct option is often the longest, since writers add qualifiers to make it fully true. With 4 options a fair quiz has the key as the longest option about 25% of the time, so a much higher rate is a sign the prompt needs better distractors. Whether the questions are faithful to the lecture is checked properly by the LLM-as-judge eval in the next step.

**Next up**
Step 3.7: Notes quality eval: faithfulness check against transcript (LLM-as-judge with a free model).

---

## 2026-11-07 · Step 3.5: Flashcard generation (Q/A pairs), exportable to Anki CSV

**What I did**
- Added `src/notetaker/flashcards.py`: one LLM call per transcript chunk asks for up to 6 question/answer cards as JSON, validated with a pydantic schema (`CardSchema`: non-empty fields, questions at most 40 words, answers at most 60). Common small-model variants are accepted (a bare list, `"flashcards"` instead of `"cards"`, `Q`/`A` or `front`/`back` keys) and invalid replies go through the same repair loop as notes and concepts
- Grounding check: at least half of the answer's distinct content words (stopwords removed, plurals folded) must occur in the chunk the model read. Cards that fail are dropped and listed in `dropped_ungrounded`
- Timestamps come from the transcript: each card gets the start of the chunk paragraph that shares the most content words with it
- `--concepts concepts.json` turns every glossary entry from Step 3.4 into a "What is X?" card with no LLM call, and `--concepts-only` builds a whole deck that way for free
- De-duplication: questions are compared on their content words with a word-level similarity ratio (threshold 0.9), so "What is an eigenvalue?" and "What is the eigenvalue?" collapse into one card, while "not" is kept as a content word so opposite questions stay apart. Concept cards win ties; the deck is sorted by lecture time
- Anki export: `flashcards.csv` has Front, Back and Tags columns, written with Python's `csv` module so commas, quotes and newlines are escaped correctly. Anki file headers (`#separator`, `#deck`, `#notetype`, `#tags column`) make the import zero-setup; `--plain-csv` drops them for older Anki. The back of each card ends with its timestamp, and tags are the deck name (made space-free) plus the card origin (`llm` or `concept`)
- Output is a pydantic model (`FlashcardDeck`) written as `flashcards.json` + `flashcards.md`, re-validated by `load_flashcards`, with its JSON Schema committed in `schemas/flashcards.schema.json` and a drift test
- New CLI command `notetaker flashcards` (`-o`, `--title`, `--deck`, `--concepts`, `--concepts-only`, `--max-cards`, `--plain-csv`, `-p`, `-m`, `--chunk-words`, `--max-repairs`, `--schema`) and a README section
- 35 new tests in `tests/test_flashcards.py`, all offline with `FakeLLMClient`. `make check` passes (491 tests, lint clean)

**How it works**
The model writes the questions and answers, and code checks everything it can. Checking that an answer is faithful properly needs another model (that is Step 3.7), but a cheap proxy catches the worst failures: vocabulary overlap. I strip the answer down to its content words and compute the share of them that appear in the transcript chunk, a set-overlap score between 0 and 1. If the lecturer never used most of those words, the answer probably came from the model's own knowledge, so the card is dropped. The same content-word sets solve two more problems. Finding the timestamp is a tiny retrieval task: score each paragraph by how many words it shares with the card and take the best one. Finding duplicates is a similarity task: compare the content words of two questions with a ratio of 2 x matching words / total words, which ignores filler like "an" versus "the". For the export, Anki is the standard free spaced-repetition app, and its importer reads plain CSV with a few optional header lines, so the file opens straight into the right deck with tags attached.

**Next up**
Step 3.6: Quiz generation (multiple choice with distractors).

---

## 2026-11-06 · Step 3.4: Key concepts + definitions extraction as JSON with schema validation

**What I did**
- Added `src/notetaker/concepts.py`: one LLM call per transcript chunk asks for the technical terms explained in it, each with a definition and optional aliases, as JSON
- Replies are validated with a pydantic schema (`ChunkConceptsSchema`): non-empty term and definition, a term of at most 8 words, aliases cleaned to a list. An empty list is allowed (a chunk of logistics has no concepts). A bare list or a flat `{"term": "definition"}` object is accepted too, and invalid replies go through the same one-shot repair loop as the notes
- Grounding check: a term (or one of its aliases) must occur in the chunk the model read, otherwise it is dropped and listed in `dropped_ungrounded`
- Merging: the same concept from several chunks becomes one entry, matched on any shared name after normalization (lowercase, punctuation removed, plurals folded), so "SVD" merges with "singular value decomposition (aliases: SVD)". The first wording wins; differently worded later definitions are kept in `other_definitions`, near copies are removed with `dedupe_points` from Step 3.3
- Timestamps come from the transcript, not the model: `mentions` lists the start of every paragraph that uses the term, and `first_mention` is the earliest
- The output file is also a pydantic model (`ConceptList`): `write_concepts` writes `concepts.json` + `concepts.md` (a glossary with timestamps), `load_concepts` re-validates the file on read, and its JSON Schema is committed in `schemas/concepts.schema.json` with a test that fails if the code and the schema file drift apart
- New CLI command `notetaker concepts transcript.json` (`-o`, `--title`, `-p`, `-m`, `--chunk-words`, `--max-repairs`) and `notetaker concepts --schema`
- 29 new tests in `tests/test_concepts.py`, all with `FakeLLMClient` (no live LLM calls). `make check` passes (456 tests, lint clean)

**How it works**
The model is used only for the part that needs language understanding: deciding which phrases are concepts and paraphrasing how the lecturer defines them. Anything that can be checked is checked in code. Schema validation guards the shape of the data twice: on the way in (is the model reply usable?) and on the way out (is this concepts.json file trustworthy for the flashcard and quiz steps?). Pydantic lets me declare the rules once and get both a validator and a standard JSON Schema from the same class. To catch hallucinated terms, each term is normalized into a tuple of words and searched for as a consecutive phrase in the chunk text, with a sliding window. The plural folding is deliberately crude (drop a final "s", "ies" to "y") because a full stemmer would also merge different words like "general" and "generate". The same normalized word tuples are used as keys to merge concepts across chunks and to find every paragraph that mentions a term, which gives an index from concept to timestamps for free. Whether the definitions are faithful is a harder question and is left to the LLM-as-judge eval in Step 3.7.

**Next up**
Step 3.5: Flashcard generation (Q/A pairs), exportable to Anki CSV.

---

## 2026-11-05 · Step 3.3: Map-reduce summarization for long lectures

**What I did**
- Added `src/notetaker/mapreduce.py`, the "reduce" half of map-reduce: it merges the per-chunk sections from Step 3.2 into the lecture's main topics and writes a 2 to 4 sentence overview plus 3 to 6 key takeaways
- The model sees the sections as a numbered list (`[3] (00:16:02) Heading: summary; point; point`) and answers with JSON that groups section ids into topics, each with a new heading and summary. Ids are checked in code: an unknown id or an id used twice triggers the repair loop; a forgotten id is attached to the topic of the section just before it, so every section lands in exactly one topic
- Facts are copied, not generated: a topic's timestamp is the earliest start of its sections and its key points are their key points, with near-duplicates removed by word-level similarity (`dedupe_points`, threshold 0.9)
- Hierarchical reduce: if the list is longer than the word budget (default 2,500 words), it is packed into consecutive batches, each batch is merged, and the shorter list is merged again (at most 3 levels, and it stops early if a level merges nothing). Only the final call asks for the overview
- `Notes` gained `overview`, `takeaways`, `detail_sections` (the per-chunk sections before merging, kept for the Step 3.7 faithfulness eval), `reduce_calls`, `reduce_levels` and `reduce_error`; `NoteSection` gained `sources`. Old `notes.json` files still load. `notes.md` now shows the overview at the top and the takeaways at the end
- If the reduce step fails (bad JSON after repairs, or an API error) the per-chunk notes are kept and the CLI prints a warning instead of failing
- `notetaker notes` now merges by default; new flags `--no-reduce` and `--reduce-words`
- 39 new tests in `tests/test_mapreduce.py` with fake clients, including one that answers any reduce prompt by pairing ids so the multi-level path is tested on 24 sections. `make check` passes (427 tests, lint clean)

**How it works**
Summarizing a long lecture in one call does not work with small free models, so it is split like a classic MapReduce job: "map" summarizes each chunk independently, "reduce" combines those partial results. The key design choice is what the reduce call is allowed to write. If the model rewrote all the notes, it could drop details or invent new ones, and every merge would be a new chance to hallucinate. Instead the model does only the part that needs language understanding (deciding which sections belong together and naming the topic) while code does the bookkeeping: timestamps, key points and coverage. That makes the output checkable: every final topic lists the `sources` it came from, and a test asserts that every map section appears in exactly one topic. Duplicate key points across neighbouring chunks are removed with a similarity ratio, 2 x matching words / total words, on lowercase words. Comparing words instead of characters matters, because "the determinant is zero" and "the determinant is nonzero" are nearly identical as strings but say opposite things. When the list is too long for one prompt, the merge runs as a tree: reduce batches, then reduce the results, so n sections need about log(n) levels instead of one oversized prompt.

**Next up**
Step 3.4: Key concepts + definitions extraction as JSON with schema validation.

---

## 2026-11-04 · Step 3.2: Prompted summarizer (transcript chunks to structured notes)

**What I did**
- Added `src/notetaker/notes.py`: chunks a transcript, asks the LLM for JSON notes per chunk, validates them and writes `notes.md` + `notes.json`
- `chunk_transcript()` packs the pause-based paragraphs from Step 1.3 into chunks of at most 1,200 words (about 7 to 9 minutes of speech), never cutting inside a paragraph
- Each chunk is sent as timestamped lines (`[00:12:41] ...`) with a prompt asking for 1 to 4 sections, each with a heading, a short summary, 2 to 6 key points and the start timestamp. The system prompt tells the model to use only what the lecturer said
- Replies are validated with pydantic schemas (`SectionSchema`, `ChunkNotesSchema`): non-empty heading, at least one key point, empty bullets dropped, a bare list or a markdown code fence accepted. If validation fails, the bad reply and the error go back to the model for one repair attempt (`--max-repairs`)
- Section timestamps are parsed and checked against the chunk's time range; a missing, malformed or out-of-range time falls back to the chunk start
- `Notes` records model, provider, number of chunks and LLM calls, token totals and latency, so cost per lecture can be compared later
- New CLI command `notetaker notes transcript.json` (`-o`, `--title`, `-p`, `-m`, `--chunk-words`, `--max-repairs`) with per-chunk progress lines
- Added `pydantic` as an explicit dependency (it was already installed via pydantic-settings). 41 new tests in `tests/test_notes.py`, all with `FakeLLMClient`, so CI makes no live LLM calls. `make check` passes (388 tests, lint clean)

**How it works**
A full lecture is around 10,000 words, too long for a small free model to summarize well in one go, so the transcript is cut into chunks that each fit comfortably in the context window. Chunking is greedy packing: add paragraphs until the next one would exceed the word budget, then start a new chunk. Cuts only happen at speaker pauses, so a sentence is never split. For each chunk the model must answer in JSON, not free text, because JSON can be checked: a pydantic schema declares the fields and types we expect and raises a precise error otherwise. Small models sometimes return broken JSON, so instead of failing we run a repair loop: show the model its own reply and the exact error, and ask for a corrected version. Timestamps are treated as untrusted model output: we parse them and accept them only if they fall inside the chunk the model actually saw, otherwise we use the chunk start. That guarantees every heading links to a real moment in the recording. This step is the "map" half of map-reduce: each chunk is summarized independently; Step 3.3 adds the "reduce" that merges them.

**Next up**
Step 3.3: Map-reduce summarization for long lectures.

---

## 2026-11-03 · Step 3.1: LLM client for Ollama, Groq and Hugging Face

**What I did**
- Added `src/notetaker/llm.py`: one `LLMClient` interface with three free providers. `OllamaClient` (local, `POST /api/chat`), and `GroqClient` / `HuggingFaceClient`, which share an `OpenAICompatibleClient` because both speak the OpenAI chat-completions format
- `chat(messages)` and the shortcut `complete(prompt, system=...)` return an `LLMResponse` with the text, model, provider, prompt and completion token counts, latency and number of attempts, so later steps can log cost and speed per lecture
- `json_mode=True` asks the provider for JSON only (Ollama `format: json`, OpenAI-style `response_format`), and `LLMResponse.json()` parses it, stripping a markdown code fence if the model adds one anyway. Steps 3.4 to 3.6 rely on this
- Retries with exponential backoff (1s, 2s, 4s, capped at 30s) for rate limits (429), timeouts and 5xx errors, using the server's `Retry-After` when sent. Errors that retrying cannot fix (400, 401, 404) fail at once with a hint, e.g. "run `ollama pull <model>`" or "is Ollama running?"
- `make_client()` builds the client from settings. New settings `NOTETAKER_LLM_TIMEOUT_SECONDS` and `NOTETAKER_LLM_MAX_RETRIES`; `NOTETAKER_LLM_MODEL` may now be empty, meaning each provider's free default (all Llama 3.1 8B Instruct)
- `FakeLLMClient` for tests: scripted replies, records every prompt sent
- New CLI command `notetaker llm "prompt"` (`--provider`, `--model`, `--system`, `--json`, `--max-tokens`) to check the LLM setup
- Standard library only (urllib), no new dependencies. 39 new tests in `tests/test_llm.py` using a fake transport, so CI makes no live LLM calls; one live Ollama test is marked slow and skips if Ollama is not running. `make check` passes (347 tests, lint clean)

**How it works**
Every free provider does the same job (messages in, text out) but with a different request format, so the code is split into a shared part and a provider part. The abstract base class `LLMClient` owns everything that is the same: the retry loop, timing, and turning failures into clear errors. Each provider subclass fills in only two small functions: how to build the HTTP request and how to read the reply. The summarizer will depend only on the interface, so swapping a local Llama for a hosted one is a config change. The actual HTTP call is a separate function (the "transport") passed into the client, which is dependency injection: in tests a fake transport returns canned replies in each provider's real format, so the tests check the exact request we send and the exact reply shape we parse without touching the network. Retries use exponential backoff: wait base * 2^(k-1) seconds before retry k, so short blips cost little while a rate-limited free tier is not hammered. Only errors that might go away are retried; a wrong key will still be wrong in 4 seconds.

**Next up**
Step 3.2: Prompted summarizer: transcript chunks to structured notes (headings, key points).

---

## 2026-10-31 · Step 2.5: Baseline report (model size vs WER vs speed)

**What I did**
- Added `src/notetaker/baseline.py`, which joins the three Phase 2 measurements (speed and RAM from `reports/benchmark/benchmark.json`, WER / CER from `reports/wer/*.json`, term recall from `reports/terms/*.json`) into one row per Whisper size
- Report names are matched with `model_key()`, so `whisper-small`, `Whisper Small` and `small` are the same model while `small-int8` or `small-raw` stay separate. Parameter counts come from the Whisper paper (tiny 39M, base 74M, small 244M, medium 769M, large 1550M, plus turbo and distil)
- The report marks the Pareto frontier, recommends the most accurate model within a real-time-factor budget (default RTF <= 0.5), shows what each size step buys (WER drop in points and relative, vs the compute ratio), lists WER per lecture, and adds caveats when models were not measured the same way (different lectures, different `--max-seconds`, different devices, missing reports)
- New CLI command `notetaker baseline` (`--wer`, `--terms`, `--benchmark`, `--rtf-budget`, `-o`) writing `reports/baseline.md` and `reports/baseline.json`. Only WER reports are required; missing term or benchmark data shows as n/a
- Committed `reports/baseline.md` as a placeholder with the exact command loop, since the sandbox cannot download lectures or Whisper weights. Running the loop locally overwrites it with real numbers
- Pure Python, no new dependencies. Added 38 tests in `tests/test_baseline.py` (hand-worked numbers, NaN handling, duplicate names, comparability checks, end-to-end CLI using the real report writers). `make check` passes (308 tests, lint clean)

**How it works**
Each model gives a point (WER, RTF): accuracy against speed, lower is better on both. A model is dominated if some other model is at least as good on both axes and strictly better on one; the points nobody dominates are the Pareto frontier, and only those are reasonable choices, because any other model has a free upgrade. To pick one point I fix a speed budget (constrained optimization: minimize WER subject to RTF <= budget), which matches the real requirement: notes should be ready well before the next lecture. The step-up table makes diminishing returns visible: going up a size might cut WER by 40% relative at 2x compute, the next step by 20% at 4x compute. A baseline is only useful if it is comparable, so the report checks that every model was scored on the same lectures with the same audio cut and timed on the same device, and says so loudly when not. Any NaN from an old benchmark file is turned into "missing" on load, because NaN silently breaks comparisons (NaN < x and NaN > x are both false).

**Next up**
Step 3.1: LLM client abstraction supporting Ollama (local) and Groq / HF free tier (hosted).

---

## 2026-10-30 · Step 2.4: Technical-term recall metric

**What I did**
- Added `eval/technical_terms.json`, a curated list of 60 technical terms grouped by subject (linear algebra, algorithms, AI and probability, matching the four eval lectures, plus general machine learning for later). Each term lists the spellings that count as the same term, e.g. eigenvalue / eigenvalues / eigen value / eigen values
- Added `src/notetaker/term_recall.py`: loads and validates the list, counts every term in the reference and in the transcript, and computes term recall (spoken terms that made it into the transcript) and term precision (transcribed terms that were really spoken), per lecture, pooled, and by subject, plus a list of the most-missed terms
- New CLI command `notetaker terms`, with the same two modes as `notetaker wer`: `notetaker terms REF HYP` for one pair, `notetaker terms --hyps outputs/eval/whisper-small` for every lecture, writing `reports/terms/<system>.json`, `<system>.md` and a `summary.md` comparison table. Supports `--max-seconds`, `--terms` (your own list), `--system` and `-o`
- Pure Python, no new dependencies. Added 31 tests in `tests/test_term_recall.py` (hand-worked numbers, overlap edge cases, report round trips, CLI) and a test that the committed term list loads. `make check` passes (270 tests, lint clean)
- Still no real numbers: the sandbox cannot download lectures or Whisper weights. Run the README loop locally, then `notetaker terms --hyps ...` next to `notetaker wer`

**How it works**
WER treats "the" and "eigenvalue" as equally important, but notes are useless if the jargon is wrong, so this metric only looks at a fixed vocabulary of technical terms. Both texts go through the same normalizer as WER (Step 2.2), then for each term t we count R_t, how often it was said in the reference, and H_t, how often it appears in the transcript. Hits are clipped, hits_t = min(R_t, H_t), the same trick BLEU uses, so writing "eigenvalue" 50 times cannot earn more hits than the 5 times it was said. Recall = sum of hits / sum of R_t; precision = sum of hits / sum of H_t, which catches a model inventing jargon. Like WER, lectures are pooled by summing counts before dividing. Counting is alignment-free (it does not care where in the lecture a term appears), which makes it robust to small timing shifts at chunk boundaries; the trade-off is that a miss in one place can be cancelled by a hallucination elsewhere, and precision exposes that. Matching uses an inverted index (word -> list of positions), so each term only checks the spots where its first word occurs, then takes the longest matching spelling and skips past it, so "Gaussian elimination" is one hit, not two.

**Next up**
Step 2.5: Baseline report: model size vs WER vs speed, written up in `reports/baseline.md`.

---

## 2026-10-29 · Step 2.3: WER / CER evaluation with jiwer

**What I did**
- Added `src/notetaker/wer.py`: `score_texts()` normalizes a reference and a model transcript (Step 2.2), aligns them with jiwer, and returns word counts (hits, substitutions, deletions, insertions), WER, CER and the most common word confusions (e.g. "equations" heard as "questions")
- `SystemReport` collects one model's scores over all lectures and computes pooled WER / CER; `write_reports()` saves `reports/wer/<system>.json`, `<system>.md` and rebuilds `reports/wer/summary.md`, a comparison table with one row per model and one WER column per lecture
- New CLI command `notetaker wer`, in two modes: `notetaker wer REF HYP` scores one pair; `notetaker wer --hyps outputs/eval/whisper-small` matches every `data/raw/ocw/<id>/reference.json` to `<hyps>/<id>/transcript.json` and writes the report. `--max-seconds 600` scores only the first 10 minutes (handy on a CPU laptop), `--no-normalize` shows how much normalization matters, `--system` names the row
- Added `jiwer>=3.0.5` as a dependency (3.0.0 to 3.0.4 break with current rapidfuzz; checked 3.0.5, 3.1.0 and 4.0.0)
- Added 27 tests in `tests/test_wer.py` with hand-worked expected numbers, plus a README section on running the evaluation. `make check` passes (239 tests, lint clean)
- No real numbers yet: the build sandbox cannot reach OCW or download Whisper weights. Run the README loop locally to get the first `reports/wer/summary.md`

**How it works**
WER is edit distance on words: the minimum number of substitutions (S), deletions (D) and insertions (I) that turn the model's words into the reference's, divided by the number of reference words N. jiwer finds that minimum with the standard Levenshtein dynamic program (a table where cell (i, j) holds the cheapest way to match the first i reference words to the first j model words, filled in from the top left). Because I counts too, WER can go above 100%. CER is the same formula on characters, which is gentler on near-misses: "eigenvalues" vs "eigen values" is 2 word errors but 1 character error, so comparing WER and CER tells you whether mistakes are whole wrong words or just spelling and splitting. Across lectures I pool the counts (sum all errors, divide by all reference words) instead of averaging per-lecture WERs, so every word has equal weight and a short lecture cannot swing the result; that is the convention in the Whisper paper. The `--max-seconds` cut keeps any caption or segment that starts before the cut on both sides, so a sentence crossing the boundary is not half counted. The report stores raw counts in JSON, not just percentages, so later steps (the baseline report in 2.5) can re-pool or compare models without re-scoring.

**Next up**
Step 2.4: Technical-term recall metric (e.g. "eigenvalue", "backprop") from a curated term list.

---

## 2026-10-28 · Step 2.2: Text normalization for fair comparison

**What I did**
- Added `src/notetaker/normalize.py` with `normalize_text()` / `normalize_words()`: one function that both the reference captions and the model output go through before scoring, so writing-style differences do not count as errors
- It removes caption clutter (`[LAUGHTER]`, `(APPLAUSE)`, `>>`, speaker labels like `PROFESSOR:` or `GILBERT STRANG:`), lowercases, spells out numbers (`3` -> three, `1,024` -> one thousand twenty four, `2nd` -> second, `50%` -> fifty percent, `3.14` -> three point one four, `$5` -> five dollars), speaks a few symbols (`x²` -> x squared, `+` plus, `=` equals), drops apostrophes and other punctuation, removes filler words (um, uh, hmm) and unifies spellings (ok -> okay)
- `load_text()` reads the spoken text out of `transcript.json`, `reference.json` or a plain text file
- New CLI command `notetaker normalize FILE` (with `--keep-digits` and `--keep-fillers`) prints exactly what the WER scorer will see
- Pure Python, no new dependencies. Added 64 tests in `tests/test_normalize.py`, including "same meaning, different style" pairs that must normalize identically and a check that normalizing twice changes nothing. `make check` passes (212 tests, lint clean)

**How it works**
Word error rate counts word-level edits between two texts, so "So, there are 3 eigenvalues." versus "so there are three eigenvalues" would score 40% WER even though nothing was misheard. The fix is to map both texts to one canonical form first, which is how the Whisper paper and every published WER number does it. The order of the steps matters: speaker labels are found by their CAPITAL letters, so they are removed before lowercasing; `x²` is translated to "x squared" before Unicode NFKC folding (NFKC would otherwise turn `²` into a plain `2`); thousands separators are removed before ordinals are matched so `1,000th` works. Numbers are spelled by splitting into groups of three digits from the right (2,024 -> [2, 24]), spelling each group under 1000 and appending its scale word (thousand, million, ...). Lookaround regexes check a neighbouring character without consuming it, which is how "1,000" is treated as one number while "1,2,3" stays a list. Parentheses are only stripped when the inside is all capitals, so `(APPLAUSE)` goes but `f(x)` in a math lecture stays. A key property, tested directly, is idempotence: normalizing an already-normalized text changes nothing, so the score never depends on whether a text was cleaned before. Known limit: numbers only go digits -> words, so "nineteen ninety nine" vs "1999" still differ; this is rare and hits every model equally.

**Next up**
Step 2.3: WER / CER evaluation with jiwer, results table saved to `reports/`.

---

## 2026-10-27 · Step 2.1: Download MIT OCW lectures and official transcripts

**What I did**
- Added `eval/ocw_lectures.json`, a committed manifest of four first lectures from MIT OpenCourseWare: 18.06 Linear Algebra, 6.006 Algorithms, 6.034 Artificial Intelligence and 6.041 Probability. Everyone evaluates on the same list
- Added `src/notetaker/evalset.py`: loads and validates the manifest, finds the video (.mp4) and caption (.srt/.vtt) links on each lecture page, parses SRT and WebVTT captions into timed cues, and extracts 16 kHz mono FLAC audio with ffmpeg straight from the video URL
- New CLI command `notetaker evalset` with `--list`, `--only ID ...`, `--no-audio`, `--force` and `-o`. Output goes to `data/raw/ocw/<id>/` (gitignored: the files are large, and the CC BY-NC-SA license attaches attribution and non-commercial conditions to any copy, so each person downloads their own): `audio.flac`, `reference.json`, `reference.txt`, `meta.json`
- A manifest entry can give `audio_url` / `transcript_url` directly, which skips the page scan if OCW ever changes its HTML
- Added 31 tests in `tests/test_evalset.py` with a fake "internet" (a dict from URL to text), plus a real ffmpeg extraction from a generated stereo 44.1 kHz tone that checks the result is 16 kHz mono. `make check` passes (148 tests, lint clean)
- Honest caveat: the build sandbox cannot reach ocw.mit.edu, so the four page URLs and the page layout have not been checked against the live site yet. Run `notetaker evalset --no-audio` locally first; any lecture that fails prints which manifest field to fill in

**How it works**
OCW publishes professionally written captions for its lecture videos, and those are the "ground truth" for measuring word error rate in Step 2.3. The downloader reads each lecture page with Python's built-in HTML parser and collects every link, then picks the archive.org .mp4 and the .srt caption file (falling back to any .mp4 and to .vtt). Caption files are blocks separated by blank lines, each with a timing line `00:01:02,500 --> 00:01:05,000` followed by the text; one regular expression handles both SRT (comma before the milliseconds) and WebVTT (dot, optional hours), and formatting tags like `<i>` are stripped. For audio, ffmpeg is given the video URL directly and told to drop the video stream, mix to mono and resample to 16 kHz, so a few hundred MB of video turns into roughly 50 MB of lossless FLAC without the video ever touching the disk. Every file is first written as `name.part` and then renamed: a rename is atomic, so an interrupted run never leaves a truncated file under the real name, which is what makes "skip files that already exist" safe on re-runs. The network and ffmpeg functions are passed into `download_lecture` as arguments (dependency injection), so tests swap in fakes and run offline.

**Next up**
Step 2.2: Text normalization for fair comparison (case, punctuation, numbers).

---

## 2026-10-26 · Step 1.5: Speed and memory benchmark for Whisper sizes

**What I did**
- Added `src/notetaker/benchmark.py`: `benchmark_model()` loads one Whisper size, times the load and N repeated transcriptions, and records peak memory; `BenchmarkResult` derives the median time, real-time factor (RTF), "x real time", and model RAM; `write_report()` saves `benchmark.json` and a Markdown table `benchmark.md`
- New CLI command: `notetaker benchmark lecture.mp3 -m tiny base small --repeats 3 --max-seconds 600`, writing to `reports/benchmark/` by default
- Each model runs in a fresh child process by default (`--no-isolate` turns this off), so memory numbers do not leak from one model into the next
- If one model fails (download blocked, out of memory), the error is printed and the remaining models still run; the command only fails if none succeed
- `--max-seconds` benchmarks just the start of a long lecture for a quick estimate
- Added 20 tests in `tests/test_benchmark.py` using a fake model and a fake clock, so every timing is exactly known, plus a real child-process run with the fake loader. `make check` passes (117 tests, lint clean). The `slow` test with the real `tiny` model could not run tonight (Hugging Face downloads are blocked in the build sandbox), so run `notetaker benchmark` on a real lecture locally to get the first numbers

**How it works**
The headline metric is the real-time factor: compute time divided by audio length, so RTF 0.25 means an hour of lecture takes 15 minutes, and anything under 1 keeps up with live speech. Each model is timed over several runs and the median is kept, because the first run often pays one-off warm-up costs and the median, unlike the mean, ignores one slow outlier. Timing uses `time.perf_counter`, a high-resolution clock that never jumps when the system time changes. Memory is the process's peak resident set size (the RAM pages it actually used), read from the operating system via Python's `resource` module. A peak can only go up, so measuring tiny, base and small in one process would make every later number include the earlier models; instead each model gets a brand-new Python process ("spawn" start method), and its peak is reported along with the baseline measured just before the model was loaded, so the difference is roughly what the model itself costs. The loader and the clock are passed in as arguments (dependency injection), which is what lets the tests replace them with fakes and check the arithmetic exactly.

**Next up**
Step 2.1: Script to download a few MIT OpenCourseWare lectures + their official transcripts.

---

## 2026-10-25 · Step 1.4: VAD-based chunking for long lectures

**What I did**
- Added `src/notetaker/chunking.py`: an energy-based voice activity detector (pure NumPy, no model download) and `plan_chunks()`, which splits a waveform into consecutive pieces of at most `max_chunk_s` seconds, cutting in the middle of pauses
- `transcribe()` now splits anything longer than `NOTETAKER_CHUNK_MAX_SECONDS` (new setting, default 300 s; 0 turns it off), transcribes the chunks one at a time, and stitches them into one `Transcript`: timestamps of segments and words are shifted by each chunk's start, segment ids are renumbered 1, 2, 3, ... across chunks
- Chunks that are pure silence are skipped (Whisper tends to invent text like "Thank you." on silence), and a language auto-detected on the first chunk is locked in for the rest
- CLI: new `--max-chunk-seconds` option and a progress line per chunk (`chunk 3/18 [00:10:00 - 00:15:00]`)
- Documented the setting in `.env.example` and the README
- Added 30 tests (`tests/test_chunking.py`, `tests/test_transcribe_chunked.py`, plus CLI tests) on synthetic tones and pauses where every cut point is known in advance, including a randomized check that chunks always tile the audio exactly. `make check` passes (98 tests, lint clean). Planning the cuts for 90 minutes of audio takes under a second

**How it works**
The detector slices the audio into 30 ms frames and computes each frame's loudness in decibels, 20 log10(RMS). A frame counts as speech if it is louder than a threshold that adapts to the recording: 35 dB below its 95th-percentile loudness, but never below -50 dB, so quiet recordings still work and faint hiss never counts as speech. Runs of non-speech frames are found in one vectorized pass (pad the silence indicator with zeros, take `np.diff`, and the +1 and -1 entries mark where runs start and end). Cutting is greedy: from the current start, look in the window between half the maximum and the maximum length, pick the longest pause of at least 0.3 s there and cut at its midpoint; if the lecturer never pauses, cut at the quietest frame instead. So every chunk is between 2.5 and 5 minutes except the last, and no cut lands mid-word. Chunks are stored as integer sample ranges, so they tile the signal exactly with no rounding gaps. Each chunk is a NumPy view (a slice, not a copy), and Whisper only ever holds one chunk's decoding state at a time, which bounds its memory regardless of lecture length. One honest limit: the decoded waveform itself is still loaded whole (about 345 MB of float32 for 90 minutes); streaming the decode from ffmpeg would remove that if it ever matters.

**Next up**
Step 1.5: Benchmark script: real-time factor and memory for tiny/base/small models.

---

## 2026-10-24 · Step 1.3: `notetaker transcribe` CLI

**What I did**
- Added a `notetaker transcribe <file>` command that transcribes one recording and writes `transcript.json` and `transcript.md` into `outputs/<file name>/` (or any folder given with `-o`)
- Options: `--model` (choices come straight from the config's allowed Whisper sizes), `--language`, `--beam-size`, and `--title` for the Markdown heading
- Added `src/notetaker/export.py` with `format_timestamp` (761.4 s becomes `00:12:41`), `group_paragraphs`, `to_markdown`, and `write_outputs`
- Clear errors with exit code 1 for a missing file, a bad beam size, a missing ffmpeg, or an unreadable file, instead of a Python traceback
- Added a Usage section to the README and gitignored `outputs/` so generated transcripts are never committed
- Added 21 tests (`tests/test_export.py`, `tests/test_cli_transcribe.py`), including an end-to-end run on a generated tone through the real ffmpeg pipeline with a fake model. `make check` passes (68 tests, lint clean) in a fresh virtualenv

**How it works**
The command is a thin layer: argparse reads the arguments, `transcribe()` from Step 1.2 does the speech recognition, and the export module turns the result into files. Whisper returns sentence-sized segments, so printing one per line would give a 90-minute lecture well over a thousand choppy lines. Instead, consecutive segments are joined into paragraphs, and a new paragraph starts when the gap between one segment's end and the next one's start is at least 2 seconds (a natural pause), or when the paragraph already spans 60 seconds (so a lecturer who never pauses still gets readable blocks). Each paragraph is labelled with its start time, floored to the second, so jumping to that time in a video player lands just before the speech. The JSON file keeps everything (word timestamps, confidence scores) so later steps never need to rerun Whisper. In the tests, pytest's `monkeypatch` temporarily swaps the real `transcribe` function (or just the model loader) for a fake, which lets the whole command run in milliseconds with no model download.

**Next up**
Step 1.4: Chunk long audio (VAD-based) so 90-minute lectures don't blow up memory.

---

## 2026-10-23 · Step 1.2: Transcription with faster-whisper

**What I did**
- Added `src/notetaker/transcribe.py` with `transcribe(audio)`, which takes a file path or a 16 kHz waveform and returns a `Transcript`: a list of `Segment`s (start, end, text, confidence scores), each holding `Word`s with their own timestamps
- Added `load_model()`, which loads the configured Whisper size once and reuses it, and picks the hardware automatically: GPU with float16 if one is present, otherwise CPU with int8
- `Transcript` saves to and loads from JSON (`save_json` / `load_json`), so a 90-minute lecture only has to be transcribed once
- File inputs are always decoded at 16 kHz, even if `NOTETAKER_SAMPLE_RATE` is changed, because Whisper only understands 16 kHz
- Added `faster-whisper` as a dependency and a README note that model weights download on first use and are never committed
- Added 12 tests in `tests/test_transcribe.py` using a fake model, so CI never downloads weights. `make check` passes (47 tests, lint clean). The one `slow` test that runs the real `tiny` model could not run in tonight's build sandbox (Hugging Face downloads are blocked there), so run `pytest -m slow` once locally to confirm the end-to-end path

**How it works**
faster-whisper runs OpenAI's open Whisper weights on CTranslate2, a C++ inference engine that is several times faster than the original PyTorch code. Whisper is an encoder-decoder transformer: the encoder turns 30-second windows of the audio's log-mel spectrogram into feature vectors, and the decoder writes text token by token, also predicting timestamp tokens that mark where each segment starts and ends. Beam search (beam size 5) keeps the 5 most probable partial transcriptions at each step instead of greedily taking the single best token, which usually fixes small mistakes. Word timestamps come from cross-attention: for each output word, the model's attention over the audio frames shows which frames it was "listening to", and aligning those gives each word a start and end time. On CPU the weights are quantized to int8 (an 8-bit integer plus a scale per row), cutting memory about 4x versus float32 for a tiny accuracy cost. For testing I used dependency injection: `transcribe()` accepts any object with a `.transcribe()` method, so the tests hand it a fake model with known outputs and check the conversion exactly, with no download.

**Next up**
Step 1.3: CLI `notetaker transcribe lecture.mp3` that writes `transcript.json` and `transcript.md`.

---

## 2026-10-22 · Step 1.1: Audio loading and normalization

**What I did**
- Added `src/notetaker/audio.py` with `load_audio(path)`, which turns any file ffmpeg can read (mp3, wav, m4a, mp4 video, ...) into a 16 kHz mono float32 NumPy array in [-1, 1), the exact format Whisper expects
- Added helpers: `peak_normalize` (consistent volume for quiet recordings), `duration_seconds`, and `save_wav` (writes 16-bit mono WAV with Python's built-in `wave` module, for caching and for chunking in Step 1.4)
- Added clear error types: `FFmpegNotFoundError` with install instructions, and `AudioLoadError` for missing, corrupt, or non-audio files
- The default sample rate comes from the config module (`NOTETAKER_SAMPLE_RATE`, 16000)
- Added `numpy` as a dependency, an "Install ffmpeg" step in CI, and a Requirements section in the README
- Added 15 tests in `tests/test_audio.py`; no audio is committed, each test synthesizes a half-second tone with ffmpeg in a temp folder. `make check` passes (36 tests, lint clean) in a fresh virtualenv

**How it works**
ffmpeg does the hard part: decoding the file, averaging stereo channels down to mono, resampling to 16 kHz, and writing the result as raw 16-bit integers to its standard output. Python reads those bytes through a pipe (no temp files), reinterprets them as int16 with `np.frombuffer`, and divides by 32768 to get floats in [-1, 1). The tests check the math directly: a 440 Hz sine recorded at 44.1 kHz stereo must come back with 8000 samples (0.5 s x 16000), its FFT peak must still be at 440 Hz (bin width 16000 / 8000 = 2 Hz), and its amplitude must still be 0.5. A clip with sin on the left and -sin on the right must decode to near silence, which proves the channels are averaged rather than one being dropped. Peak normalization multiplies the whole signal by one constant, target / max|x[n]|, so it changes loudness without distorting the waveform.

**Next up**
Step 1.2: Transcribe with faster-whisper (small model), return segments with timestamps.

---

## 2026-10-21 · Step 0.5: Config module and `.env.example`

**What I did**
- Added `src/notetaker/config.py`: one typed `Settings` class (built on pydantic-settings) holding every knob the roadmap needs, grouped by phase: paths, Whisper model/device/precision/language/sample rate, LLM provider/model/temperature, Ollama URL, free-tier API keys, and the embedding model
- Added `.env.example`, a commented template documenting every setting with its default and allowed values
- Added a `notetaker config` command that prints the active settings with API keys masked, and prints a clear error (exit code 1) for invalid values
- Added `pydantic-settings` as the first runtime dependency and a Configuration section to the README
- Added 16 tests in `tests/test_config.py` covering defaults, env vars, `.env`, priority order, invalid values, blank values, secret masking, and a guard test that fails if a setting is ever missing from `.env.example`; `make check` passes (21 tests, lint clean) in a fresh virtualenv

**How it works**
Instead of hard-coding values like "use the small Whisper model" across many files, every module asks `get_settings()` for them. pydantic-settings looks for each value in three places, in priority order: a real environment variable such as `NOTETAKER_WHISPER_MODEL=base`, then a `.env` file, then the default in the code. It also checks each value against its type, so a typo like `smal` or a temperature of 5 fails immediately at startup with a readable message instead of breaking halfway through a long job. Choices like the LLM provider are restricted to a fixed list (`ollama`, `groq`, `huggingface`), which also enforces the free-models-only rule in code. API keys are stored as `SecretStr`, which prints as asterisks, so they cannot leak into logs; the real `.env` is gitignored and only the blank template is committed. `get_settings()` is cached, so the environment is read once and the whole program shares one settings object.

**Next up**
Step 1.1: Audio loading and normalization (ffmpeg, 16 kHz mono) with tests on a tiny generated clip.

---

## 2026-10-20 · Step 0.4: GitHub Actions CI

**What I did**
- Added `.github/workflows/ci.yml`, which runs `make lint` and `make test` on every push to `main`, every pull request, and on demand from the Actions tab
- Tests run on both Python 3.10 (the oldest version the package supports) and 3.12, using a build matrix
- Turned on pip caching, auto-cancel of outdated runs, a 15-minute timeout, and read-only permissions for the workflow
- Added a CI status badge to the top of `README.md`
- Checked locally: the workflow file passes `actionlint`, and `make check` (lint plus all 5 tests) is clean

**How it works**
GitHub Actions is a free service that starts a fresh Linux machine whenever an event like a push happens, then runs the steps listed in the workflow file: download the code, install Python, install the package with `make install`, then run `make lint` and `make test`. If any step fails, the commit gets a red X and the badge turns red, so a broken change is caught right away instead of weeks later. Using the same `make` commands locally and in CI means a passing `make check` on my laptop predicts a passing CI run. The matrix runs the identical job once per Python version, which catches code that accidentally depends on a newer language feature. CI deliberately skips tests marked `slow` and never calls a live LLM or downloads model weights, so it stays fast, free, and does not need any API keys.

**Next up**
Step 0.5: Config module (pydantic-settings) and `.env.example` documenting every setting.

---

## 2026-10-19 · Step 0.3: Tooling (ruff, pytest, Makefile)

**What I did**
- Added `[tool.pytest.ini_options]` and `[tool.ruff]` settings to `pyproject.toml`, so both tools are configured in the same file as the package
- Turned on a wider set of ruff rule families: style (E, W), real bugs (F), import order (I), bug patterns (B), modern syntax (UP), and simplifications (SIM)
- Registered a `slow` pytest marker for future tests that load real models or audio, and made unknown markers an error
- Added a `Makefile` with `make install`, `make lint`, `make format`, `make test`, and `make check` (lint plus tests, the same thing CI will run)
- Added `tests/test_cli.py` with smoke tests for `--version`, a bad flag, and the program name; all 5 tests pass and lint is clean

**How it works**
A linter reads code without running it and flags likely bugs and style problems; ruff does this plus formatting, so one tool replaces three older ones. pytest finds every `test_*.py` file under `tests/` and runs every `test_*` function in it; a test passes if its `assert` statements hold. The `slow` marker lets me tag expensive tests (like running Whisper on real audio) so the default `make test` and CI skip them and stay fast and free. The Makefile is just a list of named shortcuts, so `make check` always runs exactly the same commands locally and in CI, which avoids "works on my machine" surprises.

**Next up**
Step 0.4: GitHub Actions CI (lint + tests on every push).

---

## 2026-10-18 · Step 0.2: Python project setup

**What I did**
- Added `pyproject.toml` declaring the `notetaker` package, Python 3.10+, and a `dev` extra with pytest and ruff
- Created the `src/notetaker/` package with a version string and a minimal `notetaker` CLI (`notetaker --version`)
- Added `requirements.txt` (installs the package in editable mode with dev tools) and a `.gitignore` that keeps out caches, `.env` secrets, audio, and model weights
- Added two smoke tests in `tests/test_package.py`; both pass, and ruff lint and format checks are clean

**How it works**
`pyproject.toml` is the one config file modern Python tools read. It says what the package is called, what it depends on, and that installing it should create a `notetaker` command that runs `notetaker.cli:main`. The code uses the "src layout", meaning it lives in `src/notetaker` instead of the repo root. That forces tests to import the installed package rather than whatever files happen to sit next to them, so packaging mistakes show up early. Installing with `pip install -e ".[dev]"` (editable mode) links the install to the source folder, so edits take effect immediately. The version is read from installed package metadata, so it is defined once in `pyproject.toml`. The `.gitignore` blocks audio, model files, and `.env` so large files and secrets never land in git.

**Next up**
Step 0.3: Tooling (ruff + pytest config in `pyproject.toml`, a `Makefile` with `make test` / `make lint`).

---

## 2026-10-17 · Step 0.1: Repo scaffold

**What I did**
- Wrote `README.md` describing the project, its goals, and the planned stack
- Wrote `ROADMAP.md`: the full project split into ~45 small steps across 9 phases
- Started this dev log

**Why**
The project gets built in small nightly increments, so the plan has to live in the repo itself. Every session reads the roadmap, picks the next step, and logs it here.

**Next up**
Step 0.2: Python project setup (package layout, dependencies, `.gitignore`).
