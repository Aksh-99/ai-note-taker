# Dockerfile: a recipe for a container image that runs `notetaker serve`
# (the web API plus the Gradio page) with everything it needs inside.
#
# Why Docker?
#   "Works on my machine" problems come from differences in Python version,
#   system programs (ffmpeg) and installed packages. An image freezes all of
#   that into one file, so a reviewer runs the project with one command:
#       docker compose up --build
#   and then opens http://localhost:8000.
#
# How to read this file:
#   Each instruction (FROM, RUN, COPY, ...) adds a "layer" on top of the one
#   before. Docker caches layers and reuses them when nothing they depend on
#   changed, so the ORDER matters: slow, rarely changing steps (system
#   packages, pip dependencies) go first, and our own source code, which
#   changes on every commit, goes last.
#
# What is NOT in the image (on purpose):
#   - Model weights. Whisper and embedding models download from the Hugging
#     Face Hub on first use and are kept in a volume (see docker-compose.yml),
#     so the image stays small and a rebuild never re-downloads them.
#   - Secrets. .env is excluded by .dockerignore; free-tier keys are passed in
#     at run time as environment variables, never baked into a layer.
#   - PyTorch. The image installs the `api` and `ui` extras only. Search falls
#     back to the model-free hashing embedder; fine-tuning runs in a notebook.

# ---------------------------------------------------------------------------
# Stage 1, "builder": compile/install the Python packages.
#
# This is a "multi-stage build": we install into a virtual environment in a
# throwaway stage, then copy only that folder into the final image. Build
# tools and pip's download cache stay behind, so the final image is smaller
# and has less software in it that could have security holes.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

# PYTHONDONTWRITEBYTECODE: do not write .pyc files into the image.
# PIP_NO_CACHE_DIR: do not keep downloaded wheels (they would bloat a layer).
# PIP_DISABLE_PIP_VERSION_CHECK: skip pip's "new version available" request.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# A virtual environment at a fixed path. Putting its bin/ first on PATH means
# `pip` and `python` below refer to the venv, not the system Python.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /src

# Copy ONLY the files pip needs to read the dependency list first. As long as
# pyproject.toml does not change, Docker reuses the cached result of the slow
# `pip install` below even when the source code changed.
COPY pyproject.toml README.md ./
# A stub package so `pip install .[api,ui]` can resolve dependencies now; the
# real code replaces it in the next step. This is a common trick to cache the
# dependency layer separately from the code layer.
# The stub and setuptools' build/ folder are deleted afterwards: build/ would
# otherwise still hold the empty stub and get reused by the real install.
RUN mkdir -p src/notetaker && touch src/notetaker/__init__.py \
    && pip install ".[api,ui]" \
    && pip uninstall -y notetaker \
    && rm -rf src build

# Now the real source, installed without re-resolving dependencies (--no-deps).
# A regular (non-editable) install: the container never needs the source tree.
COPY src ./src
RUN pip install --no-deps .

# ---------------------------------------------------------------------------
# Stage 2, "runtime": the image that actually runs.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

# ffmpeg decodes uploaded audio and video (audio.py). curl is used by the
# HEALTHCHECK below. --no-install-recommends skips optional extras, and
# deleting the apt lists afterwards keeps them out of the layer.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

# Run as an ordinary user, not root. If someone ever found a bug in the web
# server, they would only get this user's (very limited) permissions.
RUN useradd --create-home --uid 1000 app

# The finished virtual environment from the builder stage.
COPY --from=builder /opt/venv /opt/venv

# PYTHONUNBUFFERED: print log lines immediately, so `docker compose logs`
#   shows them live instead of in delayed batches.
# HF_HOME: where Hugging Face downloads (Whisper, embedding models) are
#   cached. It points into /data, which docker-compose.yml mounts as a volume.
# NOTETAKER_*: the app's own settings (config.py). Outputs (jobs, notes, the
#   search index) also go under /data so they survive container restarts.
#   int8 is the fastest precision on a CPU, which is what most laptops have.
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/data/hf-cache \
    NOTETAKER_DATA_DIR=/data/data \
    NOTETAKER_OUTPUT_DIR=/data/outputs \
    NOTETAKER_WHISPER_DEVICE=cpu \
    NOTETAKER_WHISPER_COMPUTE_TYPE=int8

RUN mkdir -p /data && chown app:app /data
USER app
WORKDIR /home/app

# Documentation only: the port the server listens on. Publishing it to the
# host happens in docker-compose.yml (or with `docker run -p 8000:8000`).
EXPOSE 8000

# Docker asks this every 30 s; three failures in a row mark the container
# "unhealthy" (shown by `docker ps`). /health is a cheap endpoint in api.py.
# start-period gives the server time to boot before failures count.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl --fail --silent http://127.0.0.1:8000/health || exit 1

# Listen on 0.0.0.0 (every network interface). The default 127.0.0.1 would
# only accept connections from inside the container itself, so the browser
# on your computer could never reach it.
#
# ENTRYPOINT is the program; CMD is its default arguments. This split lets
# you override just the arguments, e.g.
#   docker run IMAGE serve --host 0.0.0.0 --model base
#   docker run IMAGE config
ENTRYPOINT ["notetaker"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
