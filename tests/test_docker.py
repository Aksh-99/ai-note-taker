"""Static checks for the Docker setup (Step 7.4).

The real proof that the image builds and serves is the `docker` job in CI,
which builds it and calls /health. These tests are the fast, local half:
they read Dockerfile, docker-compose.yml and .dockerignore as text and check
the promises those files make to each other and to the Python code, e.g.
"the port the server listens on is the port compose publishes" or "the
command the container runs is a valid `notetaker` command". A mismatch like
that is easy to introduce by editing one file and forgetting another, and it
would otherwise only show up as "the page does not load" in a container.
"""

from __future__ import annotations

import fnmatch
import json
import re
from pathlib import Path

import pytest

from notetaker.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "Dockerfile"
COMPOSE = ROOT / "docker-compose.yml"
DOCKERIGNORE = ROOT / ".dockerignore"


def dockerfile_instructions() -> list[tuple[str, str]]:
    """Parse the Dockerfile into (INSTRUCTION, arguments) pairs.

    A Dockerfile line ending in a backslash continues on the next line, and
    lines starting with # are comments. That is all the syntax we need to
    understand to check the instructions below.
    """
    instructions: list[tuple[str, str]] = []
    current = ""
    for raw in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not current and (not line or line.startswith("#")):
            continue
        if line.startswith("#"):
            # A comment inside a continued instruction is skipped too.
            continue
        if line.endswith("\\"):
            current += line[:-1] + " "
            continue
        current += line
        keyword, _, args = current.partition(" ")
        instructions.append((keyword.upper(), args.strip()))
        current = ""
    return instructions


def last(keyword: str) -> str:
    """Arguments of the last instruction with this keyword (the one that wins)."""
    matches = [args for kw, args in dockerfile_instructions() if kw == keyword]
    assert matches, f"Dockerfile has no {keyword}"
    return matches[-1]


def ignore_patterns() -> list[str]:
    lines = DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


def is_ignored(path: str) -> bool:
    """Does .dockerignore keep `path` out of the build context?

    Simplified version of Docker's rules: patterns are matched against the
    path and each of its parent folders, later patterns win, and a leading
    "!" re-includes. Good enough for the plain patterns we use.
    """
    parts = path.split("/")
    candidates = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    ignored = False
    for pattern in ignore_patterns():
        negate = pattern.startswith("!")
        pat = pattern[1:] if negate else pattern
        if any(fnmatch.fnmatch(c, pat) for c in candidates) or fnmatch.fnmatch(
            parts[-1], pat
        ):
            ignored = not negate
    return ignored


@pytest.fixture(scope="module")
def compose() -> dict:
    # PyYAML is installed with Gradio (the `ui` extra CI installs).
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


# ---- Dockerfile ------------------------------------------------------------


def test_container_command_is_a_valid_serve_command():
    entrypoint = json.loads(last("ENTRYPOINT"))
    cmd = json.loads(last("CMD"))
    assert entrypoint == ["notetaker"]
    # Parse the default arguments with the real CLI parser, exactly as the
    # container would. argparse exits on an unknown flag, failing the test.
    args = build_parser().parse_args(cmd)
    assert args.command == "serve"
    # 127.0.0.1 inside a container is unreachable from the host's browser.
    assert args.host == "0.0.0.0"
    assert str(args.port) == last("EXPOSE")


def test_entrypoint_is_the_installed_console_script():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^notetaker = "notetaker\.cli:main"', pyproject, re.M)


def test_healthcheck_calls_the_health_endpoint_on_the_served_port():
    from fastapi.testclient import TestClient

    from notetaker.api import create_app

    check = last("HEALTHCHECK")
    port = last("EXPOSE")
    assert f"127.0.0.1:{port}/health" in check
    # And that endpoint really exists in the app and answers 200.
    client = TestClient(create_app(runner=lambda job, audio, out: None))
    assert client.get("/health").status_code == 200


def test_runtime_runs_as_a_non_root_user_with_ffmpeg():
    assert last("USER") not in {"root", "0"}
    runs = " ".join(args for kw, args in dockerfile_instructions() if kw == "RUN")
    assert "ffmpeg" in runs


def test_outputs_and_model_cache_live_under_the_data_volume():
    env = " ".join(args for kw, args in dockerfile_instructions() if kw == "ENV")
    assert "HF_HOME=/data/" in env
    assert "NOTETAKER_OUTPUT_DIR=/data/" in env


def test_no_secrets_are_baked_into_the_image():
    for keyword, args in dockerfile_instructions():
        if keyword in {"ENV", "ARG"}:
            assert not re.search(r"(KEY|TOKEN|SECRET|PASSWORD)", args, re.I), args


def test_every_copied_path_exists_and_is_in_the_build_context():
    for keyword, args in dockerfile_instructions():
        if keyword != "COPY" or args.startswith("--from"):
            continue
        *sources, _destination = args.split()
        for source in sources:
            assert (ROOT / source).exists(), source
            assert not is_ignored(source), f"{source} is in .dockerignore"


def test_image_installs_no_heavy_extras():
    # PyTorch extras would add gigabytes; the image serves with api + ui only.
    runs = " ".join(args for kw, args in dockerfile_instructions() if kw == "RUN")
    assert ".[api,ui]" in runs
    for heavy in ("rag", "finetune", "torch"):
        assert heavy not in runs


# ---- .dockerignore ---------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        ".git",
        "outputs",
        "data/raw/a.mp3",
        "lecture.mp4",
        "models/x.safetensors",
        "src/notetaker/__pycache__/cli.cpython-312.pyc",
    ],
)
def test_secrets_media_and_clutter_are_excluded(path):
    assert is_ignored(path)


@pytest.mark.parametrize(
    "path", ["src/notetaker/cli.py", "pyproject.toml", "README.md"]
)
def test_build_inputs_are_included(path):
    assert not is_ignored(path)


# ---- docker-compose.yml ----------------------------------------------------


def test_compose_publishes_the_container_port(compose):
    app = compose["services"]["app"]
    host, container = app["ports"][0].split(":")
    assert container == last("EXPOSE")
    assert host.isdigit()


def test_compose_keeps_data_in_a_named_volume(compose):
    app = compose["services"]["app"]
    volume, mount = app["volumes"][0].split(":")
    assert mount == "/data"
    assert volume in compose["volumes"]
    assert app["environment"]["NOTETAKER_OUTPUT_DIR"].startswith("/data/")


def test_compose_env_file_is_optional_and_holds_no_keys(compose):
    app = compose["services"]["app"]
    assert app["env_file"] == [{"path": ".env", "required": False}]
    for name in app["environment"]:
        assert not re.search(r"(KEY|TOKEN|SECRET)", name, re.I)


def test_ollama_is_opt_in_and_reached_by_service_name(compose):
    services = compose["services"]
    assert services["ollama"]["profiles"] == ["ollama"]
    url = services["app"]["environment"]["NOTETAKER_OLLAMA_BASE_URL"]
    assert "http://ollama:11434" in url


def test_dependency_stub_and_its_build_folder_are_removed():
    # setuptools leaves a build/ folder; if the stub's copy stayed there, the
    # real `pip install --no-deps .` would reuse the empty stub __init__.py
    # and the server would fail to import (this broke the first CI build).
    stub = next(
        args
        for kw, args in dockerfile_instructions()
        if kw == "RUN" and "touch src/notetaker/__init__.py" in args
    )
    assert "rm -rf src build" in stub
