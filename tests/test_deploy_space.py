"""Tests for the Hugging Face Space deploy (Step 8.1).

Nothing here touches the network: the upload is checked with a fake HfApi
that records the calls it receives. The real deploy is the
`deploy-space.yml` workflow, which only runs once the Space is configured.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "deploy-space.yml"


def load_script():
    """Import scripts/deploy_space.py as a module (scripts/ is not a package)."""
    path = ROOT / "scripts" / "deploy_space.py"
    spec = importlib.util.spec_from_file_location("deploy_space", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_space"] = module
    spec.loader.exec_module(module)
    return module


ds = load_script()


class FakeHfApi:
    """Stands in for huggingface_hub.HfApi and records every call."""

    def __init__(self):
        self.calls: list[tuple[str, tuple, dict]] = []

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))

        return record

    def names(self) -> list[str]:
        return [name for name, _, _ in self.calls]


@pytest.fixture()
def built(tmp_path):
    folder = tmp_path / "space"
    files = ds.build_space_folder(folder)
    return folder, files


# ---- the Space folder ------------------------------------------------------


def test_folder_has_what_the_image_needs(built):
    folder, files = built
    for name in ("Dockerfile", ".dockerignore", "pyproject.toml", "README.md"):
        assert name in files
    assert "src/notetaker/__init__.py" in files
    assert "src/notetaker/api.py" in files
    assert (folder / "Dockerfile").read_bytes() == (ROOT / "Dockerfile").read_bytes()


def test_folder_matches_dockerfile_copy_lines(built):
    """Every source a Dockerfile COPY needs (not --from a stage) is present."""
    folder, _ = built
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("COPY ") or "--from" in line:
            continue
        for src in line.split()[1:-1]:
            assert (folder / src).exists(), f"Dockerfile needs {src}"


def test_folder_leaves_out_tests_secrets_and_caches(built, tmp_path):
    _, files = built
    for name in files:
        assert not name.startswith(("tests/", "notebooks/", "eval/", "reports/"))
        assert "__pycache__" not in name and not name.endswith(".pyc")
        assert not name.startswith(".env") and not name.endswith(".egg-info")
    assert "ROADMAP.md" not in files and "DEVLOG.md" not in files


def test_folder_must_be_new_or_empty(built):
    folder, _ = built
    with pytest.raises(FileExistsError):
        ds.build_space_folder(folder)


def test_readme_configures_a_docker_space_on_the_app_port(built):
    folder, _ = built
    readme = (folder / "README.md").read_text(encoding="utf-8")
    meta = ds.read_front_matter(readme)
    assert meta["sdk"] == "docker"
    # Hugging Face opens app_port; it must be the port the image serves on.
    expose = re.search(r"^EXPOSE\s+(\d+)", (ROOT / "Dockerfile").read_text(), re.M)
    assert meta["app_port"] == expose.group(1)
    # Hugging Face rejects a short_description over 60 characters.
    assert 0 < len(meta["short_description"]) <= 60
    assert ds.GITHUB_URL in readme and "{{" not in readme


def test_front_matter_parser_rejects_broken_headers():
    with pytest.raises(ValueError):
        ds.read_front_matter("# no header\n")
    with pytest.raises(ValueError):
        ds.read_front_matter("---\nsdk: docker\n")
    assert ds.read_front_matter("---\nsdk: docker\ntitle: A: B\n---\nbody") == {
        "sdk": "docker",
        "title": "A: B",
    }


def test_free_tier_settings_are_real_app_settings():
    """A typo in a variable name would be silently ignored by the app."""
    from notetaker.config import ENV_PREFIX, Settings

    fields = {ENV_PREFIX.upper() + name.upper() for name in Settings.model_fields}
    for key in [*ds.SPACE_VARIABLES, "NOTETAKER_LLM_PROVIDER", *ds.SPACE_SECRETS]:
        assert key in fields, key
    # And the values pass the app's own validation.
    values = {
        k.removeprefix("NOTETAKER_").lower(): v for k, v in ds.SPACE_VARIABLES.items()
    }
    Settings(_env_file=None, **values)


# ---- variables and secrets ------------------------------------------------


def test_secrets_from_env_only_reads_listed_nonempty_names():
    env = {
        "NOTETAKER_GROQ_API_KEY": "gsk_test",
        "NOTETAKER_HF_TOKEN": "  ",
        "HF_TOKEN": "hf_deploy_token",
        "OTHER": "x",
    }
    assert ds.secrets_from_env(env) == {"NOTETAKER_GROQ_API_KEY": "gsk_test"}


@pytest.mark.parametrize(
    ("secrets", "provider"),
    [
        ({}, None),
        ({"NOTETAKER_GROQ_API_KEY": "k"}, "groq"),
        ({"NOTETAKER_HF_TOKEN": "k"}, "huggingface"),
        ({"NOTETAKER_GROQ_API_KEY": "k", "NOTETAKER_HF_TOKEN": "k"}, "groq"),
    ],
)
def test_llm_provider_follows_the_available_key(secrets, provider):
    variables = ds.space_variables(secrets)
    assert variables.get("NOTETAKER_LLM_PROVIDER") == provider
    assert variables["NOTETAKER_WHISPER_MODEL"] == "base"
    assert ds.SPACE_VARIABLES.get("NOTETAKER_LLM_PROVIDER") is None  # not mutated


# ---- the upload ------------------------------------------------------------


def test_upload_creates_configures_then_uploads(built):
    folder, _ = built
    api = FakeHfApi()
    url = ds.upload_space(
        folder,
        "someone/notes",
        "hf_x",
        variables={"NOTETAKER_WHISPER_MODEL": "base"},
        secrets={"NOTETAKER_GROQ_API_KEY": "gsk_test"},
        api=api,
    )
    assert url == "https://huggingface.co/spaces/someone/notes"
    assert api.names() == [
        "create_repo",
        "add_space_variable",
        "add_space_secret",
        "upload_folder",
    ]
    _, args, kwargs = api.calls[0]
    assert args == ("someone/notes",)
    assert kwargs == {"repo_type": "space", "space_sdk": "docker", "exist_ok": True}
    assert api.calls[2][1] == ("someone/notes", "NOTETAKER_GROQ_API_KEY", "gsk_test")
    upload = api.calls[3][2]
    assert upload["repo_type"] == "space"
    assert upload["folder_path"] == str(folder)
    # Only paths we own are synced; Hugging Face's .gitattributes is kept.
    assert "src/**" in upload["delete_patterns"]
    assert ".gitattributes" not in upload["delete_patterns"]


def test_main_dry_run_uploads_nothing(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert ds.main(["--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "Dry run" in out and "Dockerfile" in out
    assert (tmp_path / "out" / "README.md").exists()


def test_main_upload_needs_space_id_and_token(monkeypatch, capsys):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        ds.main(["--upload", "--space-id", "no-slash"])
    with pytest.raises(SystemExit):
        ds.main(["--upload", "--space-id", "someone/notes"])
    assert "HF_TOKEN" in capsys.readouterr().err


def test_main_upload_never_prints_secret_values(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_deploy")
    monkeypatch.setenv("NOTETAKER_GROQ_API_KEY", "gsk_secret_value")
    seen = {}

    def fake_upload(folder, space_id, token, *, variables, secrets):
        seen.update(token=token, variables=variables, secrets=secrets)
        return "https://huggingface.co/spaces/someone/notes"

    monkeypatch.setattr(ds, "upload_space", fake_upload)
    assert ds.main(["--upload", "--space-id", "someone/notes"]) == 0
    out = capsys.readouterr().out
    assert seen["token"] == "hf_secret_deploy"
    assert seen["variables"]["NOTETAKER_LLM_PROVIDER"] == "groq"
    assert "NOTETAKER_GROQ_API_KEY" in out
    assert "gsk_secret_value" not in out and "hf_secret_deploy" not in out


# ---- the workflow ----------------------------------------------------------


def test_workflow_deploys_only_after_green_ci_and_setup():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "workflows: [CI]" in text and "branches: [main]" in text
    assert "github.event.workflow_run.conclusion == 'success'" in text
    assert "vars.HF_SPACE_ID != ''" in text
    assert "workflow_run.head_sha" in text  # deploy the commit CI tested
    assert "secrets.HF_TOKEN" in text
    assert "python scripts/deploy_space.py --upload" in text


def test_workflow_name_matches_ci():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert re.search(r"^name: CI$", ci, re.M)


def test_no_tokens_committed():
    for path in (WORKFLOW, ROOT / "scripts" / "deploy_space.py", ds.TEMPLATE):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"hf_[A-Za-z0-9]{20,}|gsk_[A-Za-z0-9]{20,}", text)
