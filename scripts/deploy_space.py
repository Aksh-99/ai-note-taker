"""Deploy the web app to a free Hugging Face Space (Step 8.1).

What is a Hugging Face Space?
    A Space is a small git repository on huggingface.co that Hugging Face
    builds and hosts as a public web app, for free on the "CPU basic" tier
    (2 vCPUs, 16 GB RAM, no GPU). A "Docker Space" simply builds the
    Dockerfile it finds in the repo and opens the port named `app_port` in
    the Space's README. We already have a working Dockerfile (Step 7.4), so
    deploying means: copy the files the image needs into the Space and push.

Why a staging folder instead of pushing this whole repo?
    The Space's README.md must start with a YAML header ("front matter")
    that configures the Space (sdk, port, title). Putting that header on our
    GitHub README would show up as an ugly table on GitHub. So this script
    builds a separate folder with exactly what the image needs (Dockerfile,
    pyproject.toml, src/) plus a Space-specific README from
    deploy/space/README.md, and uploads that. Tests, notebooks, reports and
    the eval data never leave GitHub.

Where do secrets go?
    Never into the folder. The Hugging Face token that allows the upload is
    read from the HF_TOKEN environment variable (a GitHub Actions secret in
    CI). An optional free-tier Groq key, if NOTETAKER_GROQ_API_KEY is set, is
    stored as an encrypted *Space secret* through the Hub API, which the app
    reads as an environment variable at run time; it is never written to a
    file and never printed.

Usage (from the repo root):
    python scripts/deploy_space.py                      # build + list files only
    python scripts/deploy_space.py --out space_build    # keep the folder to inspect
    HF_TOKEN=hf_... python scripts/deploy_space.py --upload --space-id USER/NAME

The upload needs `pip install huggingface_hub` (already installed with
faster-whisper). Building the folder needs only the standard library, so the
GitHub Actions deploy job does not have to install the whole project.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "deploy" / "space" / "README.md"
GITHUB_URL = "https://github.com/Aksh-99/ai-note-taker"

# Files and folders copied from the repo into the Space, relative to ROOT.
# Keep this in sync with the COPY lines in the Dockerfile; a test checks it.
COPY_FILES = ("Dockerfile", ".dockerignore", "pyproject.toml")
COPY_DIRS = ("src",)

# Never copied, even if they sit inside a copied folder: Python caches and
# install leftovers would only bloat the Space and could leak local paths.
IGNORE = shutil.ignore_patterns("__pycache__", "*.py[cod]", "*.egg-info")

# Settings for the free CPU tier, set as public *Space variables* (they show
# up as environment variables in the container, like `-e` in docker run).
# The names are the app's own settings from config.py (NOTETAKER_ prefix).
#   - Whisper `base` is the largest model that transcribes a lecture in a
#     reasonable time on 2 CPU cores; the Dockerfile already picks int8.
#   - A free Space's disk is temporary and shared by every visitor, so
#     uploads are capped lower than the 500 MB local default and the waiting
#     line is kept short.
SPACE_VARIABLES = {
    "NOTETAKER_WHISPER_MODEL": "base",
    "NOTETAKER_API_MAX_UPLOAD_MB": "200",
    "NOTETAKER_API_MAX_QUEUED": "5",
    "NOTETAKER_API_WORKERS": "1",
}

# Optional secrets forwarded from this process's environment to the Space.
# Only names listed here are ever read, and only when non-empty.
SPACE_SECRETS = ("NOTETAKER_GROQ_API_KEY", "NOTETAKER_HF_TOKEN")

# Paths in the Space that this script owns. Before uploading, remote files
# matching these are deleted in the same commit, so a file removed from src/
# here also disappears from the Space (a "sync", not just an "add"). Files we
# do not own, like the .gitattributes Hugging Face creates, are left alone.
MANAGED_PATTERNS = ("src/**", "Dockerfile", ".dockerignore", "pyproject.toml")


def render_readme(template: str, github_url: str = GITHUB_URL) -> str:
    """Fill the placeholders in the Space README template."""
    return template.replace("{{GITHUB_URL}}", github_url)


def read_front_matter(readme: str) -> dict[str, str]:
    """Return the `key: value` pairs of a README's YAML front matter.

    Front matter is the block between two `---` lines at the very top of the
    file. Ours is flat (no nesting or lists), so splitting each line at the
    first colon is enough and we avoid adding a YAML library just for this.
    """
    lines = readme.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("the Space README must start with a '---' line")
    meta: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            return meta
        if line.strip() and not line.lstrip().startswith("#"):
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
    raise ValueError("the Space README front matter has no closing '---' line")


def build_space_folder(out_dir: Path, root: Path = ROOT) -> list[str]:
    """Copy everything the Space needs into `out_dir` and return its files.

    `out_dir` must not exist yet or be empty, so a stale file from an earlier
    build can never be uploaded by accident. Returns the sorted list of
    relative paths (with forward slashes) that ended up in the folder.
    """
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty; pick a new folder")
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in COPY_FILES:
        shutil.copy2(root / name, out_dir / name)
    for name in COPY_DIRS:
        shutil.copytree(root / name, out_dir / name, ignore=IGNORE)

    template = (root / "deploy" / "space" / "README.md").read_text(encoding="utf-8")
    readme = render_readme(template)
    read_front_matter(readme)  # fail here, not on Hugging Face, if it is broken
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    return sorted(
        p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file()
    )


def secrets_from_env(env: Mapping[str, str]) -> dict[str, str]:
    """Pick the optional Space secrets that are set (non-empty) in `env`."""
    return {name: env[name] for name in SPACE_SECRETS if env.get(name, "").strip()}


def space_variables(secrets: Mapping[str, str]) -> dict[str, str]:
    """The Space variables for a deploy with these secrets available.

    The app talks to Ollama by default, which does not exist inside a Space.
    When a free-tier key is forwarded, switch the provider to match it, so
    notes and written search answers work on the demo. Groq wins if both
    keys are given because its free tier is faster. With no key, the
    provider is left alone: transcripts still work, the notes stages report
    "LLM unreachable" in the job, and search quotes the best passage.
    """
    variables = dict(SPACE_VARIABLES)
    if "NOTETAKER_GROQ_API_KEY" in secrets:
        variables["NOTETAKER_LLM_PROVIDER"] = "groq"
    elif "NOTETAKER_HF_TOKEN" in secrets:
        variables["NOTETAKER_LLM_PROVIDER"] = "huggingface"
    return variables


def upload_space(
    folder: Path,
    space_id: str,
    token: str,
    *,
    variables: dict[str, str] | None = None,
    secrets: dict[str, str] | None = None,
    api=None,
) -> str:
    """Create the Space if needed, set its variables and secrets, upload.

    `api` is an `huggingface_hub.HfApi`-like object. Tests pass a fake one
    so nothing touches the network; this pattern (handing a function the
    object it talks to, instead of creating it inside) is called dependency
    injection. Returns the Space's public URL.
    """
    if api is None:
        # Imported here, not at the top, so building the folder works
        # without huggingface_hub installed.
        from huggingface_hub import HfApi

        api = HfApi(token=token)

    # exist_ok=True makes this a no-op after the first deploy.
    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    for key, value in (variables if variables is not None else SPACE_VARIABLES).items():
        api.add_space_variable(space_id, key, value)
    for key, value in (secrets or {}).items():
        api.add_space_secret(space_id, key, value)
    api.upload_folder(
        repo_id=space_id,
        repo_type="space",
        folder_path=str(folder),
        commit_message="Deploy from GitHub",
        delete_patterns=list(MANAGED_PATTERNS),
    )
    # A Space "owner/name" is served at https://owner-name.hf.space; the
    # page on huggingface.co wraps that in a frame with the README.
    return f"https://huggingface.co/spaces/{space_id}"


def _print_files(files: Iterable[str]) -> None:
    """Show the top-level files and how many files src/ holds."""
    files = list(files)
    top = [name for name in files if "/" not in name]
    in_src = sum(name.startswith("src/") for name in files)
    print(f"{len(files)} files in the Space folder: {', '.join(top)}")
    print(f"  plus src/ ({in_src} files)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--out",
        type=Path,
        help="build into this folder and keep it (default: a temporary folder)",
    )
    parser.add_argument("--upload", action="store_true", help="push to the Space")
    parser.add_argument(
        "--space-id",
        default=os.environ.get("HF_SPACE_ID", ""),
        help="the Space as owner/name (default: $HF_SPACE_ID)",
    )
    args = parser.parse_args(argv)

    if args.upload:
        # Check the inputs before doing any work, with messages that say
        # exactly what to fix.
        if args.space_id.count("/") != 1:
            parser.error("--upload needs --space-id OWNER/NAME (or $HF_SPACE_ID)")
        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            parser.error("--upload needs a Hugging Face write token in $HF_TOKEN")

    with tempfile.TemporaryDirectory() as tmp:
        folder = args.out or Path(tmp) / "space"
        files = build_space_folder(folder)
        _print_files(files)
        if not args.upload:
            print("Dry run: nothing uploaded (add --upload to deploy).")
            return 0
        secrets = secrets_from_env(os.environ)
        variables = space_variables(secrets)
        url = upload_space(
            folder, args.space_id, token, variables=variables, secrets=secrets
        )
        # Print only the secret NAMES, never their values.
        print(f"Space variables set: {', '.join(variables)}")
        print(f"Space secrets set: {', '.join(secrets) or 'none'}")
        print(f"Deployed. Hugging Face is now building the image: {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
