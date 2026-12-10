"""Keep the README, the user guide and the case study true as the code changes
(Steps 8.3a and 8.4).

Documentation rots silently: a file is renamed, a command is dropped, a report
is regenerated, and nothing fails. These tests treat the docs like code, so a
broken link or an outdated number turns CI red instead of misleading a reader.
"""

import json
import re
import shlex
from pathlib import Path

import pytest

from notetaker.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", ROOT / "docs" / "usage.md", ROOT / "docs" / "case-study.md"]
# Documents that show the search results table, checked against the report.
RESULT_TABLE_DOCS = [ROOT / "README.md", ROOT / "docs" / "case-study.md"]

# Run every test below once per document, labelled with the file's name.
each_doc = pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)


def split_code(text: str) -> tuple[str, list[str]]:
    """Split Markdown into (prose, [bash blocks]).

    A fence line starts with ```. We walk line by line because a "#" inside a
    bash block is a comment, while the same "#" in prose is a heading.
    """
    prose, blocks, current, language = [], [], [], None
    for line in text.splitlines():
        if line.startswith("```"):
            if language is None:  # opening fence
                language = line[3:].strip()
                current = []
            else:  # closing fence
                if language == "bash":
                    blocks.append("\n".join(current))
                language = None
        elif language is None:
            prose.append(line)
        else:
            current.append(line)
    assert language is None, "a code fence is never closed"
    return "\n".join(prose), blocks


def heading_anchors(text: str) -> set[str]:
    """The #fragment GitHub makes for each heading: lowercase, punctuation
    removed, spaces turned into hyphens."""
    prose, _ = split_code(text)
    titles = re.findall(r"^#+ (.+)$", prose, flags=re.M)
    return {re.sub(r"[^\w\- ]", "", t.lower()).replace(" ", "-") for t in titles}


def notetaker_commands(text: str) -> list[list[str]]:
    """Every `notetaker ...` command in the bash blocks, as argument lists."""
    commands = []
    for block in split_code(text)[1]:
        # A trailing backslash means "continues on the next line".
        for line in re.sub(r"\\\n\s*", " ", block).splitlines():
            # shlex splits like a shell would: it keeps "quoted text" whole
            # and, with comments=True, drops everything after a #.
            words = shlex.split(line, comments=True)
            if words and words[0] == "notetaker":
                commands.append(words[1:])
    return commands


@each_doc
def test_relative_links_point_at_real_files_and_headings(doc):
    prose, _ = split_code(doc.read_text(encoding="utf-8"))
    links = re.findall(r"\]\(([^)\s]+)\)", prose)
    links = [x for x in links if not x.startswith(("http://", "https://"))]
    assert links
    broken = []
    for link in links:
        path, _, fragment = link.partition("#")
        target = (doc.parent / path).resolve() if path else doc
        ok = target.exists()
        if ok and fragment:
            ok = fragment in heading_anchors(target.read_text(encoding="utf-8"))
        if not ok:
            broken.append(link)
    assert broken == []


@each_doc
def test_every_notetaker_command_is_accepted_by_the_cli(doc, tmp_path, monkeypatch):
    # The CLI checks that a model folder exists while it reads the arguments.
    # So we work in a temporary folder and put empty stand-ins there for the
    # exported models the docs mention.
    monkeypatch.chdir(tmp_path)
    for precision in ("int8", "float32"):
        folder = tmp_path / "models" / f"whisper-small-lora-ct2-{precision}"
        folder.mkdir(parents=True)
        (folder / "model.bin").write_bytes(b"")
        (folder / "config.json").write_text("{}", encoding="utf-8")

    # parse_args only reads the arguments; it does not run the command. On a
    # bad flag argparse raises SystemExit, which we turn into a clear message.
    commands = notetaker_commands(doc.read_text(encoding="utf-8"))
    assert commands
    rejected = []
    for args in commands:
        try:
            build_parser().parse_args(args)
        except SystemExit:
            rejected.append(" ".join(args))
    assert rejected == []


@each_doc
def test_docs_have_no_em_dashes(doc):
    assert "—" not in doc.read_text(encoding="utf-8")


@pytest.mark.parametrize("doc", RESULT_TABLE_DOCS, ids=lambda p: p.name)
def test_search_results_tables_match_the_report(doc):
    report = json.loads((ROOT / "reports" / "hybrid.json").read_text(encoding="utf-8"))
    runs = {
        r["settings"]["retriever"]: r
        for r in report["runs"]
        if r["settings"]["max_words"] == 120
    }
    # Table row label -> the report entry that holds its numbers.
    sources = {
        "Random order": runs["vector"]["chance"],
        "Word hashing (baseline)": runs["vector"],
        "BM25": runs["bm25"],
        "Hashing + BM25 (rank fusion)": runs["hybrid"],
    }

    rows = {}
    for line in doc.read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            label, *cells = [c.strip().strip("*") for c in line.strip("|").split("|")]
            rows[label] = cells

    for label, run in sources.items():
        expected = [run["recall"]["1"], run["recall"]["5"], run["mrr"]]
        # abs=0.00051: the report stores 4 decimals and the docs show 3, so
        # rounding alone can move a value by half of the last digit shown.
        shown = [float(x) for x in rows[label]]
        assert shown == pytest.approx(expected, abs=0.00051), label


def test_readme_module_table_lists_real_modules():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    modules = re.findall(r"`(\w+\.py)`", readme)
    assert modules
    missing = [m for m in modules if not (ROOT / "src" / "notetaker" / m).exists()]
    assert missing == []
