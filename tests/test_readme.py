"""Offline checks for the project README (WP-A2).

The tests read ``README.md`` only. They do not train a model, touch the
network, or write anywhere.
"""

from __future__ import annotations

import re
from pathlib import Path

from src.run_experiment import build_parser

REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"

#: Every section required by docs/NEXT_PLAN.md (WP-A2).
REQUIRED_HEADINGS = (
    "## Summary and paper",
    "## Setup",
    "## Data",
    "## Running experiments",
    "## Reproducing the tables",
    "## Demo",
    "## Output layout",
    "## Academic integrity",
    "## Status",
    "## Repository layout",
)

#: A path token under one of these prefixes must exist on disk. Results paths
#: are excluded because they are generated; the plan only names these prefixes.
PATH_PREFIXES = ("src/", "scripts/", "docs/", "data/", "tests/")

INLINE_CODE = re.compile(r"`([^`\n]+)`")
FLAG = re.compile(r"--[A-Za-z][A-Za-z0-9-]*")


def _readme() -> str:
    """Return the README text."""
    return README_PATH.read_text(encoding="utf-8")


def _strip_fenced_blocks(text: str) -> str:
    """Return ``text`` with triple-backtick fenced blocks removed.

    Paths are only checked when they are written as inline code, so a layout
    tree or a shell block with placeholders is not mistaken for a path claim.
    """
    kept: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            kept.append(line)
    return "\n".join(kept)


def _inline_tokens(text: str) -> list[str]:
    """Return every inline code span in ``text`` (outside fenced blocks)."""
    return [token.strip() for token in INLINE_CODE.findall(text)]


def test_each_required_section_heading_exists():
    """Every required section heading is present as its own line."""
    lines = {line.strip() for line in _readme().splitlines()}
    missing = [heading for heading in REQUIRED_HEADINGS if heading not in lines]
    assert not missing, f"missing README section headings: {missing}"


def test_backticked_paths_exist_on_disk():
    """Inline paths under the documented prefixes exist in the repository."""
    tokens = _inline_tokens(_strip_fenced_blocks(_readme()))
    missing: list[str] = []
    for token in tokens:
        if not token.startswith(PATH_PREFIXES):
            continue
        # A span with spaces is a command fragment, not a single path claim.
        if any(char.isspace() for char in token):
            continue
        candidate = REPO_ROOT / token.rstrip("/")
        if not candidate.exists():
            missing.append(token)
    assert not missing, f"README refers to missing paths: {missing}"


def test_every_flag_in_readme_exists_in_the_parser():
    """Every ``--flag`` shown in the README is accepted by build_parser()."""
    help_text = build_parser().format_help()
    flags = sorted(set(FLAG.findall(_readme())))
    missing = [flag for flag in flags if flag not in help_text]
    assert not missing, f"README shows flags not in build_parser(): {missing}"
