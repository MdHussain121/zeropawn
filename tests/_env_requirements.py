"""Skips for tests whose input is a gitignored, externally produced artifact.

``.gitignore`` excludes ``data/`` (opening suites, PGN corpora, certified puzzle
sets) and the Syzygy table directories, so a fresh checkout contains none of
them. A test that cannot construct its input must skip honestly instead of
failing on missing external input, and must never fabricate certified data.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

PUZZLE_CSV = ROOT / "data" / "puzzles" / "eval_certified_1200_1800.csv"
SYZYGY_DIR = ROOT / "data" / "syzygy"
OPENING_SUITE = ROOT / "data" / "openings" / "eval_openings_50.epd"


def require_opening_suite() -> None:
    """Skip when the 50-opening benchmark suite has not been generated here.

    ``data/`` is gitignored; ``scripts/generate_openings.py`` recreates the
    suite deterministically, so a checkout that never ran it has no suite.
    """
    if not OPENING_SUITE.is_file():
        pytest.skip(
            "opening suite missing: data/openings/eval_openings_50.epd is gitignored; "
            "generate it with scripts/generate_openings.py"
        )


def require_puzzle_csv() -> None:
    """Skip when the certified puzzle set is absent (gitignored, external)."""
    if not PUZZLE_CSV.is_file():
        pytest.skip(
            "certified puzzle set missing: data/puzzles/eval_certified_1200_1800.csv is "
            "gitignored and produced by the puzzle certification pipeline"
        )


def require_syzygy_tables() -> None:
    """Skip when no Syzygy tablebase files are installed locally."""
    if not SYZYGY_DIR.is_dir() or not any(SYZYGY_DIR.rglob("*.rtbw")):
        pytest.skip(
            "Syzygy tablebases missing: data/syzygy contains no .rtbw files "
            "(multi-gigabyte external download, gitignored)"
        )
