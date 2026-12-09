"""Ensure every test file of the repository lives under ``tests/``.

The repository root must not hold stray test files.
``pyproject.toml`` sets ``testpaths = ["tests"]``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Documented root-level test files (user owned, awaiting relocation/deletion
#: confirmation). S6-12 (2026-11-02): the tuple previously named
#: ``test_loader.py`` / ``test_finetune_datasets.py``, which no longer exist
#: anywhere in the tree — a stale record. It is now empty: there are no
#: documented root-level test files, and any stray ``test_*.py`` appearing in
#: the root trips the skip-guard in ``test_every_test_file_lives_under_tests``
#: until it is relocated and documented here.
KNOWN_ROOT_TESTS: tuple[str, ...] = ()


def _root_level_tests() -> list[str]:
    """The test files of the repository root."""
    return sorted(path.name for path in REPO_ROOT.glob("test_*.py") if path.is_file())


def test_every_test_file_lives_under_tests():
    """No ``test_*.py`` may sit in the repository root (ZC-142)."""
    stray = _root_level_tests()
    assert stray == [], (
        f"The repository root holds stray test file(s) {stray}. "
        "Every test file must live under tests/."
    )


def test_the_known_root_tests_are_still_documented():
    """Every entry of KNOWN_ROOT_TESTS must correspond to reality (ZC-251).

    The set of root-level tests must strictly match KNOWN_ROOT_TESTS,
    and every entry in KNOWN_ROOT_TESTS must actually exist at repository root.
    """
    if not KNOWN_ROOT_TESTS:
        import pytest
        pytest.skip("KNOWN_ROOT_TESTS is empty; covered by test_every_test_file_lives_under_tests")
    stray = _root_level_tests()
    assert stray == list(KNOWN_ROOT_TESTS), (
        f"Mismatch between actual root tests {stray} and KNOWN_ROOT_TESTS {list(KNOWN_ROOT_TESTS)}"
    )

    for name in KNOWN_ROOT_TESTS:
        assert (REPO_ROOT / name).is_file(), (
            f"{name} is documented as a root level test file in KNOWN_ROOT_TESTS "
            "but does not exist at repo root."
        )
