"""Regression tests for audit finding S05-F01 (WP1).

``run_data_check_leakage`` assigned the exit code in a single loop where each
result OVERWROTE the previous value, so a FAIL (leakage detected) followed by a
BOUNDED or SKIPPED result was downgraded to exit 3 or 2 — and with
``--allow-bounded`` the function returned 0 (success) even though leakage had
been detected. That violates the function's own docstring contract.

Contract under test (severity-ordered, never maskable):
- any FAIL -> exit 1, regardless of later BOUNDED/SKIPPED results, and
  --allow-bounded must NEVER turn a FAIL (or SKIPPED) into 0;
- no FAIL: any SKIPPED -> exit 2; else any BOUNDED -> exit 3 (0 with
  --allow-bounded); all PASS -> exit 0.

The tests drive the REAL CLI handler; only the validation engine
(``check_split_integrity``) is stubbed to return controlled real
``CheckResult`` objects, since building real binary datasets for every case
would be disproportionate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from python.cli.commands_data import run_data_check_leakage
from python.data.dataset_validation import CheckResult, CheckStatus


@pytest.fixture
def split_dirs(tmp_path: Path) -> Path:
    (tmp_path / "train").mkdir()
    (tmp_path / "val").mkdir()
    return tmp_path


def _leakage_args(base: Path, *, allow_bounded: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        dir=str(base),
        train_dir=None,
        val_dir=None,
        test_dir=None,
        max_positions=None,
        allow_bounded=allow_bounded,
    )


def _run(monkeypatch, tmp_path: Path, statuses, *, allow_bounded: bool = False) -> int:
    """Drive the real handler with a controlled sequence of check results."""
    results = [
        CheckResult(name=f"check_{i}", status=status, detail=f"detail {i}")
        for i, status in enumerate(statuses)
    ]
    monkeypatch.setattr(
        "python.data.dataset_validation.check_split_integrity", lambda *a, **k: results
    )
    return run_data_check_leakage(_leakage_args(tmp_path, allow_bounded=allow_bounded))


def test_fail_then_bounded_is_not_downgraded(monkeypatch, split_dirs):
    """[FAIL, BOUNDED] used to end at exit 3 (incomplete) — must be 1."""
    assert _run(monkeypatch, split_dirs, [CheckStatus.FAIL, CheckStatus.BOUNDED]) == 1


def test_fail_then_bounded_allow_bounded_still_fails(monkeypatch, split_dirs):
    """The headline masking: [FAIL, BOUNDED] + --allow-bounded returned 0."""
    assert (
        _run(
            monkeypatch,
            split_dirs,
            [CheckStatus.FAIL, CheckStatus.BOUNDED],
            allow_bounded=True,
        )
        == 1
    )


def test_fail_then_skipped_is_not_downgraded(monkeypatch, split_dirs):
    """[FAIL, SKIPPED] used to end at exit 2 — must be 1."""
    assert _run(monkeypatch, split_dirs, [CheckStatus.FAIL, CheckStatus.SKIPPED]) == 1


def test_fail_alone_exits_1(monkeypatch, split_dirs):
    assert _run(monkeypatch, split_dirs, [CheckStatus.FAIL]) == 1


def test_fail_wins_over_later_pass(monkeypatch, split_dirs):
    assert (
        _run(monkeypatch, split_dirs, [CheckStatus.FAIL, CheckStatus.PASS, CheckStatus.PASS])
        == 1
    )


def test_skipped_then_bounded_prefers_skipped(monkeypatch, split_dirs):
    """Without a FAIL, a skipped check (2) outranks a bounded scan (3)."""
    assert (
        _run(monkeypatch, split_dirs, [CheckStatus.BOUNDED, CheckStatus.SKIPPED]) == 2
    )


def test_skipped_alone_exits_2(monkeypatch, split_dirs):
    assert _run(monkeypatch, split_dirs, [CheckStatus.SKIPPED]) == 2


def test_bounded_alone_exits_3(monkeypatch, split_dirs):
    assert _run(monkeypatch, split_dirs, [CheckStatus.BOUNDED]) == 3


def test_bounded_with_allow_bounded_exits_0(monkeypatch, split_dirs):
    """--allow-bounded only ever accepts a scan that has no FAIL/SKIPPED."""
    assert (
        _run(monkeypatch, split_dirs, [CheckStatus.BOUNDED], allow_bounded=True) == 0
    )


def test_all_pass_exits_0(monkeypatch, split_dirs):
    assert (
        _run(monkeypatch, split_dirs, [CheckStatus.PASS, CheckStatus.PASS]) == 0
    )


def test_missing_split_dirs_exit_2(tmp_path):
    """Unchanged fail-closed behavior for missing data (no stubbing)."""
    args = argparse.Namespace(
        dir=str(tmp_path / "does_not_exist"),
        train_dir=None,
        val_dir=None,
        test_dir=None,
        max_positions=None,
        allow_bounded=True,
    )
    assert run_data_check_leakage(args) == 2
