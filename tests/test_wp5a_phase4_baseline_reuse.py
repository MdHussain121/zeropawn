"""Regression tests for WP5a / S16-F02: the ZC-142 "reuse the recorded Cycle-0
baseline on resume of the same model" feature was dead code.

``_current_model_sha()`` hashed ``self._last_saved_ckpt_path``, an attribute
that is "" until the first ``run_eval_cycle`` of *this* process assigns it.
``_find_recorded_baseline`` runs at startup (before any eval cycle), so the
sha was always "unknown" and every resume re-ran the full baseline eval the
feature exists to skip. Before the first save of a resumed run, the live
weights are exactly the resumed checkpoint's weights, so the resume source
must be used for provenance hashing.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from scripts.run_phase4_rl import Phase4Orchestrator


def _bare_orchestrator() -> Phase4Orchestrator:
    return object.__new__(Phase4Orchestrator)


def _write_eval_row(path: Path, *, total_games: int, sha: str):
    headers = [f"col{i}" for i in range(35)]
    headers[5] = "puzzle_solve_rate"
    headers[13] = "match_total_games"
    headers[17] = "invalid"
    headers[21] = "model_sha256"
    headers[24] = "partial"
    row = ["0"] * 35
    row[5] = "0.61"
    row[13] = str(total_games)
    row[17] = "0"
    row[21] = sha
    row[24] = "0"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerow(row)


def test_current_model_sha_falls_back_to_resumed_checkpoint(tmp_path):
    from python.model.checkpoint_registry import compute_sha256

    ckpt = tmp_path / "resumed_ckpt.pt"
    ckpt.write_bytes(b"fake-checkpoint-bytes-for-zc142-probe")
    expected = compute_sha256(ckpt)[:16]

    orch = _bare_orchestrator()
    orch._last_saved_ckpt_path = ""  # pre-save state at run() startup
    orch._resumed_from = str(ckpt)

    assert orch._current_model_sha() == expected, (
        "before the first save of a resumed run, provenance sha must come from "
        "the resumed checkpoint (the exact weights being evaluated)"
    )


def test_current_model_sha_prefers_saved_checkpoint(tmp_path):
    from python.model.checkpoint_registry import compute_sha256

    saved = tmp_path / "saved_this_run.pt"
    saved.write_bytes(b"bytes-of-this-runs-saved-checkpoint")
    expected = compute_sha256(saved)[:16]

    orch = _bare_orchestrator()
    orch._last_saved_ckpt_path = str(saved)
    orch._resumed_from = str(tmp_path / "older_resumed.pt")
    (tmp_path / "older_resumed.pt").write_bytes(b"other-bytes")

    assert orch._current_model_sha() == expected


def test_zc142_baseline_reuse_is_live_on_resume(tmp_path):
    ckpt = tmp_path / "resumed_ckpt.pt"
    ckpt.write_bytes(b"fake-checkpoint-bytes-for-zc142-probe")
    from python.model.checkpoint_registry import compute_sha256

    sha = compute_sha256(ckpt)[:16]

    orch = _bare_orchestrator()
    orch.eval_csv_path = tmp_path / "eval_history.csv"
    _write_eval_row(orch.eval_csv_path, total_games=100, sha=sha)
    # Startup state: nothing saved by this process yet, resuming a checkpoint.
    orch._last_saved_ckpt_path = ""
    orch._resumed_from = str(ckpt)

    assert orch._find_recorded_baseline(100, is_resuming=True) == pytest.approx(0.61), (
        "ZC-142: resuming the exact model that recorded the baseline must reuse "
        "the recorded Cycle-0 baseline instead of re-running the full eval"
    )
    # A different model's checkpoint must still not donate its baseline.
    other = tmp_path / "other.pt"
    other.write_bytes(b"different-weights")
    orch._resumed_from = str(other)
    assert orch._find_recorded_baseline(100, is_resuming=True) is None
