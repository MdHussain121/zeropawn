"""Regression tests for WP5a / S05-F11 and S05-F12 in python/cli/commands_puzzles.py.

- S05-F11: the MCTS row's vs_baseline delta subtracted the recorded *policy*
  solve-rate baseline from the MCTS solve rate (apples-to-oranges; MCTS search
  scores higher than raw policy by construction). Now like is compared with
  like, and the delta is omitted when no MCTS baseline exists.
- S05-F12: run_learn_puzzles never validated its numeric arguments, so
  e.g. --count -5 produced a 1-puzzle session reported as success.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from python.cli import commands_puzzles


# ── S05-F11 ────────────────────────────────────────────────────────────────


def _eval_args(tmp_path: Path) -> argparse.Namespace:
    dummy_ckpt = tmp_path / "best_model.pt"
    dummy_ckpt.write_bytes(b"dummy")
    dummy_puzzles = tmp_path / "puzzles.csv"
    dummy_puzzles.write_text("id,fen,moves,rating\n", encoding="utf-8")
    return argparse.Namespace(
        checkpoint=str(dummy_ckpt),
        device="cpu",
        puzzles_file=str(dummy_puzzles),
        mcts_puzzles=10,
        mcts_sims=10,
        search_mode="serial",
        batch_size=16,
        update_baseline=False,
        baseline=None,
        min_rating=None,
        max_rating=None,
        limit=None,
        threads=1,
    )


def _patch_eval_pipeline(monkeypatch):
    mock_evaluator = MagicMock()
    mock_evaluator.evaluate_policy.return_value = {"solved": 5, "total": 10, "solve_rate": 0.5}
    mock_evaluator.evaluate_mcts.return_value = {"solved": 6, "total": 10, "solve_rate": 0.6}
    monkeypatch.setattr("python.eval.puzzles.PuzzleEvaluator", lambda **kwargs: mock_evaluator)
    monkeypatch.setattr("python.eval.puzzles.load_puzzles", lambda p: [MagicMock()] * 10)
    monkeypatch.setattr(
        "python.cli.commands_puzzles.load_engine_model",
        lambda p, device=None: (MagicMock(), {"step": 1000}),
    )


def test_mcts_row_does_not_use_policy_baseline(tmp_path, monkeypatch, capsys):
    _patch_eval_pipeline(monkeypatch)
    monkeypatch.setattr("python.cli.commands_puzzles.get_baseline_for_model", lambda p: 50.0)
    monkeypatch.setattr(
        "python.cli.commands_puzzles._get_recorded_mcts_baseline", lambda p: None
    )

    rc = commands_puzzles.run_eval_puzzles(_eval_args(tmp_path))
    assert rc == 0
    out = capsys.readouterr().out
    # Policy row: policy 50.0 vs policy baseline 50.0 -> +0.00% is legitimate.
    assert "vs_baseline +0.00%" in out
    # MCTS 60.0 vs *policy* baseline 50.0 would print +10.00% (the bug).
    assert "+10.00%" not in out, (
        "MCTS solve rate must not be compared against the policy baseline"
    )
    assert "no MCTS baseline recorded" in out


def test_mcts_row_uses_recorded_mcts_baseline(tmp_path, monkeypatch, capsys):
    _patch_eval_pipeline(monkeypatch)
    monkeypatch.setattr("python.cli.commands_puzzles.get_baseline_for_model", lambda p: 50.0)
    monkeypatch.setattr(
        "python.cli.commands_puzzles._get_recorded_mcts_baseline", lambda p: 55.0
    )

    rc = commands_puzzles.run_eval_puzzles(_eval_args(tmp_path))
    assert rc == 0
    out = capsys.readouterr().out
    assert "vs_baseline +5.00%" in out and "baseline 55.0%" in out, (
        "MCTS delta must be computed against the recorded MCTS baseline"
    )


def test_mcts_baseline_lookup_by_sha_and_name(tmp_path, monkeypatch):
    from python.eval.baselines import get_baselines_file_path
    from python.common.hashio import sha256_file

    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"weights-bytes")
    sha = sha256_file(ckpt)

    baselines_file = tmp_path / "puzzle_baselines.json"
    monkeypatch.setattr(
        "python.eval.baselines.get_baselines_file_path", lambda: baselines_file
    )
    baselines_file.write_text(
        json.dumps({"model.pt": {"policy_rate": 40.0, "mcts_rate": 55.0, "sha256": sha}}),
        encoding="utf-8",
    )
    assert commands_puzzles._get_recorded_mcts_baseline(str(ckpt)) == pytest.approx(55.0)

    # Name match with a contradicting recorded sha must be rejected.
    baselines_file.write_text(
        json.dumps({"model.pt": {"mcts_rate": 99.0, "sha256": "deadbeef" * 8}}),
        encoding="utf-8",
    )
    assert commands_puzzles._get_recorded_mcts_baseline(str(ckpt)) is None

    # Full-sha key still matches.
    baselines_file.write_text(
        json.dumps({sha: {"mcts_rate": 61.5}}), encoding="utf-8"
    )
    assert commands_puzzles._get_recorded_mcts_baseline(str(ckpt)) == pytest.approx(61.5)


# ── S05-F12 ────────────────────────────────────────────────────────────────


def _learn_args(**overrides) -> argparse.Namespace:
    base = dict(
        puzzles_file="data/puzzles/tactics_train_300k.csv",
        checkpoint="models/whatever.pt",
        count=250,
        batch_size=16,
        lr=2e-5,
        anchor_ratio=0.5,
        min_rating=1200,
        max_rating=1800,
        output="models/checkpoints_rl/mistake_learned_latest.pt",
        benchmark=False,
        curriculum=False,
        start_rating=1000,
        end_rating=3000,
        sweet_spot=False,
        device="cpu",
        seed=None,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


@pytest.fixture
def forbid_model_load(monkeypatch):
    def _boom(*a, **kw):
        raise AssertionError("model must not be loaded when argument validation fails")

    monkeypatch.setattr(commands_puzzles, "load_engine_model", _boom)


@pytest.mark.parametrize(
    "overrides",
    [
        {"count": -5},
        {"count": 0},
        {"batch_size": 0},
        {"lr": -0.1},
        {"lr": 0.0},
        {"anchor_ratio": 1.5},
        {"anchor_ratio": -0.1},
        {"min_rating": 2000, "max_rating": 1500},
    ],
)
def test_learn_rejects_invalid_numerics_before_model_load(
    tmp_path, monkeypatch, forbid_model_load, overrides
):
    args = _learn_args(checkpoint=str(tmp_path / "nope.pt"), **overrides)
    rc = commands_puzzles.run_learn_puzzles(args)
    assert rc == 1, f"invalid args {overrides} must fail validation before any model load"


def test_learn_accepts_valid_numerics(tmp_path, monkeypatch):
    """Valid numerics must pass validation and proceed into the pipeline (the
    stubbed load raises a sentinel to mark how far execution got)."""

    class _ReachedModelLoad(RuntimeError):
        pass

    monkeypatch.setattr(
        commands_puzzles,
        "load_engine_model",
        lambda p, device=None: (_ for _ in ()).throw(_ReachedModelLoad()),
    )
    args = _learn_args()
    with pytest.raises(_ReachedModelLoad):
        commands_puzzles.run_learn_puzzles(args)
