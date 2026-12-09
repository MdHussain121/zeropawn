"""Regression tests for WP5 eval & bench medium findings (S17/S18)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from python.constants import NUM_ACTIONS, PLANES_SHAPE


class _DummyBuffer:
    def __init__(self) -> None:
        self.positions = []
        self.total_added = 0

    def add_positions(self, positions) -> None:
        self.positions.extend(positions)
        self.total_added += len(positions)

    def __len__(self) -> int:
        return len(self.positions)


def test_s17_f02_measure_model_lag_seed_replay_buffer_preserves_uint8_and_skips_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S17-F02: seed_replay_buffer must read uint8 outcomes and skip masked/invalid rows."""
    import scripts.measure_model_lag as mml

    train_dir = tmp_path / "data" / "dataset_training" / "train"
    train_dir.mkdir(parents=True)

    # 6 rows: 3 valid (Win=0, Draw=1, Loss=2), 1 masked (255), 2 invalid moves (-1, NUM_ACTIONS)
    n = 6
    planes = np.zeros((n, *PLANES_SHAPE), dtype=np.float32)
    for i in range(n):
        planes[i, 0, 0, 0] = float(i + 1)
    moves = np.array([12, 34, 56, 78, -1, NUM_ACTIONS], dtype=np.int16)
    outcomes = np.array([0, 1, 2, 255, 0, 0], dtype=np.uint8)

    planes.tofile(train_dir / "planes.bin")
    moves.tofile(train_dir / "moves.bin")
    outcomes.tofile(train_dir / "outcomes.bin")

    monkeypatch.chdir(tmp_path)
    buf = _DummyBuffer()
    mml.seed_replay_buffer(buf, num_positions=10)

    # Only the 3 valid rows should be added; no fabricated labels.
    assert len(buf.positions) == 3
    assert [p.outcome for p in buf.positions] == [0, 1, 2]
    assert [int(np.argmax(p.visits)) for p in buf.positions] == [12, 34, 56]
    assert all(p.visits[0] == 0.0 for p in buf.positions)


def test_s17_f03_ab_bench_does_not_mark_failed_or_timeout_as_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S17-F03: failed or timed-out runs must not write AB_DONE.json and must be retried."""
    import scripts.ab_bench as ab

    out_dir = tmp_path / "ab"
    calls = {"n": 0}

    def fake_run_fail(*args, **kwargs):
        calls["n"] += 1
        return subprocess.CompletedProcess(args=args[0], returncode=1, stdout="", stderr="boom")

    monkeypatch.setattr(ab.subprocess, "run", fake_run_fail)
    rec1 = ab.run_one(out_dir, "pair-A1", {})
    assert "summary_error" in rec1
    assert not (out_dir / "pair-A1" / "AB_DONE.json").exists()
    assert (out_dir / "pair-A1" / "AB_FAILED.json").exists()

    # Subsequent call must retry and succeed once subprocess succeeds
    def fake_run_ok(*args, **kwargs):
        calls["n"] += 1
        rundir = out_dir / "pair-A1"
        (rundir / "selfplay_summary.json").write_text(
            json.dumps({"trial_summaries": [{"sims_per_sec": 123.4}]}), encoding="utf-8"
        )
        (rundir / "selfplay_trial_1.csv").write_text("phase,val\ncounted,1\n", encoding="utf-8")
        return subprocess.CompletedProcess(args=args[0], returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(ab.subprocess, "run", fake_run_ok)
    rec2 = ab.run_one(out_dir, "pair-A1", {})
    assert calls["n"] == 2
    assert rec2["summary"]["sims_per_sec"] == 123.4
    assert (out_dir / "pair-A1" / "AB_DONE.json").exists()

    # Timeout in main() must also not write AB_DONE.json
    monkeypatch.setattr(ab, "plan", lambda: [("timeout-A1", {})])
    monkeypatch.setattr(
        ab.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd="x", timeout=1)),
    )
    monkeypatch.setattr(sys, "argv", ["ab_bench.py", "--out-dir", str(out_dir), "--chunk", "all"])
    ab.main()
    assert not (out_dir / "timeout-A1" / "AB_DONE.json").exists()
    assert (out_dir / "timeout-A1" / "AB_FAILED.json").exists()


def test_s18_f03_cap_policy_rejects_unimplemented_values(tmp_path: Path) -> None:
    """S18-F03: MatchRunner and run_calibrated_baseline only accept exclude/draw cap policies."""
    import torch.nn as nn
    from python.eval.match_runner import MatchRunner

    epd = tmp_path / "openings.epd"
    epd.write_text("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n", encoding="utf-8")
    dummy_sf = tmp_path / "stockfish.exe"
    dummy_sf.write_text("", encoding="utf-8")
    dummy_model = nn.Linear(1, 1)

    for bad_policy in ("loss", "adjudicate", "invalid"):
        with pytest.raises(ValueError, match="cap_policy"):
            MatchRunner(
                model=dummy_model,
                device="cpu",
                stockfish_path=dummy_sf,
                openings_path=epd,
                use_book=False,
                cap_policy=bad_policy,
            )

    # CLI parser in run_calibrated_baseline must also reject unimplemented policies
    proc = subprocess.run(
        [sys.executable, "scripts/run_calibrated_baseline.py", "--cap-policy", "loss"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    assert "invalid choice" in proc.stderr.lower()


def test_s18_f04_head_to_head_excludes_engine_failure_pairs() -> None:
    """S18-F04: pairs with outcome_class=='engine_failure' must be excluded from paired analysis."""
    import scripts.run_head_to_head as h2h

    pairs_results = {
        # Normal pair: A wins as white, draws as black -> included (1.0, 0.5)
        0: [(True, "win", "decisive"), (False, "draw", "genuine_draw")],
        # Forfeit pair: A loses via engine_failure -> must be excluded
        1: [(True, "loss", "engine_failure"), (False, "win", "decisive")],
        # Capped pair -> must be excluded
        2: [(True, "capped", "capped"), (False, "loss", "decisive")],
        # Incomplete pair -> ignored
        3: [(True, "win", "decisive")],
    }
    pair_scores, excluded_pairs = h2h.build_pair_scores(pairs_results)
    assert pair_scores == [(1.0, 0.5)]
    assert excluded_pairs == 2


def test_s18_f06_fetch_tactics_respects_custom_rating_band(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S18-F06: bin_index and fetch_tactics must derive bins from min_rating/max_rating."""
    import io
    import zstandard
    import scripts.fetch_tactics as ft

    # Custom band completely outside DEFAULT_BINS (1100-2400)
    assert ft.bin_index(900, 800, 1050) is not None
    assert ft.bin_index(2600, 2400, 2800) is not None

    with pytest.raises(ValueError, match="min_rating"):
        ft.fetch_tactics(tmp_path / "bad.csv", target_count=10, min_rating=1800, max_rating=1200)

    # 10 puzzles spread across [800, 1050] with distinct themes so MAX_THEME_SHARE (12% -> 1) allows all
    puzzles = [
        (810, "fork"),
        (870, "pin"),
        (890, "skewer"),
        (930, "deflection"),
        (950, "attraction"),
        (970, "clearance"),
        (990, "discoveredAttack"),
        (1005, "doubleCheck"),
        (1025, "backRankMate"),
        (1045, "smotheredMate"),
    ]
    rows_str = "\n".join(
        f"p{i},fen{i},e2e4,{r},60,80,100,{t},u{i},," for i, (r, t) in enumerate(puzzles)
    )
    csv_text = (
        "PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags,DailyDate\n"
        + rows_str
        + "\n"
    )
    compressed = zstandard.ZstdCompressor().compress(csv_text.encode("utf-8"))

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(ft.urllib.request, "urlopen", lambda *a, **kw: _FakeResp(compressed))
    out_csv = tmp_path / "tactics.csv"
    ft.fetch_tactics(out_csv, target_count=10, min_rating=800, max_rating=1050)
    lines = out_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 11  # header + 10 puzzles


def test_s18_f11_verify_parity_uci_and_launchers_return_false_without_assert_or_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S18-F11: verify_uci and verify_launchers must return (False, msg) on failure/timeout."""
    import scripts.verify_parity as vp

    monkeypatch.setattr(vp, "BEFORE_DIR", tmp_path / "before")
    monkeypatch.setattr(vp, "AFTER_DIR", tmp_path / "after")
    (tmp_path / "after").mkdir()

    seen_timeouts = []

    def fake_bad_uci(*args, **kwargs):
        seen_timeouts.append(kwargs.get("timeout"))
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout=b"id name ZeroPawn\n",  # missing uciok/readyok/bestmove/options
            stderr=b"",
        )

    monkeypatch.setattr(vp.subprocess, "run", fake_bad_uci)
    ok, msg = vp.verify_uci()
    assert ok is False
    assert "uciok" in msg
    assert seen_timeouts[-1] is not None and seen_timeouts[-1] > 0

    def fake_timeout(*args, **kwargs):
        seen_timeouts.append(kwargs.get("timeout"))
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=kwargs.get("timeout", 1))

    monkeypatch.setattr(vp.subprocess, "run", fake_timeout)
    ok_uci_to, msg_uci_to = vp.verify_uci()
    assert ok_uci_to is False
    assert "timed out" in msg_uci_to.lower()

    ok_l_to, msg_l_to = vp.verify_launchers()
    assert ok_l_to is False
    assert "timed out" in msg_l_to.lower()
    assert seen_timeouts[-1] is not None and seen_timeouts[-1] > 0


def test_s18_f13_setup_env_ps1_parses_and_builds_candidate_dirs() -> None:
    """S18-F13: scripts/setup_env.ps1 must be valid PowerShell without statement-comma syntax."""
    ps1 = Path("scripts/setup_env.ps1").resolve()
    text = ps1.read_text(encoding="utf-8")
    assert "}," not in text

    cmd = (
        "$errors = $null; "
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{ps1}', [ref]$null, [ref]$errors); "
        "if ($errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_.Message }; exit 1 }; "
        f"$env:LOCALAPPDATA = ''; . '{ps1}' | Out-Null; "
        "if ($candidateDirs.Count -ne 2) { Write-Error ('Expected 2 dirs, got ' + $candidateDirs.Count); exit 1 }"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", cmd],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"PowerShell error:\n{proc.stderr}"


def test_s18_f16_run_all_baseline_uses_models_tree_and_fails_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S18-F16: run_all_baseline must use models/ paths and fail fast if checkpoints are missing."""
    rab_src = Path("scripts/run_all_baseline.py").read_text(encoding="utf-8")
    rcb_src = Path("scripts/run_calibrated_baseline.py").read_text(encoding="utf-8")
    assert "data/models/" not in rab_src
    assert "data/models/" not in rcb_src

    import scripts.run_all_baseline as rab

    assert all(ckpt.startswith("models/checkpoints_") for ckpt, _ in rab.JOBS)
    monkeypatch.setattr(rab, "ROOT", tmp_path)
    log_path = tmp_path / "runs" / "baseline" / "chain.log"
    monkeypatch.setattr(rab, "LOG", log_path)
    called = []
    monkeypatch.setattr(rab.subprocess, "run", lambda *a, **kw: called.append(a))

    rc = rab.main()
    assert rc != 0
    assert called == []
    assert "CHAIN_DONE" not in log_path.read_text(encoding="utf-8")







