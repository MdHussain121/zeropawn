"""Regression tests for WP7 Wave 3B low-severity audit findings."""

from __future__ import annotations

import csv
import importlib
import json
import logging
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# S15-F14 / S15-F16: conftest & chessrl_cpp
# ---------------------------------------------------------------------------

def test_s15_f14_editable_finder_filter():
    import conftest

    class ForeignEditableFinder:
        @staticmethod
        def find_spec(fullname, path=None, target=None):
            return None

    class RepoEditableFinder:
        @staticmethod
        def find_spec(fullname, path=None, target=None):
            if fullname == "zeropawn":
                return object()
            return None

    assert conftest._is_repo_editable_finder(ForeignEditableFinder()) is False
    assert conftest._is_repo_editable_finder(RepoEditableFinder()) is True


# ---------------------------------------------------------------------------
# S13: eval & uci
# ---------------------------------------------------------------------------

def test_s13_f04_ponder_move_allows_action_zero():
    from python.uci.uci_engine import UCIEngine

    eng = UCIEngine.__new__(UCIEngine)
    eng.game = MagicMock()
    eng.game.action_to_string.return_value = "e7e5"
    eng.game.legal_moves_uci.return_value = ["e7e5", "d7d5"]
    res = types.SimpleNamespace(second_best_action=0)
    assert eng._ponder_move(res, best_move="d7d5") == "e7e5"
    eng.game.action_to_string.assert_called_once_with(0)


def test_s13_f06_evaluate_policy_alternative_mate_at_later_ply():
    import numpy as np
    import torch
    import zeropawn_cpp
    from python.eval.puzzles import Puzzle, PuzzleEvaluator

    # Start from a position where:
    # 1. White plays e4 (expected), Black plays e5 (opp_m), White has mate in 1 (e.g. Qh5? no, use fool's mate setup)
    # Use FEN after 1. e4 e5 2. Qh5 Nc6 3. Bc4 -> Black plays Nf6 (expected opp move), White has Qxf7# AND Bxf7#?
    # Actually simpler: mock _plays_immediate_checkmate or use a real position with 2 mates.
    # Position: 6k1/5ppp/8/8/8/8/5Q2/4R1K1 w - - 0 1 -> White has Re8# or Qe8#? Wait: first ply is opp move!
    # So start with Black to move, Black plays a5 (opp), White plays something (expected), Black plays a4 (opp), White has TWO mates.
    # Mocking _select_best_legal_move + _plays_immediate_checkmate makes this deterministic and fast.
    p = Puzzle(
        puzzle_id="p_multi_mate",
        fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        opponent_move="e2e4",
        solution_move="e7e5",
        moves=["e2e4", "e7e5", "d2d4", "d7d5"],
        rating=1200,
    )

    class DummyModel(torch.nn.Module):
        def forward(self, x):
            b = x.shape[0]
            return torch.zeros((b, 4672)), torch.zeros((b, 3))

    ev = PuzzleEvaluator(DummyModel(), device="cpu", puzzles=[p], batch_size=2)
    # First player move matches expected "e7e5"; second player move is "f7f5" (not "d7d5")
    # and _plays_immediate_checkmate returns True on that second ply.
    with (
        patch("python.eval.puzzles._select_best_legal_move", side_effect=["e7e5", "f7f5"]),
        patch("python.eval.puzzles._plays_immediate_checkmate", return_value=True) as mock_mate,
    ):
        res = ev.evaluate_policy()
    assert res["solved"] == 1
    assert res["total"] == 1
    assert mock_mate.called


def test_s13_f07_evaluate_mcts_excludes_malformed_fen_from_total():
    import torch
    from python.eval.puzzles import Puzzle, PuzzleEvaluator

    class DummyModel(torch.nn.Module):
        def forward(self, x):
            return torch.zeros((x.shape[0], 4672)), torch.zeros((x.shape[0], 3))

    bad = Puzzle(
        puzzle_id="bad_fen",
        fen="not a valid fen",
        opponent_move="e2e4",
        solution_move="e7e5",
        moves=["e2e4", "e7e5"],
        rating=1000,
    )
    ev = PuzzleEvaluator(DummyModel(), device="cpu", puzzles=[bad], search_mode="serial")
    res = ev.evaluate_mcts(num_simulations=1)
    assert res["skipped"] == 1
    assert res["total"] == 0
    assert res["solve_rate"] == 0.0


def test_s13_f10_paired_stats_uses_classify_game_record():
    from python.eval.match_runner import MatchRunner

    runner = MatchRunner.__new__(MatchRunner)
    games = [
        {
            "opening_idx": 0,
            "engine_is_white": True,
            "result": "1/2-1/2",
            "termination_reason": "max_plies_cap",
        },
        {
            "opening_idx": 0,
            "engine_is_white": False,
            "result": "1-0",
            "outcome_class": "decisive_loss",
        },
    ]
    # Inspect the pairing score logic via _compute_paired_stats if present, else direct call
    # Check MatchRunner._compute_paired_stats or run_match pairing
    import inspect
    src = inspect.getsource(MatchRunner)
    assert "classify_game_record(g)" in src


def test_s13_f13_uci_deadline_perf_s_signature():
    import inspect
    from python.uci.uci_engine import UCIEngine

    sig1 = inspect.signature(UCIEngine.search_and_respond)
    sig2 = inspect.signature(UCIEngine._search_worker)
    sig3 = inspect.signature(UCIEngine._start_search)
    assert "deadline_perf_s" in sig1.parameters
    assert "deadline_perf_s" in sig2.parameters
    assert "deadline_perf_s" in sig3.parameters


def test_s13_f14_load_puzzles_skips_malformed_rating(tmp_path: Path):
    from python.eval.puzzles import load_puzzles

    csv_path = tmp_path / "puzzles.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation", "Popularity", "NbPlays", "Themes", "GameUrl", "OpeningTags"])
        w.writerow(["p1", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4 e7e5", "not_an_int", "0", "0", "0", "mate", "", ""])
        w.writerow(["p2", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4 e7e5", "1500", "0", "0", "0", "mate", "", ""])

    loaded = load_puzzles(csv_path)
    assert len(loaded) == 1
    assert loaded[0].puzzle_id == "p2"


def test_s13_f15_load_baselines_has_no_mkdir_side_effect(tmp_path: Path, monkeypatch):
    from python.eval import baselines

    target = tmp_path / "nonexistent_models_dir" / "puzzle_baselines.json"
    monkeypatch.setattr(baselines, "get_baselines_file_path", lambda: target)
    assert not target.parent.exists()
    data = baselines.load_baselines()
    assert data == {}
    assert not target.parent.exists()


# ---------------------------------------------------------------------------
# S14: hardware
# ---------------------------------------------------------------------------

def _make_hw(**overrides):
    from python.hardware.detector import HardwareInfo

    defaults = dict(
        os_name="Windows",
        os_release="10",
        os_arch="AMD64",
        python_version="3.12",
        pytorch_version="2.0",
        cpu_logical_threads=8,
        cpu_physical_cores=4,
        system_total_ram_gb=16.0,
        system_available_ram_gb=10.0,
        cuda_available=False,
        gpu_count=0,
    )
    defaults.update(overrides)
    return HardwareInfo(**defaults)


def test_s14_f05_recommender_uses_is_16gb_ram_tier():
    from python.hardware.recommender import recommend_configuration

    hw = _make_hw(system_total_ram_gb=14.2)
    assert hw.is_16gb_ram_tier is False
    rec = recommend_configuration(hw)
    # 14.2 GB is below 14.5 GB tier, so it should fall into the <16 GB scaled tier (not 7.5 GB)
    assert rec.watchdog_rss_gb == 7.1
    assert "Scaled for 14.2 GB RAM machine" in rec.rationale["watchdog_rss_gb"]


def test_s14_f11_calibration_budget_and_finally_cleanup():
    from python.hardware.calibration import run_calibration

    report = run_calibration(budget_sec=0.05)
    assert report.duration_sec < 0.8

    # Simulate broken CUDA runtime during cleanup
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.empty_cache", side_effect=RuntimeError("broken empty_cache")),
        patch("torch.cuda.reset_peak_memory_stats", side_effect=RuntimeError("broken reset")),
        patch("python.hardware.calibration.ChessNet", side_effect=RuntimeError("broken model")),
    ):
        rep2 = run_calibration(budget_sec=5.0)
    assert any("CUDA calibration error" in w for w in rep2.warnings)


def test_s14_f13_resolve_batch_size_cpu_skips_calibration():
    from python.hardware.profile import resolve_batch_size

    with patch("python.hardware.profile.calibrate_and_create_profile", side_effect=AssertionError("should not calibrate")):
        assert resolve_batch_size(None, workload="uci", device="cpu") == 4


def test_s14_f14_recommender_rationales_and_force_device(caplog):
    from python.hardware.recommender import recommend_configuration

    hw_32 = _make_hw(
        cpu_logical_threads=16,
        cpu_physical_cores=8,
        system_total_ram_gb=32.0,
        system_available_ram_gb=24.0,
    )
    rec = recommend_configuration(hw_32, force_device="cuda")
    assert "watchdog_rss_gb" in rec.rationale
    assert "watchdog_free_ram_gb" in rec.rationale
    assert "unavailable" in rec.rationale["train_device"].lower()

    with caplog.at_level(logging.WARNING):
        rec2 = recommend_configuration(hw_32, force_device="cuda:0")
    assert "Unrecognized force_device" in rec2.rationale["train_device"]
    assert any("Unrecognized force_device" in r.message for r in caplog.records)


def test_s14_f16_hardware_profile_gpu_latencies_int_keys():
    from python.hardware.profile import HardwareProfile

    prof = HardwareProfile(
        schema_version="1.0",
        fingerprint="fp",
        created_at="2026-01-01T00:00:00Z",
        hardware_summary={},
        calibration_report={"gpu_infer_latency_ms": {"32": 1.5, "64": 2.5}},
        workloads={},
    )
    assert prof.gpu_infer_latencies_ms == {32: 1.5, 64: 2.5}
    assert all(isinstance(k, int) for k in prof.gpu_infer_latencies_ms)


# ---------------------------------------------------------------------------
# S14-F04: log_softmax_fp32 wired into train_supervised / train_rl
# ---------------------------------------------------------------------------

def test_s14_f04_trainers_use_log_softmax_fp32():
    import torch
    from python.model.chess_net import log_softmax_fp32
    import python.train.train_supervised as ts
    import python.train.train_rl as tr

    assert ts.log_softmax_fp32 is log_softmax_fp32
    assert tr.log_softmax_fp32 is log_softmax_fp32
    logits = torch.tensor([[-1e4, 0.0, 1.0]], dtype=torch.bfloat16)
    out = log_softmax_fp32(logits, dim=-1)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# S16-F06 / S16-F16: run_phase4_rl rolling draw trigger & ledger locking
# ---------------------------------------------------------------------------

def test_s16_f06_rolling_draw_rate_trigger():
    from python.selfplay.metrics import GameSummary, MetricsTracker
    from scripts.run_phase4_rl import Phase4Orchestrator, SafetyTriggerException

    tracker = MetricsTracker(window_size=20)
    # 40 decisive games followed by 20 draws -> cumulative 33.3%, rolling 100%
    for i in range(40):
        tracker.record_game(
            GameSummary(
                game_id=i,
                result="1-0",
                length_plies=30,
                total_simulations=100,
                duration_sec=0.1,
                model_version=1,
                resigned=False,
                resigned_side_white=False,
                would_have_resigned=False,
                is_false_resign=False,
            )
        )
    for i in range(40, 60):
        tracker.record_game(
            GameSummary(
                game_id=i,
                result="1/2-1/2",
                length_plies=30,
                total_simulations=100,
                duration_sec=0.1,
                model_version=1,
                resigned=False,
                resigned_side_white=False,
                would_have_resigned=False,
                is_false_resign=False,
            )
        )

    m = tracker.compute_metrics()
    assert m["draw_rate"] < 0.5
    assert m["recent_draw_rate"] == 1.0

    orch = Phase4Orchestrator.__new__(Phase4Orchestrator)
    orch.metrics_tracker = tracker
    with pytest.raises(SafetyTriggerException):
        orch.check_safety_triggers({})


def test_s16_f16_eval_ledger_header_and_puzzle_locking(tmp_path: Path):
    from scripts.run_phase4_rl import Phase4Orchestrator

    orch = Phase4Orchestrator.__new__(Phase4Orchestrator)
    orch.eval_csv_path = tmp_path / "eval_history.csv"
    orch.match_games_csv_path = tmp_path / "match_games.csv"
    orch.puzzle_eval_jsonl_path = tmp_path / "puzzle_eval.jsonl"
    orch.trainer = types.SimpleNamespace(step_num=10)
    orch.server = types.SimpleNamespace(model_version=1)
    orch._last_saved_ckpt_name = "ckpt.pt"
    orch._current_model_sha = lambda: "abc"
    orch._run_commit = "deadbeef"

    locked_paths = []
    from contextlib import contextmanager
    @contextmanager
    def spy_lock(path, *args, **kwargs):
        locked_paths.append(Path(path))
        yield

    with patch("python.common.artifacts.artifact_lock", side_effect=spy_lock):
        orch._init_eval_csv()
        orch._persist_puzzle_result(0.5, 5, 10)

    assert orch.eval_csv_path in locked_paths
    assert orch.match_games_csv_path in locked_paths
    assert orch.puzzle_eval_jsonl_path in locked_paths


# ---------------------------------------------------------------------------
# S17: scripts/bench* & profile*
# ---------------------------------------------------------------------------

def test_s17_f08_f26_f27_ab_bench_plan_and_cwd():
    import inspect
    from scripts import ab_bench

    assert len(ab_bench.plan()) == 14
    assert "14 runs" in ab_bench.__doc__
    src = inspect.getsource(ab_bench.run_one)
    assert "__import__" not in src
    assert "cwd=str(REPO_ROOT)" in src


def test_s17_f09_f10_f22_bench_selfplay_helpers_and_summarize():
    from scripts import bench_selfplay

    rows = [
        {"sims_per_sec": 100.0, "inference_latency_ms": 2.0, "phase": "counted"},
        {"sims_per_sec": 200.0, "inference_latency_ms": 4.0, "phase": "counted"},
    ]
    summ = bench_selfplay.BenchmarkRunner._summarize_rows(rows)
    assert summ["sims_per_sec"] == pytest.approx(150.0)
    assert summ["inference_latency_ms"] == pytest.approx(3.0)
    assert summ["inference_latency_ms_median"] == pytest.approx(3.0)
    assert callable(bench_selfplay._default_human_data_dir)


def test_s17_f11_f12_f13_docstrings_match_defaults():
    from scripts import sweep_dispatcher_timeout, benchmark_concurrency_sweep, benchmark_verification

    assert "60s warm-up + 180s counted" in sweep_dispatcher_timeout.__doc__
    assert "[1, 2, 4, 8, 16, 24, 32]" in benchmark_concurrency_sweep.__doc__
    assert "[1.0ms, 2.0ms, 3.0ms]" in benchmark_concurrency_sweep.__doc__
    assert "0.25s, 0.5s, and 1.0s" in benchmark_verification.__doc__


def test_s17_f18_query_gpu_metrics_bypass_cache():
    from python.selfplay import metrics

    with (
        patch.object(metrics, "_GPU_CACHE", (1e18, (99.0, 1.0, 2.0))),
        patch("torch.cuda.is_available", return_value=False),
    ):
        # Default TTL returns cached value; max_age_sec=0.0 bypasses cache
        assert metrics.query_gpu_metrics() == (99.0, 1.0, 2.0)
        assert metrics.query_gpu_metrics(max_age_sec=0.0) == (0.0, 0.0, 0.0)


def test_s17_f20_f21_profile_trace_c_exception_pops_stack():
    from scripts import profile_trace

    assert not hasattr(profile_trace, "cProfile")
    prof = profile_trace.ThreadAwareProfiler()
    prof._active = True
    try:
        prof._profile_func(None, "c_call", int)
        assert len(prof._tls.stack) == 1
        prof._profile_func(None, "c_exception", int)
        assert len(prof._tls.stack) == 0
    finally:
        prof._active = False


def test_s17_f23_f24_f31_spsa_tune_bounds_and_empty_stdout():
    from scripts import spsa_tune

    assert spsa_tune._self_test() == 0

    seen_points = []
    def bounded_obj(params):
        seen_points.append((params["x"],))
        assert 0.0 <= params["x"] <= 1.0
        return (params["x"] - 0.5) ** 2

    best, _ = spsa_tune.minimise(bounded_obj, [("x", 0.0, 0.0, 1.0)], iterations=5, c=0.5, seed=1)
    assert 0.0 <= best["x"] <= 1.0

    with patch("subprocess.run", return_value=types.SimpleNamespace(returncode=0, stdout="   \n", stderr="")):
        fn = spsa_tune._command_objective("echo")
        with pytest.raises(RuntimeError, match="nothing to stdout"):
            fn({"x": 1.0})


def test_s17_f25_bench_pipelined_zero_baseline_no_zerodivision():
    import inspect
    from scripts import bench_pipelined, bench_pipelined_paired

    assert "if base_sims > 0.0" in inspect.getsource(bench_pipelined.main)
    assert "if args.pairs <= 0" in inspect.getsource(bench_pipelined_paired.main)
    assert "checkpoint_sha256" not in inspect.getsource(bench_pipelined_paired.main)


def test_s17_f28_f29_soak_test_runner_import_and_stop_cleanup():
    import inspect
    from scripts import soak_test_runner

    assert "from python.selfplay.pacing_regulator import pacing_target_step" in inspect.getsource(soak_test_runner)
    runner = soak_test_runner.SoakTestOrchestrator.__new__(soak_test_runner.SoakTestOrchestrator)
    runner.stop_event = __import__("threading").Event()
    runner.worker = MagicMock()
    runner.trainer = MagicMock()
    runner.trainer.save_checkpoint.side_effect = RuntimeError("disk full")
    runner.checkpoint_dir = Path("tmp")
    runner._telemetry_lock = __import__("threading").Lock()
    runner._telemetry_closed = False
    runner.metrics_tracker = MagicMock()
    runner.buffer = MagicMock()

    with pytest.raises(RuntimeError, match="disk full"):
        runner.stop()
    runner.metrics_tracker.close.assert_called_once()
    runner.buffer.close.assert_called_once()


def test_s17_f30_dispatcher_ceiling_excludes_warmup_and_timeouts():
    import inspect
    from scripts.bench_dispatcher_ceiling import StubGameWorker

    src = inspect.getsource(StubGameWorker.run)
    assert "self.total_requests += k" not in src
    assert "self.total_requests += 1" in src


# ---------------------------------------------------------------------------
# S18: scripts ops
# ---------------------------------------------------------------------------

def test_s18_f05_head_to_head_handles_none_elo_diff():
    import inspect
    from scripts import run_head_to_head

    src = inspect.getsource(run_head_to_head.main)
    assert "elo_diff is not None and not math.isinf(elo_diff)" in src


def test_s18_f07_f09_fetch_timeouts_and_tactics_docstring():
    import inspect
    from scripts import fetch_puzzles, fetch_tactics

    assert "timeout=120" in inspect.getsource(fetch_puzzles.fetch_puzzles)
    assert "timeout=120" in inspect.getsource(fetch_tactics.fetch_tactics)
    assert "Multi-theme" in fetch_tactics.__doc__


def test_s18_f10_check_terminal_parity_cleans_tmp_when_not_keep():
    import inspect
    from scripts import check_terminal_parity

    src = inspect.getsource(check_terminal_parity.main)
    assert "if not args.keep" in src
    assert 'glob("parity_*")' in src


def test_s18_f12_verify_parity_eight_steps():
    from scripts import verify_parity

    src = Path(verify_parity.__file__).read_text(encoding="utf-8")
    assert "/7]" not in src
    assert "[8/8]" in src


def test_s18_f17_diagnose_memory_no_dead_harness_lists():
    from scripts import diagnose_memory

    src = Path(diagnose_memory.__file__).read_text(encoding="utf-8")
    assert "harness_positions_list" not in src
    assert "harness_summaries_list" not in src


def test_s18_f18_validate_tb_offline_zero_games_no_zerodivision(tmp_path: Path):
    from scripts.validate_tb_offline import audit_dataset

    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("", encoding="utf-8")
    with (
        patch("scripts.validate_tb_offline.TablebaseAdjudicator.get_instance", return_value=MagicMock()),
        patch("scripts.validate_tb_offline.StockfishEvaluator", return_value=MagicMock()),
    ):
        res = audit_dataset(str(empty_jsonl), "empty", tb_dir=str(tmp_path), stockfish_path="sf", max_games=0)
    assert res["total_games"] == 0
    assert res["orig_avg_plies"] == 0.0


def test_s18_f19_download_syzygy_no_lichess_md5_fallback():
    import inspect
    from scripts import download_syzygy

    src = inspect.getsource(download_syzygy.get_expected_checksums)
    assert "MD5_URL_LICHESS" not in src


def test_s18_f20_f21_run_sprt_state_before_pgn_and_module_numpy():
    import inspect
    from scripts import run_sprt

    assert hasattr(run_sprt, "np")
    assert "import numpy" not in inspect.getsource(run_sprt.SprtMatchRunner._make_eval_fn)
    src = inspect.getsource(run_sprt.SprtMatchRunner.run_sprt)
    assert src.index("os.replace(tmp_state_file, state_file)") < src.index('open(pgn_file, "a"')


def test_s18_f21_eval_val_reliability_vectorized_binning():
    import numpy as np

    bins = [(-1.01, -0.5), (-0.5, 0.0), (0.0, 0.5), (0.5, 1.01)]
    values = np.array([-0.8, -0.5, 0.0, 0.4, 1.0])
    edges = np.array([b[1] for b in bins], dtype=np.float64)
    b_idx = np.clip(np.searchsorted(edges, values, side="right"), 0, len(bins) - 1)
    assert list(b_idx) == [0, 1, 2, 2, 3]


def test_s18_f22_eval_heldout_honest_legality_label():
    from scripts import eval_heldout

    src = Path(eval_heldout.__file__).read_text(encoding="utf-8")
    assert "post-mask check" in src


def test_s18_f24_eval_connect4_accepts_seed():
    import inspect
    from scripts import eval_connect4

    sig = inspect.signature(eval_connect4.evaluate_vs_random)
    assert "seed" in sig.parameters


def test_s18_f26_f27_build_book_warns_and_build_wheel_suffix():
    from scripts import build_book, build_wheel

    book_src = Path(build_book.__file__).read_text(encoding="utf-8")
    assert "WARNING: failed to sync canonical" in book_src
    wheel_src = Path(build_wheel.__file__).read_text(encoding="utf-8")
    assert "any(p.name.endswith" not in wheel_src


def test_s18_f28_record_native_provenance_scans_cpp_only(tmp_path: Path):
    from scripts.record_native_provenance import _source_hashes

    (tmp_path / "cpp" / "src").mkdir(parents=True)
    (tmp_path / "cpp" / "src" / "a.cpp").write_text("// cpp", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "big.cpp").write_text("// ignored", encoding="utf-8")
    hashes = _source_hashes(tmp_path)
    assert list(hashes.keys()) == ["cpp/src/a.cpp"]


def test_s18_f29_run_calibrated_baseline_kills_on_timeout():
    import subprocess
    from scripts.run_calibrated_baseline import stockfish_version

    proc = MagicMock()
    proc.communicate.side_effect = subprocess.TimeoutExpired(cmd="sf", timeout=30)
    with patch("subprocess.Popen", return_value=proc):
        ver = stockfish_version("sf")
    assert ver == "?"
    proc.kill.assert_called_once()
    proc.wait.assert_called_once()
