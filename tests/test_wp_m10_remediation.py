"""Unit and regression tests for Work Package WP-M10 (Issues ZC-221 through ZC-225)."""

from __future__ import annotations

import io
import math
import sys
import time
from unittest.mock import MagicMock, patch

import pytest

from python.uci.time_management import (
    SearchTimeManager,
    ThroughputKey,
    allocate_clock_ms,
)
from python.uci.uci_engine import UCIEngine, main


# =====================================================================
# ZC-221: Broken stdout pipe on GUI disconnect crashes with unhandled exception
# =====================================================================


def test_zc221_broken_stdout_pipe_handle_line():
    """BrokenPipeError in stdout writes during handle_line is caught cleanly."""
    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    with patch("sys.stdout.write", side_effect=BrokenPipeError):
        # Must not raise BrokenPipeError; returns False to indicate termination
        res = engine.handle_line("uci")
        assert res is False
        assert engine._broken_pipe is True


def test_zc221_broken_stdout_pipe_search_and_respond():
    """BrokenPipeError during search_and_respond stdout write does not crash."""
    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    engine.handle_line("uci")
    engine.handle_line("position startpos")
    with patch("sys.stdout.write", side_effect=BrokenPipeError):
        # Must not raise BrokenPipeError
        move = engine.search_and_respond(sims=1)
        assert move is not None
        assert engine._broken_pipe is True


def test_zc221_broken_stdout_pipe_search_worker():
    """BrokenPipeError during _search_worker exits cleanly without traceback."""
    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    engine.handle_line("uci")
    engine.handle_line("position startpos")
    with patch("sys.stdout.write", side_effect=BrokenPipeError):
        # Must catch BrokenPipeError and exit cleanly
        engine._search_worker(sims=1, deadline_ms=None)
        assert engine._broken_pipe is True


def test_zc221_broken_stdout_pipe_run_stdio_loop():
    """run_stdio_loop exits cleanly when sys.stdout.write raises BrokenPipeError."""
    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    with patch("sys.stdin.readline", side_effect=["uci\n", "quit\n"]):
        with patch("sys.stdout.write", side_effect=BrokenPipeError):
            # Must exit loop cleanly without uncaught exception
            engine.run_stdio_loop()
            assert engine._broken_pipe is True


def test_zc221_broken_pipe_main_clean_exit():
    """main() entry point returns 0 on BrokenPipeError."""
    with patch("python.uci.uci_engine.UCIEngine.run_stdio_loop", side_effect=BrokenPipeError):
        assert main() == 0


# =====================================================================
# ZC-222: `go ponder` exits and moves before `ponderhit`
# =====================================================================


def test_zc222_go_ponder_waits_for_ponderhit():
    """`go ponder` holds bestmove until ponderhit is received."""
    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    engine.handle_line("uci")
    engine.handle_line("position startpos")

    out_buf = io.StringIO()
    with patch("sys.stdout", out_buf):
        engine.handle_line("go ponder movetime 50")
        # Give search thread time to finish 50ms search
        time.sleep(0.15)
        # bestmove must NOT have been emitted yet while in ponder mode
        output_so_far = out_buf.getvalue()
        assert "bestmove" not in output_so_far
        assert engine._is_pondering is True

        # Now send ponderhit
        engine.handle_line("ponderhit")
        if engine._search_thread is not None:
            engine._search_thread.join(timeout=2.0)

        # After ponderhit, bestmove must be emitted
        final_output = out_buf.getvalue()
        assert "bestmove" in final_output
        assert engine._is_pondering is False


def test_zc222_go_ponder_waits_for_stop():
    """`go ponder` holds bestmove until stop is received."""
    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    engine.handle_line("uci")
    engine.handle_line("position startpos")

    out_buf = io.StringIO()
    with patch("sys.stdout", out_buf):
        engine.handle_line("go ponder movetime 50")
        time.sleep(0.15)
        assert "bestmove" not in out_buf.getvalue()
        assert engine._is_pondering is True

        # Send stop
        engine.handle_line("stop")
        if engine._search_thread is not None:
            engine._search_thread.join(timeout=2.0)

        assert "bestmove" in out_buf.getvalue()
        assert engine._is_pondering is False


def test_zc222_go_ponder_argument_parsing():
    """`go ponder wtime ...` correctly recognizes ponder flag without swallowing wtime."""
    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    engine.handle_line("uci")
    engine.handle_line("position startpos")

    # Pass ponder and clock args
    sims, deadline, inf = engine.allocate_time(
        {"ponder": True, "wtime": "30000", "btime": "30000"}, True
    )
    # Clock allocation should take effect (not the default fixed sims)
    assert sims > 0
    assert deadline is not None
    assert inf is False


# =====================================================================
# ZC-223: `score cp` raises on non-finite root value, discarding best move
# =====================================================================


def test_zc223_score_cp_nan_clamped_and_bestmove_preserved():
    """NaN root value clamps score cp to 0 and preserves calculated best move."""
    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    engine.handle_line("uci")
    engine.handle_line("position startpos")

    fake_res = MagicMock()
    fake_res.best_action = engine.game.string_to_action("e2e4")
    fake_res.root_value = float("nan")
    fake_res.new_simulations = 50

    mock_mcts = MagicMock()
    mock_mcts.search.return_value = fake_res
    engine.mcts = mock_mcts

    out_buf = io.StringIO()
    with patch("sys.stdout", out_buf):
        best = engine.search_and_respond(sims=50)

    # Best move must be preserved, not degraded to legal fallback or crashed
    assert best == "e2e4"
    output = out_buf.getvalue()
    assert "score cp 0" in output
    assert "bestmove e2e4" in output


def test_zc223_score_cp_inf_clamped():
    """+inf and -inf root values clamp score cp to +-10000 without raising OverflowError."""
    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    engine.handle_line("uci")
    engine.handle_line("position startpos")

    # Test +inf
    fake_pos = MagicMock()
    fake_pos.best_action = engine.game.string_to_action("e2e4")
    fake_pos.root_value = float("inf")
    fake_pos.new_simulations = 50

    mock_mcts = MagicMock()
    mock_mcts.search.return_value = fake_pos
    engine.mcts = mock_mcts

    out_buf = io.StringIO()
    with patch("sys.stdout", out_buf):
        best = engine.search_and_respond(sims=50)
    assert best == "e2e4"
    assert "score cp 10000" in out_buf.getvalue()

    # Test -inf
    fake_neg = MagicMock()
    fake_neg.best_action = engine.game.string_to_action("d2d4")
    fake_neg.root_value = float("-inf")
    fake_neg.new_simulations = 50

    mock_mcts.search.return_value = fake_neg

    out_buf = io.StringIO()
    with patch("sys.stdout", out_buf):
        best = engine.search_and_respond(sims=50)
    assert best == "d2d4"
    assert "score cp -10000" in out_buf.getvalue()


def test_zc223_score_cp_huge_finite_clamped():
    """Extreme finite root values clamp to +-10000 cp."""
    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    engine.handle_line("uci")
    engine.handle_line("position startpos")

    fake_res = MagicMock()
    fake_res.best_action = engine.game.string_to_action("e2e4")
    fake_res.root_value = 100.0  # 100 * 400 = 40000 cp
    fake_res.new_simulations = 50

    mock_mcts = MagicMock()
    mock_mcts.search.return_value = fake_res
    engine.mcts = mock_mcts

    out_buf = io.StringIO()
    with patch("sys.stdout", out_buf):
        engine.search_and_respond(sims=50)
    assert "score cp 10000" in out_buf.getvalue()


# =====================================================================
# ZC-224: `max(10, ...)` simulation cap clamp forces late abort on slow CPU
# =====================================================================


def test_zc224_simulation_cap_scales_down_to_1():
    """Simulation cap allows scaling down to 1 (max(1, ...)) on slow CPU / tight clock."""
    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")

    # go nodes 1 allocates 1 simulation instead of being clamped to 10
    sims, _, _ = engine.allocate_time({"nodes": "1"}, True)
    assert sims == 1

    # Tight movetime with slow throughput scales down below 10
    tm = SearchTimeManager()
    k = ThroughputKey.from_engine("cpu", "serial", 1)
    # Slow rate: 5 sims/s
    tm.record(k, 5, 1.0, evals=5)
    engine.time_manager = tm

    # 100ms movetime at 5 sims/s with 0.9 margin = 0.45 sims -> max(1, ...) = 1
    sims, _, _ = engine.allocate_time({"movetime": "100"}, True)
    assert sims == 1

    # Tight clock with minimal remaining time
    sims, _, _ = engine.allocate_time({"wtime": "50"}, True)
    assert sims >= 1 and sims < 10


# =====================================================================
# ZC-225: EWMA throughput inflated by transposition cache hits to 20,000 sims/s
# =====================================================================


def test_zc225_ewma_throughput_ignores_cache_hit_searches():
    """Transposition cache hit searches (evals=0) do not inflate EWMA throughput."""
    tm = SearchTimeManager()
    k = ThroughputKey("cuda", "batched", 16)
    # Baseline observation: 1000 genuine evals in 1.0s -> 1000 sims/s
    tm.record(k, 1000, 1.0, evals=1000)
    assert tm.estimate_rate(k) == 1000.0

    # Repeat search: 10,000 simulations in 0.5s served entirely from cache (evals=0)
    # If uncorrected, this would record 20,000 sims/s!
    tm.record(k, 10000, 0.5, evals=0)

    # Rate estimate must remain at 1000.0, NOT inflated to 20,000
    assert tm.estimate_rate(k) == 1000.0
    assert tm.sample_count(k) == 1


def test_zc225_ewma_throughput_counts_only_genuine_evals():
    """Throughput EWMA uses genuine evaluation count rather than total simulations."""
    tm = SearchTimeManager()
    k = ThroughputKey("cuda", "serial", 1)
    # A search runs 1000 simulations in 0.5s, but only 100 were genuine NN evals
    # (900 were cache hits). The genuine throughput is 100 / 0.5 = 200 evals/s.
    tm.record(k, 1000, 0.5, evals=100)
    assert tm.estimate_rate(k) == 200.0  # Not 1000 / 0.5 = 2000.0


def test_zc225_uci_engine_tracks_eval_callback_counts():
    """UCIEngine records actual evaluation count during search."""
    engine = UCIEngine(checkpoint_path="", use_book=False, device="cpu")
    engine.handle_line("uci")
    engine.handle_line("position startpos")
    engine.search_and_respond(sims=15)

    assert engine._last_eval_count is not None
    # Root evaluation + up to 15 leaf simulation evaluations
    assert 1 <= engine._last_eval_count <= 20
