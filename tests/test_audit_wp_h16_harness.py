"""Tests for WP-H16-HARNESS remediation (ZC-146 through ZC-154)."""

import inspect
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.verify_parity as vp
import scripts.ab_bench as ab
import scripts.bench_dispatcher_ceiling as bdc
import scripts.bench_selfplay as bsp
import scripts.benchmark_batch_sweep as bbs
import scripts.benchmark_concurrency_sweep as bcs
import scripts.benchmark_verification as bv
import scripts.profile_real_pacing as prp
import scripts.profile_trace as pt
from python.model.chess_net import ChessNet


def test_zc146_verify_perft_canonical_fallback(tmp_path, monkeypatch):
    """ZC-146: verify_perft validates against canonical tables without requiring ephemeral snapshot."""
    empty_dir = tmp_path / "nonexistent_before"
    monkeypatch.setattr(vp, "BEFORE_DIR", empty_dir)
    monkeypatch.setattr(vp, "AFTER_DIR", tmp_path / "after")

    ok, msg = vp.verify_perft()
    assert ok is True
    assert "identical" in msg.lower() or "reference" in msg.lower()


def test_zc147_serial_eval_no_fen_serialization():
    """ZC-147: serial_eval in batch sweep and verification scripts must not call get_fen()."""
    # Check source code of serial_eval in benchmark_batch_sweep
    bbs_src = inspect.getsource(bbs.benchmark_mcts_search_sweep)
    assert "game.get_fen()" not in bbs_src, "benchmark_batch_sweep.py must not serialize FEN in serial_eval"

    # Check source code in benchmark_verification
    bv_src = inspect.getsource(bv.benchmark_equal_simulations)
    assert "game.get_fen()" not in bv_src, "benchmark_verification.py must not serialize FEN in serial_eval"


def test_zc148_warmup_phase_counters_reset():
    """ZC-148: bench_selfplay resets telemetry counters at warmup->counted transition."""
    src = inspect.getsource(bsp.BenchmarkRunner.run_trial)
    assert "agg.flush_timeout_count = 0" in src
    assert "agg.flush_capacity_count = 0" in src
    assert "agg.total_gil_eval_sec = 0.0" in src
    assert "meas_start = counted_start" in src or "time.time() - counted_start" in src


def test_zc149_dispatcher_ceiling_individual_turnaround():
    """ZC-149: bench_dispatcher_ceiling measures individual request turnaround latency."""
    src = inspect.getsource(bdc.StubGameWorker.run)
    assert "burst_latency_ms / k" not in src, "Must not divide burst latency by k"
    assert "self.latencies_ms.append((t_done - t0) * 1000.0)" in src


def test_zc150_profile_real_pacing_cuda_synchronize():
    """ZC-150: profile_real_pacing synchronizes CUDA streams before and after train_step."""
    src = inspect.getsource(prp.run_paced_combined)
    assert "torch.cuda.synchronize()" in src


def test_profile_real_pacing_no_fabricated_buffer_state():
    """NEW-BUG (audit 2026-11-28 w7-2): run_paced_combined must never assign
    buffer.size / buffer.total_added directly; pre-seeding must go through
    seed_replay_buffer -> ReplayBuffer.add_positions with real records.
    """
    src = inspect.getsource(prp.run_paced_combined)
    assert "dummy_positions" not in src
    assert "buffer.size = " not in src
    assert "buffer.total_added = " not in src
    assert "seed_replay_buffer(" in src


def test_profile_real_pacing_seed_replay_buffer_inserts_real_records():
    """NEW-BUG (audit 2026-11-28 w7-2): seed_replay_buffer populates the buffer
    exclusively by inserting validated records via add_positions.
    """
    inserted = []

    class _StubBuffer:
        size = 0
        total_added = 0

        def add_positions(self, positions):
            inserted.extend(positions)
            self.size = len(inserted)
            self.total_added = len(inserted)

    buf = _StubBuffer()
    missing_dir = Path(__file__).resolve().parent / "definitely_missing_seed_dir"
    with patch.object(prp, "SEED_CANDIDATE_DIRS", (missing_dir,)):
        prp.seed_replay_buffer(buf, num_positions=7)  # falls back to synthetic records
    assert len(inserted) == 7
    assert buf.size == 7
    assert buf.total_added == 7
    from python.constants import NUM_ACTIONS, PLANES_SHAPE

    for p in inserted:
        assert tuple(np.shape(p.planes)) == tuple(PLANES_SHAPE)
        assert np.shape(p.visits) == (NUM_ACTIONS,)
        assert abs(float(p.visits.sum()) - 1.0) < 1e-6  # normalized policy
        assert p.outcome in (0, 1, 2)
        assert p.game_id > 0


def test_profile_real_pacing_seed_replay_buffer_fails_loud_without_any_source(tmp_path):
    """NEW-BUG (audit 2026-11-28 w7-2): with no dataset and no extension the
    seeder must refuse loudly instead of fabricating buffer state.
    """

    class _StubBuffer:
        size = 0
        total_added = 0

        def add_positions(self, positions):  # pragma: no cover - must not run
            raise AssertionError("no positions may be inserted without a source")

    with patch.object(prp, "SEED_CANDIDATE_DIRS", (tmp_path,)):
        with patch.dict(sys.modules, {"zeropawn_cpp": None}):
            with pytest.raises(SystemExit, match="Refusing to fabricate buffer state"):
                prp.seed_replay_buffer(_StubBuffer(), num_positions=5)


def test_zc151_profile_trace_thread_aware():
    """ZC-151: ThreadAwareProfiler in profile_trace instruments worker threads."""
    prof = pt.ThreadAwareProfiler()
    prof.start()

    executed = []

    def background_worker():
        for i in range(100):
            executed.append(i * 2)

    t = threading.Thread(target=background_worker)
    t.start()
    t.join()
    prof.stop()

    report = prof.format_report(20)
    assert len(executed) == 100
    assert "background_worker" in report


def test_zc152_search_scaling_actual_searches():
    """ZC-152: benchmark_equal_time executes actual searches bounded by deadlines."""
    src = inspect.getsource(bv.benchmark_equal_time)
    assert "abort_ser" in src or "abort_bat" in src or "time.perf_counter() >= deadline" in src
    assert "int(ser_rate * budget)" not in src, "Must not linearly extrapolate from 100-sim probe"


def test_zc153_ab_bench_no_unsupported_flush_slack():
    """ZC-153: ab_bench CHANGES list must not contain unsupported --flush-slack."""
    for name, a_args, b_args in ab.CHANGES:
        assert "flush-slack" not in a_args
        assert "flush-slack" not in b_args


def test_ab_bench_spawned_flags_parse_in_bench_selfplay():
    """NEW-BUG (audit 2026-11-28 w7-1): every flag ab_bench spawns
    bench_selfplay.py with (BASE_ARGS plus each CHANGES arm) must be accepted
    by bench_selfplay.parse_args. ab_bench used to pass --stop-on-rss-6gb,
    which parse_args never defined, so every spawned run exited 2 in argparse.
    """
    flag_sets = [{}]
    for _name, a_args, b_args in ab.CHANGES:
        flag_sets.append(a_args)
        flag_sets.append(b_args)
    for extra in flag_sets:
        assert "--stop-on-rss" not in str(extra)  # watchdog is mandatory/unconditional
        argv = ["bench_selfplay.py", *ab.BASE_ARGS, "--output-dir", "runs/ab_guard"]
        for k, v in extra.items():
            argv += [f"--{k}", v]
        with patch.object(sys, "argv", argv):
            args = bsp.parse_args()  # SystemExit(2) on any unsupported flag
        assert args.mode == "selfplay"
        assert args.concurrency == ab.CONC
        assert args.base_seed == ab.SEED


def test_zc154_cpu_fallback_loads_model_weights():
    """ZC-154: benchmark_cpu_fallback loads state dict from evaluated model."""
    src = inspect.getsource(bcs.benchmark_cpu_fallback)
    assert "cpu_model.load_state_dict(model.state_dict())" in src


def test_verify_guardrails_illegal_move_count_is_derived():
    """NEW-BUG (audit 2026-11-28 w7-6): the "Illegal moves encountered" report
    must be derived from an actual counter of slot failures, not fixed text,
    and the pass banner must be conditional on a zero count."""
    from scripts import verify_guardrails as vg

    src = inspect.getsource(vg.verify_selfplay_invariants)
    assert 'print(f"Illegal moves encountered:    0")' not in src
    assert "slot_errors" in src, "slot failures must be recorded"
    assert "illegal_count = len(slot_errors)" in src
    assert "GUARDRAIL 3 SMOKE CHECK FAILED" in src, "failures must fail the guardrail"
    assert "raise SystemExit(1)" in src
