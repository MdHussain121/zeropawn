"""Unit and regression tests for Work Package WP-H14-HW-DET-SOAK.

Covers:
- ZC-130: CPU calibration benchmarks production network architecture (12x128).
- ZC-131: detect_hardware distinguishes power in Watts (<=1000) vs milliwatts (>1000).
- ZC-132: GPU calibration falls back to float16 on pre-Ampere GPUs without bf16 support.
- ZC-133: CalibrationReport and HardwareProfile provide harmonized attribute accessors.
- ZC-134: Deterministic selfplay mode produces bit-identical trajectories across runs.
- ZC-135: Supervised training mid-epoch resume fast-forwards DataLoader to batch_idx.
- ZC-136: MetricsTracker thread-safe deques and counters under concurrent mutations.
- ZC-137: Soak test runner passes allow_resignation=True to SelfPlayWorker.
- ZC-138: SelfPlayGame purges MCTS neural cache when model version increases.
"""

import threading
import time
from unittest import mock
import numpy as np
import pytest
import torch

from python.hardware.calibration import CalibrationReport, run_bounded_calibration
from python.hardware.detector import _query_nvidia_smi
from python.hardware.profile import HardwareProfile, PROFILE_SCHEMA_VERSION
from python.selfplay.metrics import MetricsTracker
from python.selfplay.worker import (
    GameSummary,
    SelfPlayGame,
    SelfPlayWorker,
    WorkerBatchAggregator,
)


# ── ZC-130: CPU Calibration Production Architecture ──────────────────────────


def test_zc130_cpu_calibration_production_arch(monkeypatch):
    """Verify run_bounded_calibration instantiates production network dimensions (12x128)."""
    instantiated_archs = []

    orig_init = torch.nn.Module.__init__

    from python.model.chess_net import ChessNet

    real_chess_net_init = ChessNet.__init__

    def spy_init(self, *args, **kwargs):
        real_chess_net_init(self, *args, **kwargs)
        instantiated_archs.append((kwargs.get("num_blocks"), kwargs.get("num_filters")))

    monkeypatch.setattr(ChessNet, "__init__", spy_init)

    # Run bounded calibration with short budget
    report = run_bounded_calibration(budget_sec=5.0, test_batch_sizes=(32,))
    assert isinstance(report, CalibrationReport)
    # Check that (12, 128) was instantiated, NOT (4, 64)
    assert (12, 128) in instantiated_archs
    assert (4, 64) not in instantiated_archs


# ── ZC-131: GPU Power Draw Watt vs Milliwatt Parsing ──────────────────────────


def test_zc131_power_draw_watt_threshold(monkeypatch):
    """Verify nvidia-smi power reporting correctly preserves Watts (e.g. 250W)."""
    # Test 1: 250.0 W (RTX 4090 power draw in Watts)
    def mock_output_watts(cmd, **kwargs):
        if "power.draw" in cmd[1]:
            return "250.0, 65.0\n"
        return "Clocks Event Reasons\nNone\n"

    monkeypatch.setattr("subprocess.check_output", mock_output_watts)
    res = _query_nvidia_smi()
    assert res["power_w"] == pytest.approx(250.0), "250.0W must NOT be divided by 1000"
    assert res["temp_c"] == pytest.approx(65.0)

    # Test 2: 250000.0 mW (reported in milliwatts > 1000)
    def mock_output_mw(cmd, **kwargs):
        if "power.draw" in cmd[1]:
            return "250000.0, 70.0\n"
        return "Clocks Event Reasons\nNone\n"

    monkeypatch.setattr("subprocess.check_output", mock_output_mw)
    res_mw = _query_nvidia_smi()
    assert res_mw["power_w"] == pytest.approx(250.0), "250,000 mW must be divided to 250.0W"


# ── ZC-132: GPU Calibration Pre-Ampere bf16 Fallback ──────────────────────────


def test_zc132_gpu_calibration_pre_ampere_bf16_fallback(monkeypatch):
    """Verify GPU calibration falls back to float16 when bf16 is unsupported."""
    autocast_dtypes = []

    real_autocast = torch.autocast

    class AutocastSpy:
        def __init__(self, device_type, dtype=None):
            self.device_type = device_type
            self.dtype = dtype
            autocast_dtypes.append(dtype)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            pass

    monkeypatch.setattr(torch, "autocast", AutocastSpy)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)

    # Mock ChessNet cuda calls so test can run on any machine without real GPU
    class DummyModule(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def to(self, *args, **kwargs):
            return self

        def cuda(self):
            return self

        def forward(self, x):
            return torch.zeros(x.shape[0], 4672), torch.zeros(x.shape[0], 3)

    from python.hardware import calibration

    monkeypatch.setattr(calibration, "ChessNet", DummyModule)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024 * 1024 * 100)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    report = run_bounded_calibration(budget_sec=5.0, test_batch_sizes=(32,))
    assert isinstance(report, CalibrationReport)
    # Check that torch.float16 was selected instead of torch.bfloat16
    assert torch.float16 in autocast_dtypes
    assert torch.bfloat16 not in autocast_dtypes


# ── ZC-133: Harmonized Calibration & HardwareProfile Attributes ───────────────


def test_zc133_calibration_and_profile_attribute_harmonization():
    """Verify CalibrationReport and HardwareProfile provide consistent latency accessors."""
    report = CalibrationReport(
        duration_sec=2.5,
        cpu_infer_latency_ms=12.34,
        gpu_infer_latency_ms={32: 1.5, 64: 2.2},
    )

    # Test CalibrationReport accessors. The CPU probe measures batch 4, so the
    # latency map must be keyed by 4, not 1 (ZC-128); the value itself is
    # unchanged.
    assert report.cpu_infer_latencies_ms.get(4, 0.0) == pytest.approx(12.34)
    assert report.cpu_latencies_ms.get(4, 0.0) == pytest.approx(12.34)
    assert report.gpu_infer_latencies_ms.get(64, 0.0) == pytest.approx(2.2)

    # Test HardwareProfile accessors
    prof = HardwareProfile(
        schema_version=PROFILE_SCHEMA_VERSION,
        fingerprint="test123456789012",
        created_at="2026-11-20 12:00:00",
        hardware_summary={"cpu": "test_cpu"},
        workloads={},
        calibration_report=report.to_dict(),
    )
    assert prof.cpu_infer_latencies_ms.get(4, 0.0) == pytest.approx(12.34)
    assert prof.cpu_latencies_ms.get(4, 0.0) == pytest.approx(12.34)
    assert prof.cpu_infer_latency_ms == pytest.approx(12.34)
    assert prof.gpu_infer_latencies_ms.get(32, 0.0) == pytest.approx(1.5)
    assert prof.gpu_infer_latency_ms.get(64, 0.0) == pytest.approx(2.2)


# ── ZC-134: Deterministic Self-Play Mode ───────────────────────────────────────


class StubDirectClient:
    """Mock inference client that deterministically predicts policies and values."""

    def __init__(self):
        self.call_count = 0

    def evaluate_leaves(self, states, timeout=None):
        self.call_count += 1
        n = states.shape[0]
        # Return deterministic float32 logits based on sum of state slices
        p_logits = np.zeros((n, 4672), dtype=np.float32)
        w_logits = np.zeros((n, 3), dtype=np.float32)
        for i in range(n):
            s_sum = float(states[i].sum())
            p_logits[i, 0] = 2.0 + s_sum * 0.01
            p_logits[i, 1] = 1.0
            w_logits[i, 0] = 0.5  # Win
            w_logits[i, 1] = 0.3  # Draw
            w_logits[i, 2] = 0.2  # Loss
        return p_logits, w_logits, 1


def test_zc134_deterministic_selfplay_bit_identical():
    """Verify running SelfPlayWorker in deterministic mode with identical seed produces bit-identical trajectories."""
    def run_worker_game(seed: int):
        client = StubDirectClient()
        collected_positions = []
        collected_summaries = []

        def sink(pos, summ):
            if len(collected_summaries) == 0:
                collected_positions.extend(pos)
                collected_summaries.append(summ)

        worker = SelfPlayWorker(
            worker_id=1,
            client=client,
            num_concurrent_games=1,
            game_type="chess",
            full_search_sims=10,
            fast_search_sims=4,
            full_search_prob=1.0,
            max_plies=6,
            seed=seed,
            deterministic=True,
            position_sink=sink,
            use_book=False,
        )
        worker.start()
        # Wait for at least one completed game
        deadline = time.time() + 15.0
        while len(collected_summaries) == 0 and time.time() < deadline:
            time.sleep(0.02)
        worker.stop()
        return collected_positions, collected_summaries[0]

    pos1, summ1 = run_worker_game(seed=42)
    pos2, summ2 = run_worker_game(seed=42)

    assert len(pos1) == len(pos2), "Games must have identical number of recorded positions"
    assert summ1.length_plies == summ2.length_plies
    assert summ1.moves == summ2.moves, "Move sequence must be identical"

    for p1, p2 in zip(pos1, pos2):
        np.testing.assert_array_equal(p1.planes, p2.planes)
        np.testing.assert_array_almost_equal(p1.visits, p2.visits, decimal=6)
        assert p1.outcome == p2.outcome
        assert p1.is_full_search == p2.is_full_search


# ── ZC-135: Mid-Epoch Resume DataLoader Fast-Forward ─────────────────────────


def test_zc135_mid_epoch_resume_fast_forward_batch_idx(tmp_path, monkeypatch):
    """Verify supervised training checkpoint restores batch_idx and fast-forwards
    the DataLoader (the real skip loop in train_supervised).

    The old body only pinned the checkpointed batch_idx field and never resumed
    (audit S23-F04). This now drives the real resume path on a tiny dataset and
    observes which batches reach train_step."""
    from types import SimpleNamespace

    from python.constants import PLANES_SHAPE
    from python.data.build_dataset import save_dataset_split
    from python.model.chess_net import ChessNet
    from python.train.train_supervised import save_checkpoint, train_supervised
    import python.train.train_supervised as ts_module
    from python.model.checkpoint_schema import build_run_metadata

    model = ChessNet(num_blocks=1, num_filters=8)
    # The trainer builds a 2-group AdamW (decay / no-decay); the fixture
    # checkpoint must match that group structure or resume refuses to load.
    decay_params: list = []
    no_decay_params: list = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 1e-4},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=1e-4,
    )

    class DummyScheduler:
        def state_dict(self):
            return {"current_step": 2, "warmup_steps": 0, "total_steps": 100, "base_lr": 1e-4, "min_lr": 1e-6}

    ckpt_path = tmp_path / "checkpoint_step_2.pt"
    # Save checkpoint mid-epoch at step 2, epoch 0, batch_idx 2. The run-status
    # ledger (CKP-01) is required by the current resume contract.
    save_checkpoint(
        checkpoint_path=ckpt_path,
        model=model,
        optimizer=optimizer,
        scheduler=DummyScheduler(),
        step=2,
        epoch=0,
        best_val_loss=1.5,
        num_blocks=1,
        num_filters=8,
        batch_idx=2,
        run_metadata=build_run_metadata(run_type="supervised", seed=7),
    )

    loaded = torch.load(ckpt_path, weights_only=True)
    assert loaded["batch_idx"] == 2
    assert loaded["metadata"]["batch_idx"] == 2

    # ── Behavioral fast-forward leg: resume from the mid-epoch checkpoint ──
    def make_rows(n):
        return [
            SimpleNamespace(
                planes=np.zeros(PLANES_SHAPE, dtype=np.float32),
                move_idx=0,
                outcome=0,
                game_id=i,
                ply=1,
                pos_hash=0,
                legal_mask=np.packbits(np.ones(4672, dtype=bool)),
                stm=0,
                plies_left=-1,  # Adoption ADP-13: MLH target (-1 = not computed)
            )
            for i in range(n)
        ]

    train_dir = tmp_path / "ff_train"
    val_dir = tmp_path / "ff_val"
    save_dataset_split(train_dir, make_rows(32), "train")
    save_dataset_split(val_dir, make_rows(8), "val")

    # Spy on the module-level train_step (window boundary): record how many
    # optimizer windows execute while the real training step runs untouched.
    real_train_step = ts_module.train_step
    recorded: list[int] = []

    def spy(*args, **kwargs):
        batch = kwargs.get("batch", args[1] if len(args) > 1 else None)
        recorded.append(int(batch["game_id"].numel()))
        return real_train_step(*args, **kwargs)

    monkeypatch.setattr(ts_module, "train_step", spy)

    train_supervised(
        train_dir=train_dir,
        val_dir=val_dir,
        batch_size=8,
        micro_batch_size=8,
        base_lr=1e-4,
        warmup_steps=0,
        epochs=1,
        checkpoint_dir=tmp_path / "ff_ckpt",
        log_dir=tmp_path / "ff_runs",
        num_blocks=1,
        num_filters=8,
        num_workers=0,
        gpu_resident=False,
        allow_uncertified_data=True,
        verify_identity="none",
        resume_path=str(ckpt_path),
    )

    # 32 samples / batch 8 -> 4 batches in epoch 0. Resuming at batch_idx=2
    # must skip batches 0 and 1: exactly 2 train_step windows execute.
    assert len(recorded) == 2, (
        f"resume at batch_idx=2 must fast-forward batches 0-1 "
        f"(expected 2 train_step windows of 8, got {len(recorded)}: sizes {recorded})"
    )
    assert all(size == 8 for size in recorded)


# ── ZC-136: Thread-Safe MetricsTracker Under Concurrency ───────────────────────


def test_zc136_metrics_tracker_concurrent_thread_safety(tmp_path):
    """Verify concurrent record_game updates and compute_metrics calls do not raise RuntimeError."""
    tracker = MetricsTracker(log_dir=tmp_path / "logs", window_size=50)

    stop_event = threading.Event()
    exceptions = []

    def writer_worker(w_id: int):
        count = 0
        while not stop_event.is_set() and count < 100:
            count += 1
            summary = GameSummary(
                game_id=w_id * 1000 + count,
                length_plies=40 + (count % 20),
                result="1-0" if count % 2 == 0 else "1/2-1/2",
                resigned=count % 3 == 0,
                resigned_side_white=True,
                would_have_resigned=False,
                is_false_resign=False,
                duration_sec=1.5,
                total_simulations=500,
                model_version=1,
            )
            try:
                tracker.record_game(summary)
                tracker.record_batch_inference(16, 32)
                tracker.record_train_step({"policy_entropy": 2.5, "target_entropy": 2.4})
            except Exception as e:
                exceptions.append(e)
            time.sleep(0.001)

    def reader_worker():
        while not stop_event.is_set():
            try:
                metrics = tracker.compute_metrics()
                assert "average_game_length" in metrics
                assert "draw_rate" in metrics
            except Exception as e:
                exceptions.append(e)
            time.sleep(0.002)

    threads = [threading.Thread(target=writer_worker, args=(i,)) for i in range(8)]
    reader = threading.Thread(target=reader_worker)

    for t in threads:
        t.start()
    reader.start()

    for t in threads:
        t.join()
    stop_event.set()
    reader.join()

    assert len(exceptions) == 0, f"Encountered concurrency exceptions: {exceptions}"
    assert tracker.total_games == 800, f"Expected 800 total games, got {tracker.total_games}"


# ── ZC-137: Soak Test Runner allow_resignation=True ───────────────────────────


def test_zc137_soak_test_runner_allow_resignation():
    """Verify scripts/soak_test_runner.py instantiates SelfPlayWorker with allow_resignation=True."""
    from pathlib import Path
    soak_script = Path("scripts/soak_test_runner.py").read_text(encoding="utf-8")
    assert "allow_resignation=True" in soak_script
    assert "disable_resign_prob=0.10" in soak_script


# ── ZC-138: MCTS Cache Cleared on Model Version Update ────────────────────────


def test_zc138_mcts_nn_cache_cleared_on_model_version_update():
    """Verify SelfPlayGame clears MCTS cache when aggregator.last_model_version increases."""
    class MockClient:
        def evaluate_leaves(self, states, timeout=None):
            n = states.shape[0]
            return np.zeros((n, 4672), dtype=np.float32), np.zeros((n, 3), dtype=np.float32), 1

    aggregator = WorkerBatchAggregator(client=MockClient(), max_batch_size=1)
    aggregator.last_model_version = 1

    game = SelfPlayGame(
        game_id=1,
        aggregator=aggregator,
        game_type="chess",
        full_search_sims=5,
        fast_search_sims=2,
        max_plies=2,
        use_book=False,
    )
    assert game._last_model_version == 1

    # Wrap MCTS to spy on clear() calls
    class MCTSWrapper:
        def __init__(self, inner):
            self._inner = inner
            self.clear_calls = 0

        def clear(self):
            self.clear_calls += 1
            self._inner.clear()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    wrapper = MCTSWrapper(game.mcts)
    game.mcts = wrapper

    # Bump model version before search
    aggregator.last_model_version = 2

    # Run play_game
    game.play_game()
    assert wrapper.clear_calls >= 1, "MCTS cache must be cleared when model version increases"
    assert game._last_model_version == 2
