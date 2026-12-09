"""Regression tests for WP7 Wave 2C (S07, S08, S11)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from python.constants import BOARD_SIZE, NUM_ACTIONS, NUM_PLANES
from python.selfplay.replay_buffer import (
    BufferIntegrityError,
    ReplayBuffer,
    ReplayRecordValidationError,
    SavedPosition,
    _load_tactical_positions_from_csv_with_offset,
)


def _make_valid_pos(game_id: int = 1, model_version: int = 1, **kwargs) -> SavedPosition:
    planes = np.zeros((NUM_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    visits = np.zeros((NUM_ACTIONS,), dtype=np.float32)
    visits[0] = 1.0
    return SavedPosition(
        planes=planes,
        visits=visits,
        outcome=0,
        is_full_search=True,
        model_version=model_version,
        game_id=game_id,
        **kwargs,
    )


def test_s07_f04_close_clears_human_gpu_and_cache_masks(tmp_path: Path) -> None:
    buf = ReplayBuffer(capacity=16, buffer_dir=tmp_path / "rb")
    buf._human_gpu_planes = torch.zeros((2, NUM_PLANES, BOARD_SIZE, BOARD_SIZE))
    buf._human_gpu_moves = torch.zeros((2,), dtype=torch.int64)
    buf._human_gpu_outcomes = torch.zeros((2,), dtype=torch.int64)
    buf._human_gpu_masks = torch.zeros((2, NUM_ACTIONS), dtype=torch.bool)
    buf._human_cache_masks = np.zeros((2, NUM_ACTIONS), dtype=np.bool_)
    buf._human_cache_size = 2

    buf.close()

    assert buf._human_gpu_masks is None
    assert buf._human_cache_masks is None
    assert buf._human_cache_size == 0


def test_s07_f03_load_human_cache_gpu_clears_stale_cpu_masks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buf = ReplayBuffer(capacity=16, buffer_dir=tmp_path / "rb")
    fake_ds = MagicMock()
    fake_ds.__len__.return_value = 2
    fake_ds.planes = np.zeros((2, NUM_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    fake_ds.moves = np.zeros((2,), dtype=np.int64)
    fake_ds.outcomes = np.zeros((2,), dtype=np.int64)
    fake_ds.masks = None
    fake_ds.is_syzygy = False
    fake_ds.metadata = {}
    buf.human_dataset = fake_ds
    buf._human_cache_masks = np.ones((2, NUM_ACTIONS), dtype=np.bool_)

    fake_dev = MagicMock()
    fake_dev.type = "cuda"
    monkeypatch.setattr(torch, "device", lambda *a, **kw: fake_dev)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _d: (8 * 1024**3, 8 * 1024**3)
    )

    class _FakeTensor:
        def __init__(self, shape=(2,)):
            self.nbytes = 16
            self.device = fake_dev
            self.shape = shape

        def to(self, *args, **kwargs):
            return self

    monkeypatch.setattr(torch, "from_numpy", lambda arr: _FakeTensor(arr.shape))

    buf._load_human_cache(cache_size=2, device="cuda")

    assert buf._human_cache_masks is None


def test_s07_f05_tactical_csv_offset_tracks_rows_consumed(tmp_path: Path) -> None:
    csv_path = tmp_path / "tactics.csv"
    start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    # Rows 0, 1: illegal moves; Row 2: valid (e2e4 -> e7e5); Row 3: valid (d2d4 -> d7d5)
    csv_path.write_text(
        "PuzzleId,FEN,Moves\n"
        f"p0,{start_fen},zzzz zzzz\n"
        f"p1,{start_fen},yyyy yyyy\n"
        f"p2,{start_fen},e2e4 e7e5\n"
        f"p3,{start_fen},d2d4 d7d5\n",
        encoding="utf-8",
    )

    _, moves1, _, next_off = _load_tactical_positions_from_csv_with_offset(
        csv_path, max_positions=1, offset=0
    )
    assert len(moves1) == 1
    assert next_off == 3  # consumed 3 data rows (2 illegal + 1 valid), not 1

    _, moves2, _, next_off2 = _load_tactical_positions_from_csv_with_offset(
        csv_path, max_positions=1, offset=next_off
    )
    assert len(moves2) == 1
    assert int(moves2[0]) != int(moves1[0])
    assert next_off2 == 4


def test_s07_f06_sidecar_validation_rejects_and_counts(tmp_path: Path) -> None:
    buf = ReplayBuffer(capacity=16, buffer_dir=tmp_path / "rb")
    try:
        bad_mask_pos = _make_valid_pos(legal_mask=np.zeros((3,), dtype=np.uint8))
        with pytest.raises(ReplayRecordValidationError):
            buf.add_positions([bad_mask_pos])
        assert buf.rejected_records == 1

        bad_extra_pos = _make_valid_pos(plies_left="not_a_number")
        with pytest.raises(ReplayRecordValidationError):
            buf.add_positions([bad_extra_pos])
        assert buf.rejected_records == 2
    finally:
        buf.close()


def test_s07_f10_vram_clamp_respects_small_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    buf = ReplayBuffer(capacity=16, buffer_dir=tmp_path / "rb")
    try:
        fake_dev = MagicMock()
        fake_dev.type = "cuda"
        monkeypatch.setattr(torch, "device", lambda *a, **kw: fake_dev)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        # 2.0 GB headroom + 5 MB free -> max_safe_cap is well below 1000
        monkeypatch.setattr(
            torch.cuda,
            "mem_get_info",
            lambda _d: (int(2.0 * 1024**3) + 5 * 1024**2, 4 * 1024**3),
        )
        captured = {}

        class _FakeGpuCache:
            def __init__(self, capacity, **_kw):
                captured["capacity"] = capacity
                self.capacity = capacity
                self.device = fake_dev

            def __len__(self):
                return 0

            def close(self):
                pass

        monkeypatch.setattr(
            "python.selfplay.replay_buffer.GpuResidentReplayCache",
            _FakeGpuCache,
        )
        # Still need estimate_sample_bytes on the mocked class
        _FakeGpuCache.estimate_sample_bytes = staticmethod(lambda c, h, w, a: 100_000)

        buf.enable_gpu_cache(capacity=20_000, device="cuda")
        assert 1 <= captured["capacity"] < 1000
        assert captured["capacity"] <= (5 * 1024**2) // 100_000
    finally:
        buf.close()


def test_s07_f17_save_meta_failure_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    buf = ReplayBuffer(capacity=16, buffer_dir=tmp_path / "rb")
    buf.add_positions([_make_valid_pos()])

    monkeypatch.setattr(
        os, "replace", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full"))
    )
    with pytest.raises(BufferIntegrityError):
        buf.write_shard_checksums()

    with caplog.at_level(logging.WARNING):
        buf.close()
    assert any("durability warning" in r.message for r in caplog.records)


def test_s07_f19_checksums_include_sidecars_and_reject_in_memory(tmp_path: Path) -> None:
    mem_buf = ReplayBuffer(capacity=8, buffer_dir=tmp_path / "mem", in_memory=True)
    with pytest.raises(RuntimeError):
        mem_buf.compute_shard_checksums()
    mem_buf.close()

    disk_buf = ReplayBuffer(capacity=8, buffer_dir=tmp_path / "rb")
    try:
        disk_buf.add_positions([_make_valid_pos()])
        sums = disk_buf.compute_shard_checksums(include_sidecars=True)
        assert "masks" in sums
        assert "extras" in sums
    finally:
        disk_buf.close()


def test_s07_f20_add_positions_stages_gpu_tensors_outside_lock(tmp_path: Path) -> None:
    buf = ReplayBuffer(capacity=16, buffer_dir=tmp_path / "rb")
    try:
        cache = buf.enable_gpu_cache(capacity=16, device="cpu")
        seen_types = []
        orig_add = cache.add_positions

        def _spy_add(**kwargs):
            seen_types.append(type(kwargs["planes"]))
            return orig_add(**kwargs)

        cache.add_positions = _spy_add  # type: ignore[method-assign]
        buf.add_positions([_make_valid_pos()])
        assert seen_types == [torch.Tensor]
    finally:
        buf.close()


# ============================================================================
# S08 regression tests
# ============================================================================


def test_s08_f05_selfplay_game_reuse_tree_opt_out() -> None:
    from python.selfplay.worker import SelfPlayGame, WorkerBatchAggregator

    agg = WorkerBatchAggregator(client=MagicMock(), deterministic=True)
    game = SelfPlayGame(game_id=1, aggregator=agg, use_book=False, reuse_tree=False)
    try:
        assert game.reuse_tree is False
        assert game.mcts_config.reuse_tree is False
    finally:
        game.close()


def test_s08_f09_worker_slot_allocator_validates_inputs() -> None:
    from python.selfplay.ipc import WorkerSlotAllocator

    with pytest.raises(ValueError, match="num_workers"):
        WorkerSlotAllocator(num_workers=0, capacity=4096)
    with pytest.raises(ValueError, match="capacity"):
        WorkerSlotAllocator(num_workers=2, capacity=0)

    alloc = WorkerSlotAllocator(num_workers=3, capacity=10)
    assert alloc.get_worker_slots(0) == range(0, 3)
    assert alloc.get_worker_slots(2) == range(6, 9)


def test_s08_f11_metrics_csv_upgrade_preserves_quoted_commas(tmp_path: Path) -> None:
    from python.selfplay.metrics import MetricsTracker

    csv_path = tmp_path / "metrics.csv"
    # Legacy CSV without tactical_mix_ratio and with a quoted comma in a field
    csv_path.write_text(
        'step,human_mix_ratio,notes\n'
        '1,0.5,"ckpt,v1"\n'
        '2,0.25\n',
        encoding="utf-8",
    )
    tracker = MetricsTracker(log_dir=tmp_path / "tb", csv_path=csv_path)
    tracker.close()

    import csv as _csv

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        rows = list(_csv.reader(f))
    header = rows[0]
    t_idx = header.index("tactical_mix_ratio")
    n_idx = header.index("notes")
    assert rows[1][t_idx] == "0.0"
    assert rows[1][n_idx] == "ckpt,v1"
    assert rows[2][t_idx] == "0.0"


def test_s08_f12_current_fill_rate_uses_window_counters() -> None:
    from python.selfplay.inference_server import InferenceServer

    srv = InferenceServer(max_batch_size=16, device="cpu")
    with srv._window_lock:
        srv.total_batches = 10
        srv.total_batch_size_sum = 160
        srv._window_batches = 1
        srv._window_evaluations = 4
    assert srv.current_fill_rate == pytest.approx(4 / 16)
    srv.get_window_stats()
    assert srv.current_fill_rate == 0.0


def test_s08_f18_f19_tablebase_resolve_and_reopen(tmp_path: Path) -> None:
    from python.selfplay.tb_adjudicate import TablebaseAdjudicator

    TablebaseAdjudicator.reset_instance()
    try:
        tb_dir = tmp_path / "syzygy"
        tb_dir.mkdir()
        adj = TablebaseAdjudicator.get_instance(tablebase_path=tb_dir)
        assert adj.tablebase is not None
        adj.close()
        assert adj.tablebase is None

        adj2 = TablebaseAdjudicator.get_instance(tablebase_path=tb_dir)
        assert adj2.tablebase is not None
    finally:
        TablebaseAdjudicator.reset_instance()


def test_s08_f20_accepts_return_moves_left_shared_and_cached() -> None:
    from python.selfplay.ipc import accepts_return_moves_left

    calls = 0

    def fn_with_mlh(x, return_moves_left=False):
        nonlocal calls
        calls += 1
        return x

    def fn_without_mlh(x):
        return x

    assert accepts_return_moves_left(fn_with_mlh) is True
    assert accepts_return_moves_left(fn_with_mlh) is True
    assert accepts_return_moves_left(fn_without_mlh) is False


def test_s08_f22_worker_runner_loop_backs_off_on_inference_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from python.selfplay.worker import InferenceError, SelfPlayWorker

    sleeps: list[float] = []
    monkeypatch.setattr("python.selfplay.worker.time.sleep", lambda s: sleeps.append(s))

    client = MagicMock()
    worker = SelfPlayWorker(worker_id=0, client=client, num_concurrent_games=1, use_book=False)
    worker.running = True

    attempts = 0

    class _FailGame:
        def __init__(self, **_kw):
            pass

        def play_game(self):
            nonlocal attempts
            attempts += 1
            if attempts >= 3:
                worker.running = False
            raise InferenceError("dead")

        def close(self):
            pass

    monkeypatch.setattr("python.selfplay.worker.SelfPlayGame", _FailGame)
    worker._game_runner_loop()

    assert len(sleeps) >= 2
    assert sleeps[1] > sleeps[0]


# ============================================================================
# S11 regression tests
# ============================================================================


def _write_minimal_split(split_dir: Path, num_samples: int = 2, outcomes=None, moves=None, role: str = "games_wdl") -> None:
    import json
    from python.data.dataset_contract import SCHEMA_VERSION

    split_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "num_samples": num_samples,
        "planes_shape": [NUM_PLANES, BOARD_SIZE, BOARD_SIZE],
        "schema_version": SCHEMA_VERSION,
        "role": role,
    }
    (split_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    np.zeros((num_samples, NUM_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.float32).tofile(
        split_dir / "planes.bin"
    )
    mv = np.zeros((num_samples,), dtype=np.int16) if moves is None else np.asarray(moves, dtype=np.int16)
    mv.tofile(split_dir / "moves.bin")
    oc = np.zeros((num_samples,), dtype=np.uint8) if outcomes is None else np.asarray(outcomes, dtype=np.uint8)
    oc.tofile(split_dir / "outcomes.bin")
    np.arange(1, num_samples + 1, dtype=np.uint64).tofile(split_dir / "game_ids.bin")
    np.full((num_samples,), 10, dtype=np.int16).tofile(split_dir / "plies.bin")
    np.ones((num_samples,), dtype=np.uint8).tofile(split_dir / "stm.bin")


def test_s11_f06_disk_space_check_raises_outside_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    from types import SimpleNamespace
    from python.data.build_dataset import build_binary_dataset

    monkeypatch.setattr(
        shutil, "disk_usage", lambda _p: SimpleNamespace(free=10 * 1024 * 1024)
    )
    pgn = tmp_path / "empty.pgn"
    pgn.write_text("", encoding="utf-8")
    with pytest.raises(OSError, match="Insufficient disk space"):
        build_binary_dataset(pgn, output_dir=tmp_path / "out")


def test_s11_f07_cross_split_conflict_compares_full_target_sets(tmp_path: Path) -> None:
    from python.data.dataset_validation import _check_pair_integrity

    a_dir = tmp_path / "train"
    b_dir = tmp_path / "val"
    # Identical planes on all rows: a has moves [1, 1], b has moves [1, 2]
    _write_minimal_split(a_dir, num_samples=2, moves=[1, 1])
    _write_minimal_split(b_dir, num_samples=2, moves=[1, 2])
    np.arange(10, 12, dtype=np.uint64).tofile(b_dir / "game_ids.bin")

    results = _check_pair_integrity(a_dir, b_dir, exhaustive_states=True, max_bounded_rows=100)
    overlap = next(r for r in results if r.name == "encoded_state_overlap")
    assert "conflicting-target: 1" in overlap.detail


def test_s11_f08_unresolved_role_emits_not_applicable(tmp_path: Path) -> None:
    import json
    from python.data.dataset_validation import CheckStatus, validate_split

    split_dir = tmp_path / "train"
    _write_minimal_split(split_dir, num_samples=2)
    meta = json.loads((split_dir / "metadata.json").read_text(encoding="utf-8"))
    del meta["role"]
    (split_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    rep = validate_split(split_dir, role=None)
    by_name = {c.name: c for c in rep.results}
    assert by_name["outcome_domain"].status == CheckStatus.NOT_APPLICABLE
    assert by_name["role_label_availability"].status == CheckStatus.NOT_APPLICABLE


def test_s11_f09_corrupt_metadata_handled_by_verify_and_gate(tmp_path: Path) -> None:
    from python.data.dataset_contract import DatasetContractError
    from python.data.dataset_validation import (
        RECEIPT_NAME,
        require_validated_dataset,
        verify_receipt,
    )

    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    (ds_dir / "metadata.json").write_text("{corrupt json", encoding="utf-8")
    (ds_dir / RECEIPT_NAME).write_text('{"files": {}}', encoding="utf-8")

    ok, reasons, _ = verify_receipt(ds_dir, deep=False)
    assert ok is False
    assert any("metadata.json" in r for r in reasons)

    with pytest.raises(DatasetContractError, match="invalid metadata.json"):
        require_validated_dataset(ds_dir)


def test_s11_f11_f17_loader_strict_size_and_syzygy_value_targets(tmp_path: Path) -> None:
    from python.data.dataset import BinaryChessDataset, GpuResidentDataLoader

    split_dir = tmp_path / "train"
    _write_minimal_split(split_dir, num_samples=2, outcomes=[0, 4], role="endgame_syzygy")

    # S11-F17: value_targets.bin with syzygy outcomes {0, 4} and exact size
    vt = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    vt.tofile(split_dir / "value_targets.bin")
    ds = BinaryChessDataset(split_dir)
    assert ds.value_targets is not None
    ds.close()

    # S11-F17: trailing bytes on stm.bin rejected with exact=True
    (split_dir / "stm.bin").write_bytes(b"\x01\x00\x00")
    with pytest.raises(ValueError, match="trailing data"):
        BinaryChessDataset(split_dir)
    np.ones((2,), dtype=np.uint8).tofile(split_dir / "stm.bin")

    # S11-F11: GpuResidentDataLoader rejects truncated game_ids.bin
    (split_dir / "game_ids.bin").write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="game_ids.bin"):
        GpuResidentDataLoader(split_dir, batch_size=2, device="cpu")


def test_s11_f14_f15_combined_is_tactical_and_single_source_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from python.data.dataset import (
        BinaryChessDataset,
        GpuResidentDataLoader,
        SourceAwareCombinedDataset,
    )

    m_dir = tmp_path / "master"
    t_dir = tmp_path / "tactics"
    _write_minimal_split(m_dir, num_samples=2, outcomes=[0, 1])
    _write_minimal_split(t_dir, num_samples=2, outcomes=[0, 1], role="endgame_syzygy")

    m_ds = BinaryChessDataset(m_dir, is_tactical=False)
    t_ds = BinaryChessDataset(t_dir, is_tactical=True)
    try:
        comb = SourceAwareCombinedDataset(m_ds, t_ds, tactics_ratio=0.5)
        assert bool(comb[2]["is_tactical"].item()) is True
    finally:
        m_ds.close()
        t_ds.close()

    # S11-F15: all-tactical dataset with 0 < tactics_ratio < 1 logs warning
    all_tac = tmp_path / "all_tac"
    _write_minimal_split(all_tac, num_samples=2, outcomes=[255, 255], role="policy_tactics")
    with caplog.at_level(logging.WARNING):
        loader = GpuResidentDataLoader(
            all_tac, batch_size=2, device="cpu", tactics_ratio=0.25
        )
        loader.close()
    assert any("single-source dataset" in r.message for r in caplog.records)
