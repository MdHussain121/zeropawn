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
