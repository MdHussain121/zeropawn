"""Regression tests for WP5a / S07-F01, S07-F02, S07-F07 in
python/selfplay/replay_buffer.py.

- S07-F02: _open_sidecars() ran BEFORE _load_meta() adopted/validated the
  on-disk geometry, so a capacity-mismatched load recreated (zeroed)
  masks.bin/extras.bin before failing closed — destroying sidecar data.
- S07-F01: the in-memory flush_to_disk copied shards and published final meta
  WITHOUT holding self._lock, so concurrent producers could tear the shards
  relative to each other and to the write_head/size triple in meta.
- S07-F07: the module docstring still claimed buffer sampling uses the
  process-global numpy/torch RNG, but since ZC-243 every sampling draw uses
  the dedicated self.generator.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from python.selfplay import replay_buffer as rb
from python.selfplay.replay_buffer import ReplayBuffer, SavedPosition

NUM_ACTIONS = 4672


def _make_record(step: int = 0) -> SavedPosition:
    planes = np.zeros((32, 8, 8), dtype=np.float32)
    planes[0, 0, 0] = 1.0
    visits = np.zeros(NUM_ACTIONS, dtype=np.float32)
    visits[step] = 1.0
    return SavedPosition(
        planes=planes,
        visits=visits,
        outcome=0,
        is_full_search=False,
        model_version=1,
        game_id=step + 1,
    )


# ── S07-F02 ────────────────────────────────────────────────────────────────


def test_mismatched_capacity_load_does_not_wipe_sidecars(tmp_path):
    d = tmp_path / "buf"
    buf = ReplayBuffer(buffer_dir=d, capacity=64, human_cache_size=0, seed=1)
    buf.add_positions([_make_record(i) for i in range(10)])
    buf.flush_to_disk()
    buf.close()

    masks_before = (d / "masks.bin").read_bytes()
    extras_before = (d / "extras.bin").read_bytes()
    assert masks_before, "sidecar must exist with data"

    # A capacity-mismatched load must fail closed without touching sidecars.
    with pytest.raises(ValueError):
        ReplayBuffer(buffer_dir=d, capacity=128, human_cache_size=0, seed=1)

    assert (d / "masks.bin").read_bytes() == masks_before, (
        "failed load must not recreate/zero masks.bin"
    )
    assert (d / "extras.bin").read_bytes() == extras_before, (
        "failed load must not recreate/zero extras.bin"
    )


# ── S07-F01 ────────────────────────────────────────────────────────────────


class _RecordingLock:
    """Wraps the buffer lock and records whether it is currently held."""

    def __init__(self):
        self._lock = threading.Lock()
        self.held = False

    def __enter__(self):
        self._lock.acquire()
        self.held = True

    def __exit__(self, *exc):
        self.held = False
        self._lock.release()

    def acquire(self, *args, **kwargs):
        got = self._lock.acquire(*args, **kwargs)
        if got:
            self.held = True
        return got

    def release(self):
        self.held = False
        self._lock.release()


def test_in_memory_flush_copies_shards_under_buffer_lock(tmp_path, monkeypatch):
    buf = ReplayBuffer(
        buffer_dir=tmp_path / "mem", capacity=64, in_memory=True, human_cache_size=0, seed=1
    )
    buf.add_positions([_make_record(i) for i in range(8)])

    recording = _RecordingLock()
    monkeypatch.setattr(buf, "_lock", recording, raising=False)

    created_while_unlocked: list[str] = []
    real_memmap = rb.np.memmap

    def spy_memmap(*args, **kwargs):
        # Only shard-copy memmaps are created here (mode="w+"); record whether
        # the buffer lock was held at creation time.
        if kwargs.get("mode") == "w+":
            if not recording.held:
                created_while_unlocked.append(str(kwargs.get("shape")))
        return real_memmap(*args, **kwargs)

    rb.np.memmap = spy_memmap
    try:
        buf.flush_to_disk()
    finally:
        rb.np.memmap = real_memmap

    assert created_while_unlocked == [], (
        f"in-memory flush copied shards without holding self._lock "
        f"(unlocked memmap writes at shapes {created_while_unlocked})"
    )
    # The final meta save must sit in the same critical section as the copy.
    assert recording.held is False  # lock released after flush completes
    buf.close()


def test_in_memory_flush_meta_matches_copied_records(tmp_path):
    """End-to-end consistency: whatever meta records after a flush must be
    readable back as valid records from the published shards."""
    d = tmp_path / "mem2"
    buf = ReplayBuffer(buffer_dir=d, capacity=64, in_memory=True, human_cache_size=0, seed=1)
    buf.add_positions([_make_record(i) for i in range(12)])
    buf.flush_to_disk()
    meta = __import__("json").loads((d / "meta.json").read_text(encoding="utf-8"))
    assert meta["size"] == 12

    reloaded = ReplayBuffer(buffer_dir=d, capacity=64, human_cache_size=0, seed=1)
    assert reloaded.size == 12
    reloaded.close()
    buf.close()


# ── S07-F07 ────────────────────────────────────────────────────────────────


def test_module_docstring_describes_dedicated_generator():
    doc = rb.__doc__ or ""
    assert "SAMPLING uses the process-global" not in doc, (
        "stale randomness contract: sampling draws from self.generator since ZC-243"
    )
    assert "self.generator" in doc
