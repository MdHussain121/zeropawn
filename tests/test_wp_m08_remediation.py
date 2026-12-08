"""Regression tests for WP-M08 remediations:
- ZC-203: prune_checkpoints candidate filter includes rl_ckpt_step_*.pt
- ZC-206: Window WDL loss computes weighted average across microbatches (weighted by microbatch size)
- ZC-207: Accumulation remainder scales gradients appropriately on partial window (or drops tail if drop_remainder=True)
- ZC-209: validate_checkpoints.py treats null sha256 as unvalidated without crashing with TypeError
- ZC-236: artifact_lock resolves relative paths against repo root (REPO_ROOT) instead of process CWD
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from python.common.artifacts import (
    PRUNING_GLOB_PATTERNS,
    artifact_lock,
    describe_lock_owner,
    prune_checkpoints,
    repo_root,
    resolve_artifact_path,
)


# ── ZC-203: prune_checkpoints candidate filter includes rl_ckpt_step_*.pt ───


def test_zc203_pruning_glob_patterns_includes_rl_ckpt():
    """Verify PRUNING_GLOB_PATTERNS contains rl_ckpt_step_*.pt."""
    assert "rl_ckpt_step_*.pt" in PRUNING_GLOB_PATTERNS


def test_zc203_prune_checkpoints_prunes_rl_checkpoints(tmp_path):
    """Verify prune_checkpoints prunes older rl_ckpt_step_*.pt keeping newest N."""
    ckpt_dir = tmp_path / "models" / "rl"
    ckpt_dir.mkdir(parents=True)

    # Create 5 synthetic rl_ckpt_step_*.pt files with staggered mtimes
    now = time.time()
    files = []
    for step in [100, 200, 300, 400, 500]:
        p = ckpt_dir / f"rl_ckpt_step_{step}.pt"
        p.write_bytes(b"dummy_weights")
        os.utime(p, (now + step, now + step))
        files.append(p)

    # Prune keeping last 2
    stats = prune_checkpoints(ckpt_dir, keep_last_n=2)

    assert stats["deleted"] == 3
    assert stats["kept"] == 2
    assert not (ckpt_dir / "rl_ckpt_step_100.pt").exists()
    assert not (ckpt_dir / "rl_ckpt_step_200.pt").exists()
    assert not (ckpt_dir / "rl_ckpt_step_300.pt").exists()
    assert (ckpt_dir / "rl_ckpt_step_400.pt").exists()
    assert (ckpt_dir / "rl_ckpt_step_500.pt").exists()


def test_zc203_prune_checkpoints_protects_registered_and_protected(tmp_path):
    """Verify prune_checkpoints never deletes protected artifact names."""
    ckpt_dir = tmp_path / "models" / "rl"
    ckpt_dir.mkdir(parents=True)

    # Create protected files and periodic rl files with distinct mtimes
    now = time.time()
    best = ckpt_dir / "best_model.pt"
    best.write_bytes(b"best")
    live = ckpt_dir / "live_weights.pt"
    live.write_bytes(b"live")

    rl1 = ckpt_dir / "rl_ckpt_step_1.pt"
    rl1.write_bytes(b"rl1")
    os.utime(rl1, (now + 10, now + 10))

    rl2 = ckpt_dir / "rl_ckpt_step_2.pt"
    rl2.write_bytes(b"rl2")
    os.utime(rl2, (now + 20, now + 20))

    stats = prune_checkpoints(ckpt_dir, keep_last_n=1)
    assert best.exists()
    assert live.exists()
    assert rl2.exists()
    assert not rl1.exists()


# ── ZC-206: Window loss averages weighted by microbatch size ─────────────────


def test_zc206_window_losses_weighted_by_microbatch_size(tmp_path, monkeypatch):
    """ZC-206: the REAL train_supervised window aggregation weights microbatch
    losses by microbatch sample count. A window of one 90-sample and one
    10-sample microbatch whose losses are keyed to each size must report the
    size-weighted averages (wdl 0.90 / policy 0.10) in the durable telemetry —
    the unweighted mean (0.5 / 0.5) must be distinguishable from this.

    Only the two true boundaries are controlled: the data pipeline (a loader
    yielding two uneven microbatches) and the low-level SGD step (loss values).
    The window loop, the mb_size bookkeeping and the weighted aggregation in
    python/train/train_supervised.py run for real."""
    import python.train.train_supervised as ts_module
    from python.constants import NUM_ACTIONS, PLANES_SHAPE

    def _write_split(split_dir: Path, n: int, seed: int) -> Path:
        """Tiny valid games_wdl binary split (same layout as the SA5-03 tests)."""
        split_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        planes = rng.random((n, *PLANES_SHAPE), dtype=np.float32)
        planes.tofile(split_dir / "planes.bin")
        np.arange(n, dtype=np.int16).tofile(split_dir / "moves.bin")
        outcomes = np.array([i % 3 for i in range(n)], dtype=np.uint8)
        values = np.zeros((n, 3), dtype=np.float32)
        values[np.arange(n), outcomes] = 1.0
        outcomes.tofile(split_dir / "outcomes.bin")
        values.tofile(split_dir / "value_targets.bin")
        np.full(n, 20, dtype=np.int16).tofile(split_dir / "plies.bin")
        np.arange(n, dtype=np.uint64).tofile(split_dir / "game_ids.bin")
        (split_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "num_samples": n,
                    "split": split_dir.name,
                    "planes_shape": list(PLANES_SHAPE),
                    "role": "games_wdl",
                    "kind": "games",
                    "label_semantics": {"role": "games_wdl", "wdl_supervised": True},
                }
            ),
            encoding="utf-8",
        )
        return split_dir

    train_dir = _write_split(tmp_path / "data" / "train", 100, seed=7)
    val_dir = _write_split(tmp_path / "data" / "val", 8, seed=8)

    def _batch(n: int, seed: int) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        return {
            "planes": torch.rand(n, *PLANES_SHAPE, generator=g),
            "move": torch.randint(0, NUM_ACTIONS, (n,), generator=g),
            "value_target": torch.zeros(n, 3),
            "ply": torch.full((n,), 20, dtype=torch.long),
        }

    # Window = 2 loader microbatches: 90 samples then 10 (uneven on purpose).
    train_batches = [_batch(90, seed=11), _batch(10, seed=12)]
    val_batches = [_batch(8, seed=13)]

    class _FixedBatchesLoader:
        """Boundary stand-in for torch DataLoader with preset batch sizes."""

        def __init__(self, batches, **kwargs):
            self._batches = batches

        def __len__(self):
            return len(self._batches)

        def __iter__(self):
            return iter(self._batches)

    loader_calls: list[list[int]] = []

    def _fake_dataloader(dataset, **kwargs):
        # Construction order inside train_supervised: train first, then val.
        loader_calls.append([b["planes"].shape[0] for b in dataset])
        batches = train_batches if len(loader_calls) == 1 else val_batches
        return _FixedBatchesLoader(batches)

    monkeypatch.setattr(ts_module, "DataLoader", _fake_dataloader)

    seen_sizes: list[int] = []

    def _fake_train_step(*, model, batch, optimizer, device, **kwargs):
        mb = int(batch["planes"].shape[0])
        seen_sizes.append(mb)
        # Losses keyed to the microbatch size so weighting is observable.
        pol = 1.0 if mb == 10 else 0.0
        wdl = 0.0 if mb == 10 else 1.0
        return 0.0, pol, wdl, 0.0, 0.0, 0.0, False, None

    monkeypatch.setattr(ts_module, "train_step", _fake_train_step)

    ts_module.train_supervised(
        train_dir=train_dir,
        val_dir=val_dir,
        batch_size=100,
        gradient_accumulation_steps=2,  # micro_bs=50, window=2 loader batches
        base_lr=1e-4,
        warmup_steps=0,
        epochs=1,
        max_steps=1,
        checkpoint_dir=tmp_path / "ckpt",
        log_dir=tmp_path / "runs",
        num_workers=0,
        gpu_resident=False,
        num_blocks=1,
        num_filters=8,
        allow_uncertified_data=True,
        verify_identity="none",
    )

    assert seen_sizes == [90, 10], "window must contain the 90- and 10-sample microbatches"
    telemetry_path = tmp_path / "ckpt" / "telemetry.jsonl"
    rows = [
        json.loads(line)
        for line in telemetry_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    step_rows = [r for r in rows if r.get("event") == "train_step"]
    assert len(step_rows) == 1
    row = step_rows[0]
    assert row["window_size"] == 2
    # Size-weighted: pol=(1.0*10+0.0*90)/100=0.10, wdl=(0.0*10+1.0*90)/100=0.90.
    # Unweighted averaging would report 0.5/0.5 — approx() rejects that.
    assert row["policy_loss"] == pytest.approx(0.10, abs=1e-6)
    assert row["wdl_loss"] == pytest.approx(0.90, abs=1e-6)


# ── ZC-207: Accumulation remainder gradient scaling and drop tail ───────────


class SimpleMockModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 2, kernel_size=1, bias=False)
        self.fc_pol = nn.Linear(2 * 8 * 8, 1858, bias=False)
        self.fc_wdl = nn.Linear(2 * 8 * 8, 3, bias=False)

    def forward(self, x):
        h = self.conv(x).flatten(1)
        return self.fc_pol(h), self.fc_wdl(h)


def test_zc207_train_step_grad_diag_on_optimizer_step():
    """Verify train_step returns grad_diag (and no skip) when step_optimizer=True.

    Retargeted (audit 2026-11-28 §8 item 32): the vestigial grad_scale/v_total
    parameters were removed (grad_scale was permanently 1.0 since SL-P1), so
    this now pins the optimizer-step contract those arguments used to gate.
    """
    from python.train.train_supervised import train_step

    model = SimpleMockModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    # Create dummy batch with rank-4 planes
    batch = {
        "planes": torch.ones(2, 4, 8, 8),
        "move": torch.tensor([0, 1], dtype=torch.long),
        "value_target": torch.tensor([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]]),
        "ply": torch.tensor([15, 15]),
    }

    res = train_step(
        model=model,
        batch=batch,
        optimizer=optimizer,
        device=torch.device("cpu"),
        use_autocast=False,
        accum_steps=2,
        step_optimizer=True,
        zero_grad=True,
    )

    assert res[6] is False  # not skipped
    assert res[7] is not None  # grad_diag present on optimizer step


def test_zc207_train_supervised_accepts_drop_remainder_argument():
    """Verify train_supervised signature accepts drop_remainder."""
    import inspect
    from python.train.train_supervised import train_supervised

    sig = inspect.signature(train_supervised)
    assert "drop_remainder" in sig.parameters
    assert sig.parameters["drop_remainder"].default is False


# ── ZC-209: validate_checkpoints.py handles sha256: null ────────────────────


def test_zc209_validate_checkpoints_null_sha256(tmp_path, monkeypatch):
    """Verify validate_checkpoints.py treats null sha256 as unvalidated without raising TypeError."""
    import scripts.validate_checkpoints as vc

    # Setup fake registry with sha256: null
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    ckpt_file = models_dir / "test_ckpt.pt"
    ckpt_file.write_bytes(b"content_for_hash")

    reg_dir = tmp_path / "docs"
    reg_dir.mkdir(parents=True)
    reg_path = reg_dir / "checkpoint_registry.json"

    registry_data = {
        "checkpoints": [
            {
                "id": "ckpt-null-sha",
                "file": "models/test_ckpt.pt",
                "sha256": None,
                "status": "missing",
            },
            {
                "id": "ckpt-null-unverified",
                "file": "models/test_ckpt.pt",
                "sha256": None,
                "status": "unverified",
            },
        ]
    }
    reg_path.write_text(json.dumps(registry_data), encoding="utf-8")

    monkeypatch.setattr(vc, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["validate_checkpoints.py"])

    # Must exit with code 0 (no failures) and not raise TypeError
    exit_code = vc.main()
    assert exit_code == 0


# ── ZC-236: artifact_lock resolves relative to repo root ─────────────────────


def test_zc236_artifact_lock_resolves_relative_to_repo_root(tmp_path, monkeypatch):
    """Verify artifact_lock resolves relative paths against repo_root(), not process CWD."""
    root = repo_root()
    expected_resolved = root / "models" / "synthetic_test_zc236.pt"

    # Change working directory to tmp_path
    monkeypatch.chdir(tmp_path)
    assert Path.cwd() == tmp_path

    # Calling artifact_lock with a relative path should resolve to repo_root()
    rel_path = "models/synthetic_test_zc236.pt"
    with artifact_lock(rel_path, timeout=1.0, owner="test-zc236") as lock_dest:
        assert lock_dest == expected_resolved
        # The lock file must exist under repo_root(), not in tmp_path
        expected_lock = expected_resolved.with_name(expected_resolved.name + ".lock")
        assert expected_lock.is_file()
        assert not (tmp_path / "models" / "synthetic_test_zc236.pt.lock").exists()


def test_zc236_describe_lock_owner_resolves_relative_to_repo_root(tmp_path, monkeypatch):
    """Verify describe_lock_owner resolves relative paths against repo_root()."""
    root = repo_root()
    rel_path = "models/synthetic_test_zc236_owner.pt"
    resolved = resolve_artifact_path(rel_path)

    owner_file = resolved.with_name(resolved.name + ".lock.owner")
    owner_file.parent.mkdir(parents=True, exist_ok=True)
    owner_file.write_text(
        json.dumps(
            {
                "pid": 99999,
                "owner": "test_owner",
                "host": "localhost",
                "acquired_at": time.time(),
            }
        ),
        encoding="utf-8",
    )

    try:
        # Switch CWD away to tmp_path
        monkeypatch.chdir(tmp_path)
        desc = describe_lock_owner(rel_path)
        assert "pid=99999" in desc
        assert "test_owner" in desc
    finally:
        owner_file.unlink(missing_ok=True)
