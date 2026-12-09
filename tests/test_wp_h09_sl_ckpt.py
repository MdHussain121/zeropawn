"""Tests for Work Package WP-H09-SL-CKPT remediation.

Issues covered:
- ZC-092: Validation loss evaluates with true un-smoothed cross-entropy.
- ZC-093: AdamW excludes BatchNorm affine weights and biases from weight decay.
- ZC-094: evaluate() returns dict with "total_loss" and standard schema on 0 samples.
- ZC-095: Checkpoint loaders reject copies of quarantined/disqualified artifacts by SHA-256.
- ZC-096: Registry upsert matches by id/path (not sha alone) and locks via FileLock.
- ZC-097: _atomic_torch_save and atomic_torch_save open with write access for os.fsync.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from python.common.artifacts import atomic_torch_save
from python.common.quarantine import QuarantineManager
from python.model.checkpoint_registry import (
    compute_sha256,
    load_registry,
    upsert_registry_entry,
    verify_checkpoint_identity,
    write_registry,
)
from python.model.checkpoint_schema import (
    CheckpointSchemaError,
    validate_checkpoint_schema,
)
from python.constants import PLANES_SHAPE
from python.model.chess_net import ChessNet
from python.train import train_supervised as train_supervised_module
from python.train.train_supervised import (
    _atomic_torch_save,
    evaluate,
)


# ── ZC-092: Validation loss without label smoothing ──────────────────────────


def test_zc092_validation_loss_evaluates_unsmoothed():
    """ZC-092: evaluate() computes true un-smoothed cross-entropy."""
    model = ChessNet(num_blocks=1, num_filters=16)
    model.eval()

    # Create a batch of 2 samples
    planes = torch.zeros((2, *PLANES_SHAPE), dtype=torch.float32)
    moves = torch.tensor([10, 20], dtype=torch.long)
    value_targets = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
    plies = torch.tensor([15, 15], dtype=torch.long)
    legal_mask = torch.zeros((2, 4672), dtype=torch.bool)
    legal_mask[0, 10] = True
    legal_mask[0, 11] = True
    legal_mask[1, 20] = True
    legal_mask[1, 21] = True

    batch = {
        "planes": planes,
        "move": moves,
        "value_target": value_targets,
        "ply": plies,
        "legal_mask": legal_mask,
    }

    metrics = evaluate(model, [batch], device="cpu")

    # Manually compute un-smoothed legal-masked cross entropy (matches evaluate())
    with torch.no_grad():
        logits, _ = model(planes)
        masked_logits = logits.float().masked_fill(~legal_mask, -1e9)
        expected_policy_loss = F.cross_entropy(masked_logits, moves).item()

    assert abs(metrics["policy_loss"] - expected_policy_loss) < 1e-5


# ── ZC-093: AdamW weight decay excludes BatchNorm scales and biases ──────────


def _train_tiny_and_capture_adamw_groups(tmp_path, monkeypatch, inject_defect=False):
    """Run the real ``train_supervised`` on a tiny synthetic split and capture
    the ``optim_groups`` actually handed to ``torch.optim.AdamW``.

    With ``inject_defect=True`` the captured groups are rewritten to the
    pre-ZC-093 shape (a single fully-decayed group) before reaching AdamW,
    which is used to prove the assertions below detect the original defect.
    """
    import numpy as np
    from types import SimpleNamespace

    from python.data.build_dataset import save_dataset_split
    from python.train.train_supervised import train_supervised

    fake_repo = tmp_path / "repo"
    (fake_repo / "models").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("python.common.artifacts.repo_root", lambda: fake_repo)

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

    ds_dir = tmp_path / "synth"
    save_dataset_split(ds_dir / "train", make_rows(4), "train")
    save_dataset_split(ds_dir / "val", make_rows(4), "val")

    real_adamw = torch.optim.AdamW
    captured: dict = {}

    class _ChessNetSpy(ChessNet):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured["model"] = self

    def _adamw_spy(params, *args, **kwargs):
        groups = [dict(g) for g in params]
        if inject_defect:
            # Original defect shape: one group, every parameter decayed.
            all_params = [p for g in groups for p in g["params"]]
            groups = [{"params": all_params, "weight_decay": 1e-4}]
        captured["groups"] = groups
        return real_adamw(groups, *args, **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", _adamw_spy)
    monkeypatch.setattr(train_supervised_module, "ChessNet", _ChessNetSpy)

    train_supervised(
        train_dir=ds_dir / "train",
        val_dir=ds_dir / "val",
        batch_size=4,
        micro_batch_size=2,
        gradient_accumulation_steps=2,
        base_lr=0.001,
        warmup_steps=1,
        epochs=1,
        max_steps=1,
        checkpoint_dir=fake_repo / "models" / "ckpt_zc093",
        log_dir=tmp_path / "runs_zc093",
        num_blocks=2,
        num_filters=32,
        num_workers=0,
        gpu_resident=False,
        allow_uncertified_data=True,
        verify_identity="stat",
        device="cpu",
    )
    assert "groups" in captured and "model" in captured
    return captured["groups"], captured["model"]


def _assert_adamw_param_groups_exclude_1d(groups, model):
    """ZC-093 contract: BatchNorm affine weights/biases (and every other 1-D
    parameter) must sit in the weight_decay=0.0 AdamW group by identity."""
    all_names = dict(model.named_parameters())
    assert len(groups) == 2, (
        f"expected a decay/no-decay split, got {len(groups)} group(s)"
    )
    by_wd = {g["weight_decay"]: g for g in groups}
    assert 0.0 in by_wd, "no weight_decay=0.0 parameter group"
    decay_group = by_wd[1e-4]
    no_decay = by_wd[0.0]
    decay_params = list(decay_group["params"])
    no_decay_params = list(no_decay["params"])
    assert decay_params and no_decay_params

    for name, param in all_names.items():
        if param.ndim <= 1:
            assert any(p is param for p in no_decay_params), (
                f"{name} (ndim={param.ndim}) must have weight_decay=0.0"
            )
        else:
            assert any(p is param for p in decay_params), (
                f"{name} must be in the decayed group"
            )

    bn_params = [(n, p) for n, p in all_names.items() if "bn" in n]
    assert bn_params, "model under test has no BatchNorm parameters"
    for name, param in bn_params:
        assert any(p is param for p in no_decay_params), (
            f"BatchNorm parameter {name} must not be weight-decayed (ZC-093)"
        )

    # Coverage: every trainable parameter appears in exactly one group.
    seen_ids = [id(p) for g in groups for p in g["params"]]
    assert len(seen_ids) == len(set(seen_ids)), "a parameter is in multiple groups"
    assert set(seen_ids) == {id(p) for p in all_names.values()}


def test_zc093_adamw_weight_decay_parameter_groups(tmp_path, monkeypatch):
    """ZC-093: the optimizer train_supervised actually builds puts 1-D
    parameters (BatchNorm scales/biases, biases) in the weight_decay=0.0 group."""
    groups, model = _train_tiny_and_capture_adamw_groups(tmp_path, monkeypatch)
    _assert_adamw_param_groups_exclude_1d(groups, model)


# ── ZC-094: evaluate() on empty validation loader returns complete schema ────


def test_zc094_evaluate_empty_dataset_has_total_loss():
    """ZC-094: evaluate() returns total_loss on 0 samples instead of crashing."""
    model = ChessNet(num_blocks=1, num_filters=16)
    metrics = evaluate(model, [], device="cpu")

    assert "total_loss" in metrics
    assert "policy_loss" in metrics
    assert "wdl_loss" in metrics
    assert "top1" in metrics
    assert "top3" in metrics
    assert "entropy" in metrics
    assert metrics["total_loss"] == 0.0


# ── ZC-095: Checkpoint loaders reject copies of quarantined artifacts ────────


def test_zc095_checkpoint_loaders_reject_quarantined_copy(tmp_path):
    """ZC-095: Checkpoint loaders reject copies of quarantined/disqualified artifacts."""
    # Write a valid dummy checkpoint
    ckpt_path = tmp_path / "bad_checkpoint.pt"
    _atomic_torch_save(
        {
            "model": ChessNet(num_blocks=2, num_filters=32).state_dict(),
            "checkpoint_format": 1,
            "checkpoint_type": "supervised",
            "num_blocks": 2,
            "num_filters": 32,
            "step": 100,
            "epoch": 1,
            "best_val_loss": 1.5,
        },
        ckpt_path,
    )
    file_sha = compute_sha256(ckpt_path)

    # Register it as quarantined
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    write_registry(
        {
            "version": 1,
            "checkpoints": [
                {
                    "id": "ckpt-bad",
                    "file": str(ckpt_path),
                    "sha256": file_sha,
                    "status": "quarantined",
                    "quarantine": {"reason": "corrupted weights"},
                }
            ],
        },
        tmp_path,
    )

    # Copy to a custom location
    custom_dir = tmp_path / "models"
    custom_dir.mkdir(parents=True, exist_ok=True)
    custom_path = custom_dir / "custom.pt"
    custom_path.write_bytes(ckpt_path.read_bytes())

    # 1. QuarantineManager recognizes hash
    qm = QuarantineManager(repo_root=tmp_path)
    assert qm.is_disqualified_hash(file_sha)

    # 2. validate_checkpoint_schema rejects the copy
    ckpt_data = torch.load(custom_path, weights_only=True)
    with pytest.raises(CheckpointSchemaError, match="quarantined or disqualified"):
        validate_checkpoint_schema(ckpt_data, path=custom_path)

    # 3. verify_checkpoint_identity flags source_status as quarantined
    verdict = verify_checkpoint_identity(custom_path, repo_root=tmp_path)
    assert verdict["status"] == "copied_from_other_path"
    assert verdict["source_status"] == "quarantined"


# ── ZC-096: Registry upsert matches by id/path and locks via FileLock ────────


def test_zc096_registry_upsert_does_not_match_on_hash_alone(tmp_path):
    """ZC-096: Registry upsert matches on id and path, never on content hash alone."""
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    write_registry(
        {
            "version": 1,
            "checkpoints": [
                {
                    "id": "ckpt-original",
                    "file": "models/orig.pt",
                    "sha256": "f" * 64,
                    "status": "verified",
                }
            ],
        },
        tmp_path,
    )

    # Insert a new entry with identical content hash but different id and path
    upsert_registry_entry(
        {
            "id": "ckpt-duplicate-weights",
            "file": "models/duplicate.pt",
            "sha256": "f" * 64,
            "status": "verified",
        },
        tmp_path,
    )

    reg = load_registry(tmp_path)
    ids = [c["id"] for c in reg["checkpoints"]]
    # Both entries must exist; the original must not have been overwritten!
    assert "ckpt-original" in ids
    assert "ckpt-duplicate-weights" in ids
    assert len(reg["checkpoints"]) == 2


# ── ZC-097: Atomic torch save opens with write permissions for os.fsync ──────


def test_zc097_atomic_torch_save_fsync(tmp_path):
    """ZC-097: _atomic_torch_save and atomic_torch_save fsync without Bad file descriptor."""
    save_path = tmp_path / "test_model.pt"
    dummy_state = {"model": {"w": torch.tensor([1.0, 2.0])}, "step": 42}

    # Should not raise OSError ([Errno 9] Bad file descriptor) on any platform
    _atomic_torch_save(dummy_state, save_path)
    assert save_path.is_file()

    loaded = torch.load(save_path, weights_only=True)
    assert loaded["step"] == 42

    # Also test common.artifacts.atomic_torch_save
    save_path2 = tmp_path / "test_model2.pt"
    atomic_torch_save(dummy_state, save_path2)
    assert save_path2.is_file()
