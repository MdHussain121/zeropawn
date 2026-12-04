"""Regression tests for ZC-065 and ZC-066 (fail-closed trainer resume/push).

ZC-065: a failed weight push must not be followed by another optimizer step on
top of weights the inference server never adopted. The pending push is retried
BEFORE the step; if it still fails the step is withheld and the error escapes.

ZC-066: a failed ``model.load_state_dict`` during resume must not leave the
replay buffer or its on-disk ``meta.json`` rewritten. The buffer snapshot is
reconciled only after model AND optimizer adoption succeed.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from python.constants import PLANES_SHAPE
from python.model.chess_net import ChessNet
from python.selfplay.replay_buffer import ReplayBuffer
from python.selfplay.worker import SavedPosition
from python.train.train_rl import RLTrainer, WeightPushError


def _positions(n: int, model_version: int = 1) -> list[SavedPosition]:
    out = []
    for i in range(n):
        planes = (np.random.rand(*PLANES_SHAPE) < 0.5).astype(np.float32)
        visits = np.zeros(4672, dtype=np.float32)
        visits[i % 4672] = 1.0
        out.append(
            SavedPosition(
                planes=planes,
                visits=visits,
                outcome=i % 3,
                is_full_search=True,
                model_version=model_version,
                game_id=i + 1,
            )
        )
    return out


class _FlakyServer:
    """Inference-server stand-in whose weight pushes fail until ``fail`` clears."""

    def __init__(self) -> None:
        self.model_version = 0
        self.fail = True
        self.pushed: list[dict] = []

    def load_state_dict_weights(self, state_dict, sync_event=None):
        if self.fail:
            raise RuntimeError("server rejected weights")
        self.pushed.append({k: v.detach().clone() for k, v in state_dict.items()})
        self.model_version += 1
        return self.model_version


def _make_trainer(tmp_path, server=None, buffer_capacity: int = 256) -> RLTrainer:
    buf = ReplayBuffer(buffer_dir=tmp_path / "buf", capacity=buffer_capacity, create_new=True)
    buf.add_positions(_positions(64))
    model = ChessNet(num_blocks=2, num_filters=32)
    return RLTrainer(
        model=model,
        replay_buffer=buf,
        batch_size=8,
        push_freq=1,
        checkpoint_dir=tmp_path / "checkpoints",
        sync_weights_path=tmp_path / "sync_weights.pt",
        direct_server=server,
    )


def test_zc065_failed_push_withholds_next_optimizer_step(tmp_path):
    torch.manual_seed(7)
    np.random.seed(7)
    server = _FlakyServer()
    trainer = _make_trainer(tmp_path, server)
    model = trainer.model

    # Step 1: optimizer advances once, then the push fails.
    with pytest.raises(WeightPushError):
        trainer.train_step()
    assert trainer.step_num == 1
    assert trainer._weight_push_pending is True
    # Compare parameters (optimizer-applied weights), not BatchNorm buffers: a
    # forward pass updates running statistics regardless of optimizer.step().
    after_first = {k: v.detach().clone() for k, v in model.named_parameters()}

    # Step 2: the pending push is retried BEFORE optimizer.step(). It still
    # fails, so the step is withheld: parameters and step_num must not move.
    with pytest.raises(WeightPushError):
        trainer.train_step()
    assert trainer.step_num == 1, "optimizer step advanced on top of un-pushed weights"
    for k, v in model.named_parameters():
        assert torch.equal(v, after_first[k]), f"parameter {k} advanced while push was pending"

    # Step 3: the server recovers. The pending (step-1) weights are published
    # first, then the new step runs and its weights are published too.
    server.fail = False
    metrics = trainer.train_step()
    assert metrics["step"] == 2
    assert trainer.step_num == 2
    assert len(server.pushed) == 2, "expected pending push followed by the new step's push"
    for k, v in after_first.items():
        assert torch.equal(server.pushed[0][k], v), (
            "pending weights were not the ones published first"
        )


def test_zc066_failed_model_load_leaves_buffer_and_meta_untouched(tmp_path, monkeypatch):
    torch.manual_seed(11)
    np.random.seed(11)
    trainer = _make_trainer(tmp_path)
    buf = trainer.replay_buffer

    # Checkpoint while the buffer holds 64 positions at model_version 1.
    trainer.model_version = 1
    ckpt_path = trainer.save_checkpoint(tmp_path / "checkpoints" / "snap.pt")

    # The live buffer then moves ahead in model versions. Resuming the older
    # checkpoint must NOT roll the buffer back (that wipes versions[] and
    # flushes meta.json) before model adoption has been proven to succeed.
    trainer.model_version = 3
    buf.add_positions(_positions(8, model_version=3))
    size_before = buf.size
    added_before = buf.total_added
    head_before = buf.write_head
    versions_before = np.array(buf.versions[: buf.size], copy=True)

    meta_path = tmp_path / "buf" / "meta.json"
    meta_before = meta_path.read_bytes() if meta_path.is_file() else None

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated incompatible state dict")

    monkeypatch.setattr(trainer.model, "load_state_dict", _boom)
    with pytest.raises(RuntimeError, match="simulated incompatible state dict"):
        trainer.load_checkpoint(ckpt_path)

    assert buf.size == size_before, "replay buffer was restored before model adoption succeeded"
    assert buf.total_added == added_before
    assert buf.write_head == head_before
    assert np.array_equal(np.array(buf.versions[: buf.size]), versions_before), (
        "replay buffer versions were rolled back by a failed resume"
    )
    if meta_before is None:
        assert not meta_path.is_file(), "meta.json was created by a failed resume"
    else:
        assert meta_path.read_bytes() == meta_before, "meta.json was rewritten by a failed resume"
