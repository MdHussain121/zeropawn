"""Regression tests for the Syzygy 5-class remapping consumed by the RL pipeline.

Semantics (SY-02, commit c3cc6cc): cursed wins and blessed losses are draws
under FIDE rule 50, identical to the supervised path
(``python.data.dataset._outcome_to_value_target`` with is_syzygy=True).
The DI-06 convention (0/1->W, 3/4->L) is retired; audit S2-02 unified both
paths and ``tests/test_syzygy_mapping_unification_20261103.py`` pins the
SL/RL equality explicitly.
"""

import numpy as np
import pytest
import torch

from python.constants import PLANES_SHAPE
from python.data.dataset_contract import remap_syzygy_outcomes


def test_remap_syzygy_outcomes_numpy():
    raw = np.array([0, 1, 2, 3, 4, 255], dtype=np.int64)
    expected = np.array([0, 1, 1, 1, 2, 255], dtype=np.int64)
    remapped = remap_syzygy_outcomes(raw)
    np.testing.assert_array_equal(remapped, expected)
    # The input must not be mutated in place (contract: returns a new array).
    np.testing.assert_array_equal(raw, np.array([0, 1, 2, 3, 4, 255], dtype=np.int64))

    with pytest.raises(ValueError, match="Invalid Syzygy outcome"):
        remap_syzygy_outcomes(np.array([5, 2], dtype=np.int64))


def test_remap_syzygy_outcomes_torch():
    raw = torch.tensor([0, 1, 2, 3, 4, 255], dtype=torch.long)
    expected = torch.tensor([0, 1, 1, 1, 2, 255], dtype=torch.long)
    remapped = remap_syzygy_outcomes(raw)
    assert torch.equal(remapped, expected)
    # The input must not be mutated in place.
    assert torch.equal(raw, torch.tensor([0, 1, 2, 3, 4, 255], dtype=torch.long))

    with pytest.raises(ValueError, match="Invalid Syzygy outcome"):
        remap_syzygy_outcomes(torch.tensor([-1, 0]))


def test_remap_syzygy_outcomes_scalar():
    assert remap_syzygy_outcomes(0) == 0  # Win -> Win
    assert remap_syzygy_outcomes(1) == 1  # Cursed Win -> Draw (SY-02)
    assert remap_syzygy_outcomes(2) == 1  # Draw -> Draw
    assert remap_syzygy_outcomes(3) == 1  # Blessed Loss -> Draw (SY-02)
    assert remap_syzygy_outcomes(4) == 2  # Loss -> Loss
    assert remap_syzygy_outcomes(255) == 255  # masked passes through
    with pytest.raises(ValueError):
        remap_syzygy_outcomes(99)


def _make_batch(outcomes: list[int], batch_size: int = 5) -> dict:
    """Build a minimal explicit batch_dict for RLTrainer.train_step (CPU)."""
    return {
        "planes": torch.rand(batch_size, *PLANES_SHAPE, dtype=torch.float32),
        "visits": torch.rand(batch_size, 4672, dtype=torch.float32),
        "outcomes": torch.tensor(outcomes, dtype=torch.long),
        "is_full_search": torch.ones(batch_size, dtype=torch.bool),
    }


def test_rl_wdl_loss_safety_gate(tmp_path):
    """Drive the REAL DI-06 gate inside train_rl's WDL loss (audit S21-F04):
    raw 5-class Syzygy labels must raise ValueError from the actual train_step
    path, while properly remapped labels train cleanly."""
    from python.model.chess_net import ChessNet
    from python.train.train_rl import RLTrainer

    model = ChessNet(num_blocks=2, num_filters=32)
    trainer = RLTrainer(
        model=model,
        replay_buffer=None,
        batch_size=5,
        push_freq=1,
        checkpoint_dir=tmp_path / "checkpoints",
        sync_weights_path=tmp_path / "sync_weights.pt",
    )

    # Raw 5-class labels: the production gate must reject them by name.
    raw_batch = _make_batch([0, 1, 2, 3, 4])
    with pytest.raises(ValueError, match="Syzygy 5-class outcomes must be remapped"):
        trainer.train_step(batch_dict=raw_batch)
    # The gate fires before any optimizer movement.
    assert trainer.step_num == 0, "train_step must fail closed before stepping"

    # Control: the remapped labels pass the gate and train cleanly.
    remapped = remap_syzygy_outcomes(torch.tensor([0, 1, 2, 3, 4], dtype=torch.long))
    assert torch.equal(remapped, torch.tensor([0, 1, 1, 1, 2], dtype=torch.long))
    good_batch = _make_batch(remapped.tolist())
    metrics = trainer.train_step(batch_dict=good_batch)
    assert trainer.step_num == 1
    assert metrics["step"] == 1
    assert np.isfinite(metrics["wdl_loss"])

    # All-255 (masked) batches are legal too: wdl_loss is a clean zero.
    masked_batch = _make_batch([255] * 5)
    metrics = trainer.train_step(batch_dict=masked_batch)
    assert metrics["wdl_loss"] == 0.0


def test_remap_matches_supervised_onehot_targets():
    """The RL class-id remap and the SL one-hot mapping must agree for every
    5-class input, after identical one-hot encoding of the RL class ids
    (masked rows stay all-zero on both sides)."""
    from python.data.dataset import _outcome_to_value_target

    raw = np.array([0, 1, 2, 3, 4, 255], dtype=np.int64)
    sl_onehot = _outcome_to_value_target(raw, is_syzygy=True)

    ids = remap_syzygy_outcomes(raw)
    rl_onehot = np.zeros((raw.shape[0], 3), dtype=np.float32)
    valid = ids != 255
    rl_onehot[np.nonzero(valid)[0], ids[valid].astype(np.int64)] = 1.0

    np.testing.assert_allclose(rl_onehot, sl_onehot, atol=0.0)
    np.testing.assert_allclose(
        sl_onehot,
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        atol=0.0,
    )
