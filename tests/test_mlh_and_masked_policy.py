"""Adoption ADP-10 (loss half) and ADP-13 (MLH auxiliary loss).

Two behaviours are pinned here:

1. ``exact_masked_log_softmax`` puts *zero* probability on illegal actions, but
   ONLY for rows whose mask is exact -- a visits-derived mask must keep the
   historical full-vocabulary normalisation.
2. ``moves_left_loss`` skips rows whose target is the record-v3 "unknown"
   sentinel instead of training on -1 moves left.
"""

from __future__ import annotations

import math

import torch

from python.train.train_rl import exact_masked_log_softmax, moves_left_loss


def _logits() -> torch.Tensor:
    # 3 rows, 5 actions.
    return torch.tensor(
        [
            [2.0, 0.0, 1.0, -1.0, 0.5],
            [0.0, 1.0, 0.0, 3.0, -2.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
        ]
    )


def _mask() -> torch.Tensor:
    mask = torch.zeros((3, 5), dtype=torch.bool)
    mask[0, [0, 2]] = True
    mask[1, [1, 3]] = True
    mask[2, [4]] = True
    return mask


def test_exact_rows_get_zero_illegal_mass():
    logits = _logits()
    mask = _mask()
    exact = torch.tensor([True, False, True])
    out = exact_masked_log_softmax(logits, mask, exact)
    probs = out.exp()

    # Exact row 0: only actions 0 and 2 carry mass.
    assert math.isclose(float(probs[0].sum()), 1.0, rel_tol=1e-5)
    assert float(probs[0][~mask[0]].abs().sum()) < 1e-6
    assert probs[0][0] > probs[0][2]  # 2.0 > 1.0 in the logits

    # Exact row 2: only action 4.
    assert math.isclose(float(probs[2, 4]), 1.0, rel_tol=1e-5)
    assert float(probs[2][:4].abs().sum()) < 1e-6


def test_inexact_rows_keep_legacy_normalisation():
    logits = _logits()
    out = exact_masked_log_softmax(logits, _mask(), torch.tensor([False, False, False]))
    torch.testing.assert_close(out, torch.log_softmax(logits, dim=-1))

    # Row 1 is inexact: even though the mask excludes action 0, the row must keep
    # the unmasked distribution (action 0 keeps its non-zero probability).
    mixed = exact_masked_log_softmax(logits, _mask(), torch.tensor([True, False, True]))
    torch.testing.assert_close(mixed[1], torch.log_softmax(logits, dim=-1)[1])
    assert float(mixed[1].exp()[0]) > 0.0


def test_all_rows_inexact_is_exactly_legacy():
    logits = _logits()
    out = exact_masked_log_softmax(logits, _mask(), None)
    torch.testing.assert_close(out, torch.log_softmax(logits, dim=-1))


def test_empty_mask_row_never_produces_nan():
    logits = _logits()
    mask = _mask()
    mask[0] = False  # corrupt row
    out = exact_masked_log_softmax(logits, mask, torch.tensor([True, False, False]))
    assert torch.isfinite(out).all()


def test_moves_left_loss_skips_unknown_rows():
    pred = torch.tensor([[0.0], [0.0], [5.0]])
    target = torch.tensor([math.e - 1.0, -1.0, 0.0])  # row 1 unknown

    loss = moves_left_loss(pred, target, max_effect=1.0)
    assert loss is not None
    # Only rows 0 and 2 are used; compare against torch's own smooth-L1 so the
    # test pins "which rows", not a hand-derived formula.
    expected = torch.nn.functional.smooth_l1_loss(
        pred.reshape(-1)[[0, 2]], torch.log1p(torch.tensor([math.e - 1.0, 0.0]))
    )
    assert math.isclose(float(loss), float(expected), rel_tol=1e-6)

    # Dropping the unknown row must not change which rows are used.
    loss_only_zero = moves_left_loss(pred[[1]], target[[1]], max_effect=1.0)
    assert loss_only_zero is None


def test_moves_left_loss_is_scaled_by_max_effect():
    pred = torch.zeros((1, 1))
    target = torch.full((1,), math.e - 1.0)
    unit = moves_left_loss(pred, target, max_effect=1.0)
    scaled = moves_left_loss(pred, target, max_effect=0.0345)
    assert math.isclose(float(scaled), float(unit) * 0.0345, rel_tol=1e-6)


def test_moves_left_loss_matches_plain_smooth_l1_without_unknowns():
    pred = torch.tensor([[0.5], [1.0]])
    target = torch.tensor([1.0, 2.0])
    loss = moves_left_loss(pred, target, max_effect=1.0)
    expected = torch.nn.functional.smooth_l1_loss(
        pred.reshape(-1), torch.log1p(target.float())
    )
    assert math.isclose(float(loss), float(expected), rel_tol=1e-6)
