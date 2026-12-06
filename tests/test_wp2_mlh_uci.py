"""WP2 remediation (audit 2026-12-06), S13-F12: the UCI MLH evaluation path.

- In MLH mode (MLHWeight > 0) the single-leaf callback ran the full model TWICE
  per evaluation — ``model(t)`` for (policy, value) and then
  ``forward_with_aux(t)`` — although ``forward_with_aux`` already returns policy
  and value. MLH mode must be a SINGLE ``forward_with_aux`` pass.
- Corollary: the batched callback (BatchSize>1) never produced a moves-left
  third element at all, so the MLH selection term was inert in batched UCI
  play. The native batch evaluator accepts (policy, value, moves_left) per
  element, so MLH mode must return it there too.
- At MLHWeight=0 (the default) both callbacks keep the historical 2-tuple,
  single-pass contract.
"""

from __future__ import annotations

import pytest
import torch

import zeropawn_cpp


class _CountingUCIModel:
    """Counts forward passes; deterministic (policy, value, moves_left).

    Outputs scale with the batch dimension like a real net, so both the
    single-leaf callback and the batched callback consume it unchanged.
    """

    def __init__(self) -> None:
        self.forward_calls = 0
        self.aux_calls = 0

    def forward(self, t):
        self.forward_calls += 1
        n = t.shape[0]
        return (
            torch.zeros(n, 4672),
            torch.tile(torch.tensor([[0.0, 1.0, 0.0]]), (n, 1)),
        )

    __call__ = forward

    def forward_with_aux(self, t):
        self.aux_calls += 1
        n = t.shape[0]
        return (
            torch.zeros(n, 4672),
            torch.tile(torch.tensor([[0.0, 1.0, 0.0]]), (n, 1)),
            torch.full((n, 1), 7.0),
        )


def _uci_engine_with_model(mlh_weight: float):
    from python.uci.uci_engine import UCIEngine

    engine = UCIEngine(device="cpu", use_book=False, checkpoint_path="")
    engine.model = _CountingUCIModel()
    engine.mlh_weight = float(mlh_weight)
    engine.mcts_config.mlh_weight = float(mlh_weight)
    return engine


def test_uci_eval_callback_runs_the_model_once_in_mlh_mode():
    """S13-F12: MLH mode must not double inference; forward_with_aux alone
    supplies policy, value AND moves-left."""
    engine = _uci_engine_with_model(mlh_weight=0.3)
    game = zeropawn_cpp.ChessGame()
    out = engine._eval_callback(game)
    assert engine.model.aux_calls == 1
    assert engine.model.forward_calls == 0, (
        "the evaluator ran the full model twice per leaf in MLH mode"
    )
    assert isinstance(out, tuple) and len(out) == 3
    policy, value, moves_left = out
    assert policy.shape == (4672,)
    assert value == pytest.approx(0.0)
    assert moves_left == pytest.approx(7.0)


def test_uci_eval_batch_callback_returns_moves_left():
    """S13-F12 corollary: at BatchSize>1 the MLH term was INERT — the batched
    callback never produced a third element. The native batch evaluator accepts
    (policy, value, moves_left) per element, so MLH mode must return it."""
    engine = _uci_engine_with_model(mlh_weight=0.3)
    games = [zeropawn_cpp.ChessGame() for _ in range(3)]
    out = engine._eval_batch_callback(games)
    assert len(out) == 3
    for element in out:
        assert isinstance(element, tuple) and len(element) == 3, (
            f"batched UCI evaluation returned a {len(element)}-tuple with "
            "MLHWeight>0: the moves-left term is inert at BatchSize>1"
        )
        assert element[2] == pytest.approx(7.0)
    assert engine.model.aux_calls == 1  # one batched pass, not per-leaf doubles
    assert engine.model.forward_calls == 0


def test_uci_eval_default_mlh_off_keeps_2tuple_and_single_pass():
    """At MLHWeight=0 (the default) both callbacks keep the historical shape."""
    engine = _uci_engine_with_model(mlh_weight=0.0)
    game = zeropawn_cpp.ChessGame()
    out = engine._eval_callback(game)
    assert len(out) == 2
    assert engine.model.aux_calls == 0
    assert engine.model.forward_calls == 1

    batch_out = engine._eval_batch_callback([game, game])
    assert all(len(e) == 2 for e in batch_out)
    assert engine.model.aux_calls == 0
