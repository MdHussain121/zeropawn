"""WP5b regression tests (S13-F11 remainder): the encode -> tensor ->
(autocast + channels_last) -> softmax -> (policy, scalar value) evaluator
pattern must have ONE shared source.

The pattern was duplicated 7+ times across python/eval/match_runner.py,
python/uci/uci_engine.py and python/eval/puzzles.py, and the copies had
drifted: match_runner/uci_engine gated autocast + channels_last on
``device == "cuda"`` exact equality (an indexed device like "cuda:0"
silently took a different numerics/perf path) while puzzles.py had the
ZC-149 fix. WP3 fixed the match_runner gate (commit 3f65945) and deferred
the shared-helper extraction because UCIEngine._eval_callback was WP2's
MLH region (S13-F12, landed). This completes the extraction: all three
modules call ``python.eval.position_eval.evaluate_positions``.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import python.eval.match_runner as mr
import python.eval.puzzles as pz
import python.uci.uci_engine as uci_mod
import zeropawn_cpp
from python.constants import NUM_ACTIONS, NUM_PLANES
from python.eval import position_eval
from python.eval.match_runner import MatchRunner
from python.eval.position_eval import evaluate_positions
from python.eval.puzzles import Puzzle, PuzzleEvaluator
from python.model.chess_net import ChessNet
from python.uci.uci_engine import UCIEngine

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def _controlled_model(policy_bias_index: int = 3, policy_bias_value: float = 4.0) -> ChessNet:
    model = ChessNet(num_blocks=1, num_filters=8)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.policy_conv2.bias[policy_bias_index] = policy_bias_value
        model.value_fc2.bias.copy_(torch.tensor([1.5, 0.2, -0.7]))
    model.eval()
    return model


def _runner(device: str = "cpu") -> MatchRunner:
    runner = object.__new__(MatchRunner)
    runner.model = _controlled_model()
    runner.device = device
    runner._lock = threading.Lock()
    return runner


def _uci_engine(device: str = "cpu") -> UCIEngine:
    engine = UCIEngine(device=device, use_book=False, checkpoint_path="")
    engine.model = _controlled_model()
    return engine


# ---------------------------------------------------------------------------
# 1. Single source: every evaluator path routes through the shared helper
# ---------------------------------------------------------------------------


def test_all_evaluator_paths_route_through_shared_helper(monkeypatch):
    calls = {"n": 0}
    real = position_eval.evaluate_positions

    def _spy(model, planes, device, **kwargs):
        calls["n"] += 1
        return real(model, planes, device, **kwargs)

    monkeypatch.setattr(mr, "evaluate_positions", _spy)
    monkeypatch.setattr(uci_mod, "evaluate_positions", _spy)
    monkeypatch.setattr(pz, "evaluate_positions", _spy)

    game = zeropawn_cpp.ChessGame(START_FEN)
    batch_planes = np.stack([zeropawn_cpp.encode_state(game)] * 2)

    runner = _runner()
    engine = _uci_engine()

    # match_runner: serial planes / batched planes / games list
    before = calls["n"]
    runner._eval_callback(game)
    assert calls["n"] > before, "match_runner._eval_callback bypasses the shared helper"
    before = calls["n"]
    runner._batched_eval_callback(batch_planes)
    assert calls["n"] > before, "match_runner._batched_eval_callback bypasses the shared helper"
    before = calls["n"]
    runner._eval_batch_callback([game])
    assert calls["n"] > before, "match_runner._eval_batch_callback bypasses the shared helper"

    # uci_engine: serial + games list
    before = calls["n"]
    engine._eval_callback(game)
    assert calls["n"] > before, "UCIEngine._eval_callback bypasses the shared helper"
    before = calls["n"]
    engine._eval_batch_callback([game])
    assert calls["n"] > before, "UCIEngine._eval_batch_callback bypasses the shared helper"

    # puzzles: both MCTS evaluator closures run inside evaluate_mcts
    puzzle = Puzzle(
        puzzle_id="t1",
        fen=START_FEN,
        opponent_move="e2e4",
        solution_move="e7e5",
        rating=1500,
        moves=["e2e4", "e7e5"],
    )
    before = calls["n"]
    PuzzleEvaluator(
        model=_controlled_model(), device="cpu", puzzles=[puzzle], search_mode="serial"
    ).evaluate_mcts(num_simulations=2)
    assert calls["n"] > before, "puzzles serial eval_fn bypasses the shared helper"

    before = calls["n"]
    PuzzleEvaluator(
        model=_controlled_model(),
        device="cpu",
        puzzles=[puzzle],
        search_mode="batched",
        batch_size=1,
    ).evaluate_mcts(num_simulations=2, batch_size=1)
    assert calls["n"] > before, "puzzles batched_eval_fn bypasses the shared helper"


# ---------------------------------------------------------------------------
# 2. Behavioral agreement: the consumers stay semantically identical
# ---------------------------------------------------------------------------


def test_match_runner_and_uci_outputs_agree_with_canonical_conversion():
    game = zeropawn_cpp.ChessGame(START_FEN)
    planes = zeropawn_cpp.encode_state(game)

    policy_m, value_m = _runner()._eval_callback(game)
    policy_u, value_u = _uci_engine()._eval_callback(game)

    x = torch.from_numpy(planes).unsqueeze(0)
    model = _controlled_model()
    with torch.no_grad():
        p_logits, w_logits = model(x)
    expected_policy = torch.softmax(p_logits.float(), -1)[0].numpy()
    expected_value = float(
        torch.softmax(w_logits.float(), -1)[0, 0] - torch.softmax(w_logits.float(), -1)[0, 2]
    )
    for policy, value in ((policy_m, value_m), (policy_u, value_u)):
        assert isinstance(policy, np.ndarray) and policy.dtype == np.float32
        assert policy.shape == (NUM_ACTIONS,)
        assert policy.flags["C_CONTIGUOUS"]
        assert np.allclose(policy, expected_policy, atol=1e-6)
        assert value == pytest.approx(expected_value, abs=1e-6)
    assert np.array_equal(policy_m, policy_u)
    assert value_m == pytest.approx(value_u, abs=1e-9)


def test_match_runner_and_uci_batch_outputs_agree():
    game = zeropawn_cpp.ChessGame(START_FEN)
    planes = np.stack([zeropawn_cpp.encode_state(game)] * 3)

    policy_m, values_m = _runner()._batched_eval_callback(planes)
    list_out = _runner()._eval_batch_callback([game] * 3)
    batch_out = _uci_engine()._eval_batch_callback([game] * 3)

    assert policy_m.shape == (3, NUM_ACTIONS) and values_m.shape == (3,)
    assert values_m.dtype == np.float32
    for i in range(3):
        assert np.allclose(policy_m[i], list_out[i][0], atol=1e-6)
        assert values_m[i] == pytest.approx(list_out[i][1], abs=1e-6)
        assert np.allclose(policy_m[i], batch_out[i][0], atol=1e-6)
        assert values_m[i] == pytest.approx(batch_out[i][1], abs=1e-6)


def test_mlh_mode_stays_single_pass_after_extraction():
    """WP2's S13-F12 contract must survive the S13-F11 extraction: MLH mode is
    ONE forward_with_aux pass and returns the moves-left third element."""
    engine = _uci_engine()
    engine.model = _CountingAuxModel()
    engine.mlh_weight = 0.3
    game = zeropawn_cpp.ChessGame(START_FEN)

    out = engine._eval_callback(game)
    assert engine.model.aux_calls == 1 and engine.model.forward_calls == 0
    assert len(out) == 3
    assert out[2] == pytest.approx(7.0)

    batch_out = engine._eval_batch_callback([game] * 2)
    assert engine.model.aux_calls == 2 and engine.model.forward_calls == 0
    assert all(len(e) == 3 and e[2] == pytest.approx(7.0) for e in batch_out)

    engine.mlh_weight = 0.0
    out = engine._eval_callback(game)
    assert len(out) == 2 and engine.model.forward_calls == 1


class _CountingAuxModel:
    def __init__(self) -> None:
        self.forward_calls = 0
        self.aux_calls = 0

    def forward(self, t):
        self.forward_calls += 1
        n = t.shape[0]
        return torch.zeros(n, NUM_ACTIONS), torch.tile(torch.tensor([[0.0, 1.0, 0.0]]), (n, 1))

    __call__ = forward

    def forward_with_aux(self, t):
        self.aux_calls += 1
        n = t.shape[0]
        return (
            torch.zeros(n, NUM_ACTIONS),
            torch.tile(torch.tensor([[0.0, 1.0, 0.0]]), (n, 1)),
            torch.full((n, 1), 7.0),
        )


# ---------------------------------------------------------------------------
# 3. Drift pin: indexed CUDA devices take the SAME path in every consumer
# ---------------------------------------------------------------------------


@pytest.fixture()
def cuda_path_recorder(monkeypatch):
    """Divert cuda-device transfers to cpu (no GPU here) and record which
    device kind the autocast context is built with and whether the
    channels-last conversion runs (same technique as the WP3 device test)."""
    calls = {"autocast_devices": [], "channels_last": 0}
    real_autocast = torch.amp.autocast
    real_to = torch.Tensor.to

    def rec_autocast(device, *args, **kwargs):
        calls["autocast_devices"].append(str(device))
        return real_autocast(device, *args, **kwargs)

    def fake_to(self, *args, **kwargs):
        if args and isinstance(args[0], (str, torch.device)) and str(args[0]).startswith("cuda"):
            kwargs.pop("non_blocking", None)
            args = ("cpu",) + tuple(args[1:])
        if kwargs.get("memory_format") == torch.channels_last:
            calls["channels_last"] += 1
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.amp, "autocast", rec_autocast)
    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    return calls


def test_uci_indexed_cuda_device_takes_cuda_eval_path(cuda_path_recorder):
    """Pre-fix, UCIEngine gated autocast/channels_last on ``device == "cuda"``
    exact equality, so device="cuda:0" silently lost the bf16/channels-last
    path (the S13-F11 drift the shared helper removes)."""
    engine = _uci_engine()
    engine.device = "cuda:0"  # model stays on cpu; only the gate is observed
    game = zeropawn_cpp.ChessGame(START_FEN)

    policy, value = engine._eval_callback(game)
    assert policy.shape == (NUM_ACTIONS,)
    assert cuda_path_recorder["autocast_devices"] == ["cuda"]
    assert cuda_path_recorder["channels_last"] >= 1


def test_puzzles_indexed_cuda_device_takes_cuda_eval_path(cuda_path_recorder):
    puzzle = Puzzle(
        puzzle_id="t1",
        fen=START_FEN,
        opponent_move="e2e4",
        solution_move="e7e5",
        rating=1500,
        moves=["e2e4", "e7e5"],
    )
    evaluator = PuzzleEvaluator(
        model=_controlled_model(),
        device="cuda:0",
        puzzles=[puzzle],
        search_mode="serial",
        batch_size=1,
    )
    evaluator.evaluate_mcts(num_simulations=2)
    # One autocast context per leaf evaluation; every one of them must be the
    # bare-"cuda" ZC-149-safe kind (a wrong kind would raise at build time,
    # a missing one would leave the list empty).
    assert cuda_path_recorder["autocast_devices"], "no autocast context was built"
    assert set(cuda_path_recorder["autocast_devices"]) == {"cuda"}
    assert cuda_path_recorder["channels_last"] >= 1
