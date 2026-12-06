"""WP2 remediation (audit 2026-12-06), S08 self-play MLH findings.

- S08-F01: self-play set ``mcts_config.mlh_weight`` AFTER the C++ ``MCTS``
  objects were constructed; the C++ stores the config by copy, so the moves-left
  selection term never fired. The weight must reach BOTH configs BEFORE
  construction (pinned with a construction-time spy on ``zeropawn_cpp.MCTS``).
- S08-F02: with mlh_enabled, the batched raw evaluator returned a 3-tuple that
  ``search_batched``'s binding rejects (2-tuple required) — a permanent
  invalid-game loop. The legacy batched path must always return the 2-tuple,
  while the serial evaluator keeps its (policy, value, moves_left) contract.
- S08-F06: the per-ply ``add_noise`` config mutation was dead (C++ reads its
  construction-time copy); play_game must no longer mutate the Python config.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import zeropawn_cpp

from python.constants import STATE_SIZE
from python.selfplay.worker import SelfPlayGame, WorkerBatchAggregator


# ─────────────────────────────── S08-F01 ───────────────────────────────


def test_selfplay_game_sets_mlh_weight_before_mcts_construction(monkeypatch):
    """The weight must be inside BOTH MCTS configs at construction time.

    Before the fix the C++ MCTS objects were constructed with mlh_weight=0.0
    and the Python-side config was mutated afterwards — invisible to the C++
    copies (mcts.hpp stores MCTSConfig by value).
    """
    captured = []
    real_mcts = zeropawn_cpp.MCTS

    def _spy(cfg):
        captured.append(float(cfg.mlh_weight))
        return real_mcts(cfg)

    monkeypatch.setattr(zeropawn_cpp, "MCTS", _spy)
    game = SelfPlayGame(
        game_id=1,
        aggregator=SimpleNamespace(last_model_version=0),
        game_type="chess",
        use_book=False,
        mlh_weight=0.4,
    )
    assert captured == pytest.approx([0.4, 0.4]), (
        f"MCTS was constructed with mlh_weight={captured}; the moves-left "
        "selection term is silently disabled"
    )
    assert game.mcts_config.mlh_weight == pytest.approx(0.4)


def test_selfplay_game_default_mlh_weight_is_off(monkeypatch):
    captured = []
    real_mcts = zeropawn_cpp.MCTS

    def _spy(cfg):
        captured.append(float(cfg.mlh_weight))
        return real_mcts(cfg)

    monkeypatch.setattr(zeropawn_cpp, "MCTS", _spy)
    SelfPlayGame(
        game_id=1,
        aggregator=SimpleNamespace(last_model_version=0),
        game_type="chess",
        use_book=False,
    )
    assert captured == pytest.approx([0.0, 0.0])


def test_worker_game_runner_mlh_reaches_mcts_construction(tmp_path, monkeypatch):
    """Worker-level hop: the runner loop must pass mlh_weight INTO the game.

    Complements test_launcher_mlh_weight (which only saw the Python-side
    attribute set after construction and therefore missed the C++ copy bug).
    """
    from python.model.chess_net import ChessNet
    from python.selfplay.client import DirectInferenceClient
    from python.selfplay.inference_server import InferenceServer
    from python.selfplay import worker as worker_module

    model = ChessNet(num_blocks=2, num_filters=16)
    ckpt = tmp_path / "wp2_worker_model.pt"
    torch.save({"model": model.state_dict(), "num_blocks": 2, "num_filters": 16, "step": 1}, ckpt)
    client = DirectInferenceClient(InferenceServer(checkpoint_path=str(ckpt)))

    captured = []
    real_mcts = zeropawn_cpp.MCTS
    real_game_cls = worker_module.SelfPlayGame

    class _RecordingGame(real_game_cls):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)

    def _spy(cfg):
        captured.append(float(cfg.mlh_weight))
        return real_mcts(cfg)

    monkeypatch.setattr(zeropawn_cpp, "MCTS", _spy)
    monkeypatch.setattr(worker_module, "SelfPlayGame", _RecordingGame)

    worker = worker_module.SelfPlayWorker(
        worker_id=1,
        client=client,
        num_concurrent_games=1,
        game_type="chess",
        full_search_sims=2,
        fast_search_sims=1,
        mlh_weight=0.4,
    )
    try:
        assert worker.aggregator.mlh_enabled is True
        worker.start()
        deadline = time.time() + 60
        while time.time() < deadline and not captured:
            time.sleep(0.05)
    finally:
        worker.stop()
    assert captured, "no MCTS instance was constructed by the worker"
    assert all(w == pytest.approx(0.4) for w in captured), (
        f"constructed MCTS configs carried mlh_weight={captured}"
    )


# ─────────────────────────────── S08-F02 ───────────────────────────────


class _MlhMockClient:
    """Deterministic client that supports the moves-left protocol channel."""

    def __init__(self, action_size: int = 4672) -> None:
        self.action_size = action_size
        self.calls = 0

    def evaluate_leaves(self, states: np.ndarray, return_moves_left: bool = False):
        self.calls += 1
        n = states.shape[0]
        p_logits = np.zeros((n, self.action_size), dtype=np.float32)
        w_logits = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (n, 1))
        if return_moves_left:
            return p_logits, w_logits, 0, np.full(n, 12.0, dtype=np.float32)
        return p_logits, w_logits, 0


def test_batched_aggregator_returns_2tuple_when_mlh_enabled():
    """The raw batched evaluator must return (policies, values) — never a
    3-tuple — because search_batched's binding hard-requires exactly two
    elements (bindings.cpp: "batch_evaluator must return (policy_array,
    value_array)")."""
    client = _MlhMockClient()
    aggregator = WorkerBatchAggregator(client=client, max_batch_size=8, max_wait_ms=1.0)
    aggregator.mlh_enabled = True
    disp = threading.Thread(target=aggregator.dispatcher_loop, daemon=True)
    disp.start()
    try:
        planes = np.random.default_rng(1).standard_normal((5, STATE_SIZE)).astype(np.float32)
        out = aggregator.evaluate_planes_batch(planes)
        assert isinstance(out, tuple) and len(out) == 2, (
            f"batched evaluator returned a {len(out)}-tuple with mlh_enabled; "
            "search_batched rejects anything but (policy_array, value_array)"
        )
        policy, values = out
        assert policy.shape == (5, 4672)
        assert values.shape == (5,)
        assert np.allclose(policy.sum(axis=1), 1.0, atol=1e-5)
    finally:
        aggregator.stop()


def test_batched_search_survives_mlh_enabled():
    """End-to-end: a REAL C++ search_batched run with mlh_enabled must not
    raise the binding's 2-tuple RuntimeError (the permanent invalid-game loop)."""
    client = _MlhMockClient()
    aggregator = WorkerBatchAggregator(client=client, max_batch_size=8, max_wait_ms=1.0)
    aggregator.mlh_enabled = True
    disp = threading.Thread(target=aggregator.dispatcher_loop, daemon=True)
    disp.start()
    try:
        cfg = zeropawn_cpp.MCTSConfig()
        cfg.add_noise = False
        cfg.seed = 5
        cfg.mlh_weight = 0.4  # mlh on the C++ side as well (post-S08-F01 world)
        mcts = zeropawn_cpp.MCTS(cfg)
        game = zeropawn_cpp.ChessGame()
        result = mcts.search_batched(
            game,
            12,
            max(1, int(aggregator.max_batch_size)),
            aggregator.evaluate_planes_batch,
        )
        visits = np.array(result.action_visits, dtype=np.float32)
        assert visits.sum() > 0
        assert client.calls >= 1
    finally:
        aggregator.stop()


def test_serial_evaluator_still_returns_moves_left_when_enabled():
    """Control: the serial path keeps its 3-tuple contract (C++ accepts it)."""
    client = _MlhMockClient()
    aggregator = WorkerBatchAggregator(client=client, max_batch_size=8, max_wait_ms=1.0)
    aggregator.mlh_enabled = True
    disp = threading.Thread(target=aggregator.dispatcher_loop, daemon=True)
    disp.start()
    try:
        game = zeropawn_cpp.ChessGame()
        out = aggregator.evaluate_game_state(game)
        assert isinstance(out, tuple) and len(out) == 3
        assert out[2] == pytest.approx(12.0)
    finally:
        aggregator.stop()


# ─────────────────────────────── S08-F06 ───────────────────────────────


class _SerialMockClient:
    """Serial-path client (uniform logits) with protocol-shaped 4-tuple return."""

    def __init__(self, action_size: int = 4672) -> None:
        self.action_size = action_size
        self.calls = 0

    def evaluate_leaves(self, states: np.ndarray, return_moves_left: bool = False):
        self.calls += 1
        n = states.shape[0]
        p_logits = np.zeros((n, self.action_size), dtype=np.float32)
        w_logits = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (n, 1))
        if return_moves_left:
            return p_logits, w_logits, 0, np.zeros(n, dtype=np.float32)
        return p_logits, w_logits, 0


def test_play_game_never_mutates_add_noise_after_construction():
    """S08-F06: the per-ply ``add_noise`` config write was dead (the C++ trees
    read their construction-time copies) and corrupted the Python-side config
    observable. The dual-MCTS selection is the single noise mechanism."""
    client = _SerialMockClient()
    aggregator = WorkerBatchAggregator(client=client, max_batch_size=1, max_wait_ms=1.0)
    disp = threading.Thread(target=aggregator.dispatcher_loop, daemon=True)
    disp.start()
    try:
        game = SelfPlayGame(
            game_id=1,
            aggregator=aggregator,
            game_type="chess",
            full_search_sims=4,
            fast_search_sims=2,
            full_search_prob=0.0,  # every ply is a "fast" search
            temp_cutoff_range=(0, 0),
            max_plies=3,
            seed=3,
            search_mode="serial",
            use_book=False,
        )
        assert game.mcts_config.add_noise is True
        positions, summary = game.play_game()
        assert summary.length_plies >= 1
        # Before the fix this was flipped to False by the dead per-ply toggle.
        assert game.mcts_config.add_noise is True, (
            "play_game must not mutate mcts_config.add_noise after construction"
        )
    finally:
        aggregator.stop()
