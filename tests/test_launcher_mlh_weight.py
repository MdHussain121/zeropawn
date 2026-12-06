"""Adoption ADP-12: the moves-left weight is reachable from the CLI launcher.

The chain is CLI flag -> ``Phase4Orchestrator.mlh_weight`` -> ``SelfPlayWorker``
-> each game's ``mcts_config.mlh_weight``. This file exercises the two hops that
can run without a checkpoint or a GPU (the real parser, and real worker/game
objects), plus a source guard for the orchestrator hop, which needs a model.
"""

from __future__ import annotations

import argparse
import inspect
import time
from pathlib import Path

import numpy as np
import pytest
import torch

import zeropawn_cpp
from python.cli.commands_train import register_parser
from python.model.chess_net import ChessNet
from python.selfplay import worker as worker_module
from python.selfplay.client import DirectInferenceClient
from python.selfplay.inference_server import InferenceServer
from python.selfplay.worker import SelfPlayWorker


@pytest.fixture
def inference_client(tmp_path):
    """A real InferenceServer (tiny untrained net) behind the real client."""
    model = ChessNet(num_blocks=2, num_filters=16)
    ckpt = tmp_path / "launcher_model.pt"
    torch.save(
        {"model": model.state_dict(), "num_blocks": 2, "num_filters": 16, "step": 1}, ckpt
    )
    return DirectInferenceClient(InferenceServer(checkpoint_path=str(ckpt)))


def _train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="zeropawn")
    subs = parser.add_subparsers(dest="command")
    register_parser(subs)
    return parser


def test_cli_exposes_mlh_weight_with_an_off_default():
    """Audit S04-F01: the shared --mlh-weight dest defaults to None ("module
    default") so `train --mode supervised` no longer inherits the RL 0.0
    off-default; the RL path resolves 0.0 itself at dispatch time."""
    from python.cli.commands_train import _resolve_rl_mlh_weight

    parser = _train_parser()
    assert parser.parse_args(["train"]).mlh_weight is None
    assert parser.parse_args(["train", "--mlh-weight", "0.4"]).mlh_weight == 0.4
    # The RL default is resolved at the dispatch boundary, unchanged.
    assert _resolve_rl_mlh_weight(parser.parse_args(["train"])) == 0.0
    assert _resolve_rl_mlh_weight(parser.parse_args(["train", "--mlh-weight", "0.4"])) == 0.4


def test_launcher_value_reaches_each_game_config(inference_client):
    """The worker argument must land on the game's MCTS config, not just an attr."""
    recorded = []
    real_game = worker_module.SelfPlayGame

    class _RecordingGame(real_game):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            recorded.append(self)

    worker_module.SelfPlayGame = _RecordingGame
    worker = SelfPlayWorker(
        worker_id=1,
        client=inference_client,
        num_concurrent_games=1,
        game_type="chess",
        full_search_sims=2,
        fast_search_sims=1,
        mlh_weight=0.4,
    )
    try:
        assert worker.aggregator.mlh_enabled is True, "worker did not ask for moves-left"
        worker.start()
        deadline = time.time() + 60
        while time.time() < deadline and not recorded:
            time.sleep(0.05)
    finally:
        worker.stop()
        worker_module.SelfPlayGame = real_game

    assert recorded, "no game was created"
    assert all(g.mcts_config.mlh_weight == pytest.approx(0.4) for g in recorded)


def test_default_launcher_leaves_search_untouched(inference_client):
    recorded = []
    real_game = worker_module.SelfPlayGame

    class _RecordingGame(real_game):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            recorded.append(self)

    worker_module.SelfPlayGame = _RecordingGame
    worker = SelfPlayWorker(
        worker_id=1,
        client=inference_client,
        num_concurrent_games=1,
        game_type="chess",
        full_search_sims=2,
        fast_search_sims=1,
    )
    try:
        assert worker.aggregator.mlh_enabled is False
        worker.start()
        deadline = time.time() + 60
        while time.time() < deadline and not recorded:
            time.sleep(0.05)
    finally:
        worker.stop()
        worker_module.SelfPlayGame = real_game

    assert recorded, "no game was created"
    assert all(g.mcts_config.mlh_weight == 0.0 for g in recorded)

    # And weight 0 is bit-identical whether or not a third element is supplied.
    def two_tuple(state):
        legal = state.legal_actions()
        policy = np.zeros(state.num_actions(), dtype=np.float32)
        policy[legal] = 1.0 / len(legal)
        return policy, 0.0

    def three_tuple(state):
        policy, value = two_tuple(state)
        return policy, value, 4.0

    def visits(evaluator):
        cfg = zeropawn_cpp.MCTSConfig()
        cfg.add_noise = False
        cfg.seed = 3
        mcts = zeropawn_cpp.MCTS(cfg)
        return np.array(mcts.search(zeropawn_cpp.ChessGame(), 48, evaluator).action_visits)

    np.testing.assert_allclose(visits(two_tuple), visits(three_tuple), atol=0.0)


def test_orchestrator_forwards_the_weight_into_the_worker():
    """Source guard for the only hop that needs a checkpoint + GPU to execute."""
    source = Path("scripts/run_phase4_rl.py").read_text(encoding="utf-8")
    assert "mlh_weight: float = 0.0" in source
    assert "self.mlh_weight = float(mlh_weight)" in source
    start = source.index("self.worker = SelfPlayWorker(")
    call = source[start : source.index(")", source.index("position_sink=sink", start))]
    assert "mlh_weight=self.mlh_weight" in inspect.cleandoc(call) or "mlh_weight=self.mlh_weight" in call
