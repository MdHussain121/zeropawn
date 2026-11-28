import pytest
import numpy as np
import zeropawn_cpp


def test_connect4_basics():
    c4 = zeropawn_cpp.Connect4()
    assert len(c4.legal_actions()) == 7
    assert not c4.is_terminal()
    assert c4.current_player() == 1
    assert c4.winner() == 0

    state = c4.encode_state()
    assert state.shape == (3, 6, 7)
    assert state[0].sum() == 0.0  # No player 1 pieces yet
    assert state[1].sum() == 0.0  # No player 2 pieces yet
    assert state[2].sum() == 0.0  # Turn plane


def test_connect4_vertical_win():
    c4 = zeropawn_cpp.Connect4()
    # P1: 0, P2: 1, P1: 0, P2: 1, P1: 0, P2: 1, P1: 0 (win!)
    for _ in range(3):
        c4.apply_action(0)
        c4.apply_action(1)
    assert not c4.is_terminal()
    c4.apply_action(0)  # P1 drops 4th piece in col 0
    assert c4.is_terminal()
    assert c4.winner() == 1
    assert c4.terminal_value() == -1.0  # Current player (P2) lost


def test_connect4_mcts_config():
    cfg = zeropawn_cpp.MCTSConfig()
    cfg.c_puct = 1.0
    cfg.dirichlet_alpha = 1.0
    assert cfg.c_puct == 1.0
    assert cfg.dirichlet_alpha == 1.0


def test_connect4_mcts_tactical():
    c4 = zeropawn_cpp.Connect4()
    for _ in range(3):
        c4.apply_action(0)  # P1
        c4.apply_action(1)  # P2

    # P1 to move, col 0 is immediate win
    def eval_fn(game):
        return [1.0 / 7.0] * 7, 0.0

    mcts = zeropawn_cpp.MCTS()
    res = mcts.search(c4, 50, eval_fn)
    assert res.best_action == 0


def test_connect4_bare_filename_save_path(tmp_path, monkeypatch):
    """ZC-211: train_connect4 must not crash on bare filename save_path."""
    from python.train.train_connect4 import train_connect4
    import os

    monkeypatch.chdir(tmp_path)
    bare_filename = "connect4_bare_model.pt"
    saved = train_connect4(num_games=1, sims=2, batch_size=2, save_path=bare_filename, seed=42)
    assert os.path.isfile(saved)
    assert os.path.exists(bare_filename)


def test_connect4_seed_reproducibility():
    """ZC-242: Seed parameter must ensure reproducible selfplay and training trajectories."""
    from python.train.train_connect4 import play_selfplay_game
    from python.model.connect4_net import Connect4Net
    import torch

    model = Connect4Net()
    model.eval()

    samples1, winner1 = play_selfplay_game(model, mcts_sims=5, temp=1.0, seed=12345)
    samples2, winner2 = play_selfplay_game(model, mcts_sims=5, temp=1.0, seed=12345)

    assert winner1 == winner2
    assert len(samples1) == len(samples2)
    for s1, s2 in zip(samples1, samples2):
        np.testing.assert_array_equal(s1[0], s2[0])
        np.testing.assert_allclose(s1[1], s2[1], atol=1e-5)
        assert s1[2] == s2[2]


def test_connect4_opening_book_lookup_guarded():
    """ZC-169: Opening book lookup must not crash on Connect4 state."""
    from python.data.opening_book import OpeningBook

    c4 = zeropawn_cpp.Connect4()
    book = OpeningBook(enabled=True)

    # Looking up or checking book membership on Connect4 must safely return None / False
    assert book.is_in_book(c4) is False
    assert book.lookup(c4) is None
    assert book.get_move(c4) is None


def test_connect4_dynamic_sample_bytes_and_replay_buffer(tmp_path):
    """ZC-170: Buffer RAM calculation must compute sample bytes dynamically from game shape.

    Retargeted (audit 2026-11-28 §8 item 37): the deleted estimate_connect4_sample_bytes
    stub duplicated arithmetic to assert on itself; the live estimator is
    GpuResidentReplayCache.estimate_sample_bytes.
    """
    from python.selfplay.replay_buffer import GpuResidentReplayCache, ReplayBuffer
    from python.constants import NUM_ACTIONS, NUM_PLANES

    # Real estimator: Connect4 shape must be far smaller than the chess shape.
    # c4 = 504 + 28 + 8 + 1 + 4 + 8 + 1 = 554; chess = 8192 + 18688 + 22 = 26902.
    c4_sample_bytes = GpuResidentReplayCache.estimate_sample_bytes(
        in_channels=3, height=6, width=7, num_actions=7
    )
    chess_bytes = GpuResidentReplayCache.estimate_sample_bytes(
        in_channels=NUM_PLANES, height=8, width=8, num_actions=NUM_ACTIONS
    )
    assert c4_sample_bytes == 554
    assert chess_bytes == 26902
    assert c4_sample_bytes < chess_bytes / 40

    # Test ReplayBuffer with Connect4 shape
    buf = ReplayBuffer(
        buffer_dir=tmp_path / "c4_buf",
        capacity=100,
        in_memory=True,
        in_channels=3,
        height=6,
        width=7,
        num_actions=7,
    )
    assert buf.in_memory is True
    assert buf.planes.shape == (100, 3, 6, 7)
    assert buf.visits.shape == (100, 7)
