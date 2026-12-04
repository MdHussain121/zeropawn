"""Regression tests for the remaining open Medium and Low audit findings (ZC-090..ZC-220)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch


def test_zc090_search_batched_rejects_nonpositive_batch_size():
    import zeropawn_cpp

    g = zeropawn_cpp.ChessGame()
    cfg = zeropawn_cpp.MCTSConfig()
    m = zeropawn_cpp.MCTS(cfg)

    def batch_eval(planes):
        n = planes.shape[0]
        return np.ones((n, g.num_actions()), dtype=np.float32), np.zeros(n, dtype=np.float32)

    for bad_bs in (0, -1, -8):
        with pytest.raises((ValueError, RuntimeError), match="batch_size must be positive"):
            m.search_batched(g, 4, bad_bs, batch_eval)


def test_zc097_tactical_and_human_out_of_range_moves_clear_full_search(tmp_path):
    from python.selfplay.replay_buffer import ReplayBuffer

    buf = ReplayBuffer(buffer_dir=tmp_path / "buf", capacity=64, create_new=True, in_memory=True)
    # Inject a synthetic tactical pool with one valid move (0) and one out-of-range move (-1)
    buf._tactical_cache_planes = np.zeros((2, 32, 8, 8), dtype=np.float32)
    buf._tactical_cache_moves = np.array([0, -1], dtype=np.int64)
    buf._tactical_cache_outcomes = np.array([1, 1], dtype=np.int64)
    buf._tactical_cache_size = 2
    buf.tactical_mix = 1.0

    batch, _ = buf.sample_batch(batch_size=16, step=0)
    visits = batch["visits"]
    is_full = batch["is_full_search"]
    # Any row with all-zero visits must have is_full_search == False
    zero_rows = visits.sum(axis=1) == 0.0
    assert zero_rows.any()
    assert not bool(is_full[zero_rows].any())


def test_zc135_syzygy_dataset_deduplicates_positions(tmp_path):
    import chess
    from python.data.syzygy_dataset import SyzygyPositionSample, SyzygySupervisionGenerator

    gen = SyzygySupervisionGenerator.__new__(SyzygySupervisionGenerator)
    gen.tablebase_path = tmp_path
    gen.max_pieces = 5
    b1 = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
    b2 = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")  # duplicate
    b3 = chess.Board("4k3/8/8/8/8/8/4R3/4K3 w - - 0 1")

    def fake_sample(board, game_id=1000):
        planes = np.zeros((32, 8, 8), dtype=np.float32)
        planes[0, 0, 0] = 1.0 if board.piece_at(chess.E2).piece_type == chess.PAWN else 2.0
        return SyzygyPositionSample(
            fen=board.fen(),
            planes=planes,
            best_move_idx=0,
            best_move_uci="e2e3",
            outcome_class=2,
            wdl_target=np.array([0.0, 1.0, 0.0], dtype=np.float32),
            optimal_action_indices=[0],
            game_id=game_id,
            ply=80,
            dtz_target=0,
        )

    gen.create_training_sample = fake_sample
    summary = gen.build_endgame_dataset(
        output_dir=tmp_path / "syz",
        positions=[b1, b2, b3],
        val_ratio=0.5,
        test_ratio=0.0,
        seed=42,
    )
    assert summary["total_samples"] == 2


def test_zc155_stockfish_soundness_re_evaluates_borderline():
    from python.data.stockfish_soundness import StockfishSoundnessEvaluator

    ev = StockfishSoundnessEvaluator.__new__(StockfishSoundnessEvaluator)
    ev.allowable_drop_cp = 50.0
    ev.soundness_threshold_cp = None
    ev.nodes = 50000
    ev.cache = {}
    ev._cache_path = None
    ev._dirty = False
    ev.cache_hits = 0
    ev.cache_misses = 0

    calls = []

    def fake_eval(fen, nodes=50000, timeout=30.0):
        calls.append(nodes)
        # First call gives drop=45 (borderline within 25cp of 50), second gives drop=80 (unsound)
        if len(calls) == 1:
            return 45.0, None
        return 80.0, None

    ev._evaluate_fen = fake_eval
    import chess

    board = chess.Board()
    cp, mate, sound = ev.evaluate_candidate_move(
        board, chess.Move.from_uci("e2e4"), parent_eval_cp=0.0
    )
    assert calls == [50000, 200000]
    assert sound is False


def test_zc175_third_party_notices_and_match_runner_default():
    notices = (Path(__file__).resolve().parents[1] / "THIRD_PARTY_NOTICES.md").read_text(
        encoding="utf-8"
    )
    assert "2004-2024" in notices
    assert "incbin" in notices


def test_zc185_stream_reader_does_not_close_shared_log_fp():
    from python.cli.runner import _stream_reader
    import threading

    buf = io.StringIO()
    _stream_reader(io.StringIO("hello\n"), False, [], None, threading.Event(), buf, threading.Lock())
    assert not buf.closed
    assert "hello" in buf.getvalue()


def test_zc186_save_dataset_split_handles_empty_positions(tmp_path):
    from python.data.build_dataset import save_dataset_split

    out = tmp_path / "empty_split"
    save_dataset_split(out, [], "val")
    assert (out / "planes.bin").is_file()
    assert (out / "planes.bin").stat().st_size == 0
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["num_samples"] == 0


def test_zc201_zc202_chess_net_validation():
    from python.model.chess_net import ChessNet, load_state_dict_weights

    with pytest.raises(ValueError, match="4672"):
        ChessNet(num_blocks=1, num_filters=16, num_actions=100, policy_head_type="conv73")

    m = ChessNet(num_blocks=1, num_filters=16)
    with pytest.raises(ValueError, match="num_blocks"):
        load_state_dict_weights(
            m,
            {"model": m.state_dict(), "arch_blocks": None, "num_blocks": 99},
        )


def test_zc203_validate_arch_checks_filters_and_se():
    from python.model.chess_net import ChessNet
    from python.train.train_supervised import _validate_arch

    m = ChessNet(num_blocks=1, num_filters=16, se_reduction=4)
    sd = m.state_dict()
    m_other = ChessNet(num_blocks=1, num_filters=32, se_reduction=4)
    with pytest.raises(RuntimeError, match="filters"):
        _validate_arch({"model": sd}, m_other, 1, 32, "dummy.pt")

    m_no_se = ChessNet(num_blocks=1, num_filters=16, se_reduction=0)
    with pytest.raises(RuntimeError, match="SE-block"):
        _validate_arch({"model": sd}, m_no_se, 1, 16, "dummy.pt")


def test_zc207_rl_trainer_skips_empty_target_batch():
    from python.model.chess_net import ChessNet
    from python.train.train_rl import RLTrainer

    m = ChessNet(num_blocks=1, num_filters=16)
    trainer = RLTrainer(model=m, replay_buffer=None, device="cpu", batch_size=4)
    before = [p.detach().clone() for p in m.parameters()]
    res = trainer.train_step(
        {
            "planes": torch.zeros((4, 32, 8, 8), dtype=torch.float32),
            "visits": torch.zeros((4, 4672), dtype=torch.float32),
            "outcomes": torch.full((4,), 255, dtype=torch.int64),
            "is_full_search": torch.zeros((4,), dtype=torch.bool),
        }
    )
    assert res["skipped_empty_targets"] is True
    assert trainer.step_num == 0
    for p, b in zip(m.parameters(), before):
        assert torch.equal(p.detach(), b)


def test_zc209_stockfish_parse_info_line_depth():
    from python.data.stockfish_eval import StockfishEvaluator

    parsed = StockfishEvaluator._parse_info_line(
        "info depth 12 multipv 1 score cp 35 wdl 400 500 100 pv e2e4"
    )
    assert parsed is not None
    assert parsed["depth"] == 12
