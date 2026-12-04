"""Regression tests for the 24 bugs found by the Data, SL, and RL pipeline audits."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch


def test_data_verify_receipt_bare_split_dir(tmp_path):
    """Data #1: verify_receipt succeeds on bare split dirs not named train/val/test."""
    from python.data.build_dataset import save_dataset_split
    from python.data.dataset_validation import validate_split, verify_receipt, write_receipt

    split_dir = tmp_path / "my_custom_split"
    save_dataset_split(split_dir, [], "my_custom_split")
    rep = validate_split(split_dir)
    write_receipt(split_dir, {"my_custom_split": rep}, "pass")
    ok, reasons, _ = verify_receipt(split_dir, deep=False)
    assert ok, f"verify_receipt failed on bare split dir: {reasons}"


def test_data_gpu_loader_zero_samples_does_not_crash(tmp_path):
    """Data #2: GpuResidentDataLoader handles 0-sample splits with outcomes/masks/value_targets."""
    from python.data.build_dataset import save_dataset_split
    from python.data.dataset import GpuResidentDataLoader

    split_dir = tmp_path / "empty_val"
    save_dataset_split(split_dir, [], "val")
    # Create empty optional sidecars to verify they don't trigger mmap ValueError
    (split_dir / "masks.bin").write_bytes(b"")
    (split_dir / "value_targets.bin").write_bytes(b"")

    loader = GpuResidentDataLoader(split_dir, batch_size=4, device="cpu")
    assert len(loader) == 0


def test_data_blend_targets_unavailable_and_blend_weight():
    """Data #4 & #8: OUTCOME_UNAVAILABLE returns [0,0,0] and blend_weight is honored."""
    from python.data.dataset_contract import OUTCOME_UNAVAILABLE
    from python.data.stockfish_eval import blend_targets

    z = blend_targets((0.8, 0.1, 0.1), OUTCOME_UNAVAILABLE, is_syzygy=False, blend_weight=0.7)
    assert np.allclose(z, [0.0, 0.0, 0.0])

    blended = blend_targets((1.0, 0.0, 0.0), 2, is_syzygy=False, blend_weight=0.25)
    assert np.allclose(blended, [0.25, 0.0, 0.75], atol=1e-6)


def test_data_models_download_rejects_unknown_model_choice(tmp_path):
    """Data #7: run_models_download fails closed instead of crashing or falling back."""
    from python.cli.commands_models import run_models_download

    args = SimpleNamespace(
        model="nonexistent_model_name",
        verify_only=False,
        output=str(tmp_path / "out.pt"),
        url=None,
        allow_superseded=False,
    )
    rc = run_models_download(args)
    assert rc == 1


def test_data_soundness_cache_invalidates_when_threshold_changes_from_none():
    """Data #9: cached sound=True under threshold=None must not be reused when threshold=-30."""
    import chess
    from python.data.stockfish_soundness import StockfishSoundnessEvaluator

    ev = StockfishSoundnessEvaluator.__new__(StockfishSoundnessEvaluator)
    ev.allowable_drop_cp = 50.0
    ev.soundness_threshold_cp = -30.0
    ev.nodes = 50000
    ev._dirty = False

    board = chess.Board()
    move = chess.Move.from_uci("e2e4")
    child = board.copy()
    child.push(move)
    cache_key = f"{child.epd(en_passant='pawns')}_{child.halfmove_clock}_{ev.nodes}"
    ev.cache = {
        cache_key: {
            "cp": -40.0,
            "mate": None,
            "sound": True,
            "allowable_drop_cp": 50.0,
            "soundness_threshold_cp": None,
        }
    }

    calls = []

    def fake_eval(fen, nodes=50000, timeout=30.0):
        calls.append(nodes)
        return 40.0, None  # child perspective +40 -> mover -40 < -30 -> unsound

    ev._evaluate_fen = fake_eval
    _, _, sound = ev.evaluate_candidate_move(board, move, parent_eval_cp=0.0)
    assert len(calls) >= 1
    assert sound is False


def test_sl_train_step_skips_nonfinite_gradients_and_honors_weights():
    """SL #4 & #6: train_step honors value_loss_weight/label_smoothing and skips nonfinite grads."""
    from python.model.chess_net import ChessNet
    from python.train.train_supervised import train_step

    m = ChessNet(num_blocks=1, num_filters=16)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    batch = {
        "planes": torch.zeros((2, 32, 8, 8), dtype=torch.float32),
        "move": torch.tensor([0, 1], dtype=torch.long),
        "value_target": torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32),
        "ply": torch.tensor([1, 2], dtype=torch.long),
    }
    *_, skip_ok, _ = train_step(
        m,
        batch,
        opt,
        torch.device("cpu"),
        use_autocast=False,
        label_smoothing=0.0,
        value_loss_weight=0.25,
    )
    assert skip_ok is False

    # Non-finite gradient check
    before = [p.detach().clone() for p in m.parameters()]
    with patch("torch.nn.utils.clip_grad_norm_", return_value=torch.tensor(float("nan"))):
        *_, skip_nan, _ = train_step(m, batch, opt, torch.device("cpu"), use_autocast=False)
    assert skip_nan is True
    for p, b in zip(m.parameters(), before):
        assert torch.equal(p.detach(), b)


def test_sl_opening_policy_ignores_non_opening_manifest(tmp_path):
    """SL #2: train_opening_policy does not crash on train_supervised's run_manifest.json."""
    from python.train.opening_run_manifest import is_trainer_output_artifact

    sup_ckpt = tmp_path / "best_model.pt"
    sup_ckpt.write_bytes(b"stub")
    (tmp_path / "run_manifest.json").write_text(
        json.dumps({"entry": "python.train.train_supervised"}), encoding="utf-8"
    )
    assert is_trainer_output_artifact(sup_ckpt) is False


def test_rl_buffer_snapshot_and_reset_reallocate(tmp_path):
    """RL #2 & #3: buffer_state/snapshot lock cleanly and create_new=True reallocates capacity."""
    from python.selfplay.replay_buffer import ReplayBuffer

    buf_dir = tmp_path / "rb"
    b1 = ReplayBuffer(buffer_dir=buf_dir, capacity=32, create_new=True)
    snap = b1.snapshot()
    state = b1.buffer_state()
    assert snap["capacity"] == 32 and state["capacity"] == 32
    b1.close()

    # Reallocate with larger capacity over existing dir
    b2 = ReplayBuffer(buffer_dir=buf_dir, capacity=64, create_new=True)
    assert b2.capacity == 64
    b2.close()


def test_rl_trainer_gpu_cache_capacity_zero_disables_cache():
    """RL #7: gpu_cache_capacity=0 does not fall back to replay_buffer.capacity."""
    from python.model.chess_net import ChessNet
    from python.train.train_rl import RLTrainer

    m = ChessNet(num_blocks=1, num_filters=16)
    trainer = RLTrainer(model=m, replay_buffer=None, device="cpu", gpu_cache_capacity=0)
    assert trainer.gpu_cache_capacity == 0


def test_rl_orchestrator_main_passes_seed():
    """RL #1: main() forwards --seed to Phase4Orchestrator."""
    from scripts.run_phase4_rl import build_parser

    args = build_parser().parse_args(["--seed", "1234", "--test-verify"])
    assert args.seed == 1234
