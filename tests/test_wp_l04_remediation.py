"""Test suite for WP-L04-TRAIN-CKPT audit remediation.

Remediated findings:
- ZC-265: train_connect4.py accepts and wires epochs argument into training loop.
- ZC-282: classify_optimizer_state correctly classifies unstepped SGD as 'SGD' rather than 'empty'.
- ZC-283: _best_eval_comp_score records and verifies sha256 hash against best_eval.pt on disk.
- ZC-284: --resume-weights-only relaxes strict architecture equality for transfer learning.
- ZC-285: Provenance builder includes seed and git commit in RL checkpoint metadata.
- ZC-286: Supervised schema includes provenance in REQUIRED_FIELDS.
- ZC-296: cuDNN benchmark mode disabled and deterministic flag set when seed is provided.
- ZC-297: RLTrainer.__init__ accepts seed parameter, seeds generators, and populates metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from python.model.checkpoint_registry import compute_sha256
from python.model.checkpoint_schema import (
    REQUIRED_FIELDS,
    CheckpointSchemaError,
    build_provenance,
    build_run_metadata,
    validate_checkpoint_schema,
)
from python.model.chess_net import ChessNet
from python.model.connect4_net import Connect4Net
from python.selfplay.replay_buffer import ReplayBuffer
from python.train.train_connect4 import train_connect4
from python.train.train_rl import RLTrainer, classify_optimizer_state
from python.train.train_supervised import _validate_arch


# ==============================================================================
# ZC-265: train_connect4.py accepts and wires epochs argument
# ==============================================================================


def test_zc265_train_connect4_epochs_validation():
    """ZC-265: train_connect4 validates epochs parameter (must be >= 1)."""
    with pytest.raises(ValueError, match="epochs must be >= 1"):
        train_connect4(num_games=1, epochs=0)

    with pytest.raises(ValueError, match="epochs must be >= 1"):
        train_connect4(num_games=1, epochs=-3)


def test_zc265_train_connect4_epochs_execution(tmp_path):
    """ZC-265: epochs parameter controls number of gradient steps per update."""
    dummy_samples = [
        (np.zeros((3, 6, 7), dtype=np.float32), np.ones(7, dtype=np.float32), 0)
        for _ in range(10)
    ]

    with (
        patch("python.train.train_connect4.play_selfplay_game", return_value=(dummy_samples, 0)),
        patch("torch.optim.AdamW.step") as mock_opt_step,
    ):
        save_path = str(tmp_path / "c4_model.pt")
        # 5 games: update triggers on game 5 when len(buffer) >= batch_size
        train_connect4(num_games=5, sims=2, epochs=4, batch_size=4, save_path=save_path, seed=42)
        # Should have executed exactly 4 optimizer steps (epochs=4)
        assert mock_opt_step.call_count == 4


def test_zc265_train_connect4_cli_arguments():
    """ZC-265: the real unified CLI registers ``train connect4 --epochs`` (int)
    and wires run_train_connect4 as the dispatch target."""
    import argparse

    from python.cli import commands_train

    root = argparse.ArgumentParser(prog="zeropawn")
    subparsers = root.add_subparsers(dest="command")
    commands_train.register_parser(subparsers)

    args = root.parse_args(["train", "connect4", "--epochs", "7", "--num-games", "50"])
    assert args.epochs == 7
    assert isinstance(args.epochs, int)
    assert args.num_games == 50
    assert args.func is commands_train.run_train_connect4

    # The default is a positive int so the trainer's epochs >= 1 gate holds.
    default_args = root.parse_args(["train", "connect4"])
    assert isinstance(default_args.epochs, int)
    assert default_args.epochs >= 1


# ==============================================================================
# ZC-282: classify_optimizer_state identifies unstepped SGD
# ==============================================================================


def test_zc282_classify_optimizer_state_unstepped_sgd():
    """ZC-282: classify_optimizer_state recognizes unstepped SGD with param_groups."""
    model = Connect4Net()
    # Unstepped SGD with momentum
    opt_sgd_momentum = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    state_dict_momentum = opt_sgd_momentum.state_dict()
    assert len(state_dict_momentum["state"]) == 0
    assert classify_optimizer_state({"optimizer": state_dict_momentum}) == "SGD"

    # Unstepped SGD without momentum (has dampening, momentum=0, nesterov)
    opt_sgd_plain = torch.optim.SGD(model.parameters(), lr=0.01)
    state_dict_plain = opt_sgd_plain.state_dict()
    assert len(state_dict_plain["state"]) == 0
    assert classify_optimizer_state({"optimizer": state_dict_plain}) == "SGD"


def test_zc282_classify_optimizer_state_unstepped_adamw():
    """ZC-282: classify_optimizer_state recognizes unstepped AdamW with param_groups."""
    model = Connect4Net()
    opt_adam = torch.optim.AdamW(model.parameters(), lr=1e-3)
    state_dict_adam = opt_adam.state_dict()
    assert len(state_dict_adam["state"]) == 0
    assert classify_optimizer_state({"optimizer": state_dict_adam}) == "AdamW"


def test_zc282_classify_optimizer_state_truly_empty():
    """ZC-282: classify_optimizer_state correctly classifies truly empty state as 'empty'."""
    assert classify_optimizer_state({}) == "empty"
    assert classify_optimizer_state({"optimizer": None}) == "empty"
    assert classify_optimizer_state({"optimizer": {}}) == "empty"
    assert classify_optimizer_state({"optimizer": {"state": {}}}) == "empty"
    assert (
        classify_optimizer_state({"optimizer": {"state": {}, "param_groups": [{"lr": 0.01, "params": [0]}]}})
        == "empty"
    )


# ==============================================================================
# ZC-283: _best_eval_comp_score sha256 hash verification
# ==============================================================================


def _load_phase4_module():
    """Import the real scripts/run_phase4_rl.py module."""
    import importlib
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return importlib.import_module("run_phase4_rl")


def _build_stubbed_orchestrator(tmp_path, monkeypatch, **orch_kwargs):
    """Construct the REAL Phase4Orchestrator with only the heavy process
    boundaries (GPU inference, native self-play, RL training loop) stubbed."""
    p4 = _load_phase4_module()

    class _StubBuffer:
        def __init__(self, *a, **k):
            self.meta = {}

    class _StubServer:
        def __init__(self, *a, **k):
            self.direct_client = None
            self.model = ChessNet(in_channels=32, num_filters=32, num_blocks=2)

        def close(self):
            pass

    class _StubClient:
        def __init__(self, *a, **k):
            self.inherited_step_num = 0

        def load_checkpoint(self, *a, **k):
            return None

    class _StubTrainer:
        def __init__(self, *a, **k):
            self.inherited_step_num = 0
            self.direct_server = None
            self.run_metadata = {}

        def load_checkpoint(self, *a, **k):
            raise AssertionError("stub must not resume")

    class _StubWorker:
        def __init__(self, *a, **k):
            self.games = []

    class _StubMetrics:
        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(p4, "ReplayBuffer", _StubBuffer)
    monkeypatch.setattr(p4, "InferenceServer", _StubServer)
    if hasattr(p4, "DirectInferenceClient"):
        monkeypatch.setattr(p4, "DirectInferenceClient", _StubClient)
    monkeypatch.setattr(p4, "RLTrainer", _StubTrainer)
    if hasattr(p4, "SelfPlayWorker"):
        monkeypatch.setattr(p4, "SelfPlayWorker", _StubWorker)
    if hasattr(p4, "MetricsTracker"):
        monkeypatch.setattr(p4, "MetricsTracker", _StubMetrics)
    if hasattr(p4, "load_puzzles"):
        monkeypatch.setattr(p4, "load_puzzles", lambda path: [])

    (tmp_path / "puzzles.csv").write_text("", encoding="utf-8")
    (tmp_path / "openings.epd").write_text(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n", encoding="utf-8"
    )
    (tmp_path / "stockfish.exe").write_bytes(b"")
    (tmp_path / "human").mkdir(exist_ok=True)

    defaults = dict(
        base_checkpoint=None,  # random init: no model loading
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
        puzzle_csv_path=str(tmp_path / "puzzles.csv"),
        openings_path=str(tmp_path / "openings.epd"),
        stockfish_path=str(tmp_path / "stockfish.exe"),
        is_verify_mode=True,
        require_certified_eval=False,
        skip_baseline_eval=True,
        human_data_dir=str(tmp_path / "human"),
        device="cpu",
        train_device="cpu",
        infer_device="cpu",
    )
    defaults.update(orch_kwargs)
    return p4.Phase4Orchestrator(**defaults)


def test_zc283_best_eval_hash_verification(tmp_path, monkeypatch):
    """ZC-283: the REAL orchestrator constructor only trusts a persisted
    best_eval score when the checkpoint it describes still matches its
    recorded sha256; a tampered best_eval.pt is discarded."""
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True)
    best_eval_file = ckpt_dir / "best_eval.pt"
    state_file = ckpt_dir / "best_eval.json"

    # 1. Matching artifact: the score is loaded.
    best_eval_file.write_bytes(b"dummy checkpoint content v1")
    state_file.write_text(
        json.dumps({"comp_score": 0.75, "step": 1000, "checkpoint_sha256": compute_sha256(best_eval_file)}),
        encoding="utf-8",
    )
    orch = _build_stubbed_orchestrator(tmp_path, monkeypatch, checkpoint_dir=str(ckpt_dir))
    assert orch._best_eval_comp_score == 0.75
    assert orch._best_eval_sha256 == compute_sha256(best_eval_file)

    # 2. Tampered checkpoint on disk: the score must be rejected (ZC-283).
    ckpt_dir2 = tmp_path / "ckpts_tampered"
    ckpt_dir2.mkdir(parents=True)
    (ckpt_dir2 / "best_eval.pt").write_bytes(b"tampered checkpoint content v2")
    (ckpt_dir2 / "best_eval.json").write_text(
        json.dumps(
            {
                "comp_score": 0.99,
                "step": 2000,
                "checkpoint_sha256": compute_sha256(best_eval_file),  # sha of the ORIGINAL
            }
        ),
        encoding="utf-8",
    )
    orch2 = _build_stubbed_orchestrator(tmp_path, monkeypatch, checkpoint_dir=str(ckpt_dir2))
    assert orch2._best_eval_comp_score is None, (
        "a best_eval.json whose recorded sha does not match best_eval.pt on disk "
        "must never be trusted (ZC-283)"
    )
    assert orch2._best_eval_sha256 is None

    # 3. State file without its checkpoint: nothing to verify, no score.
    ckpt_dir3 = tmp_path / "ckpts_missing"
    ckpt_dir3.mkdir(parents=True)
    (ckpt_dir3 / "best_eval.json").write_text(
        json.dumps({"comp_score": 0.5, "step": 5, "checkpoint_sha256": "f" * 64}),
        encoding="utf-8",
    )
    orch3 = _build_stubbed_orchestrator(tmp_path, monkeypatch, checkpoint_dir=str(ckpt_dir3))
    assert orch3._best_eval_comp_score is None
    assert orch3._best_eval_sha256 is None


# ==============================================================================
# ZC-284: --resume-weights-only relaxed architecture matching
# ==============================================================================


def test_zc284_validate_arch_relaxed_vs_strict():
    """ZC-284: _validate_arch raises RuntimeError when strict, but logs warning when relaxed."""
    model_12_128 = ChessNet(19, 128, 12)
    mismatched_checkpoint = {
        "num_blocks": 6,
        "num_filters": 64,
        "model": ChessNet(19, 64, 6).state_dict(),
    }

    # Strict (default): raises RuntimeError
    with pytest.raises(RuntimeError, match="Architecture mismatch"):
        _validate_arch(mismatched_checkpoint, model_12_128, num_blocks=12, num_filters=128, path="ckpt.pt", relaxed=False)

    # Relaxed (resume_weights_only): does NOT raise RuntimeError
    _validate_arch(mismatched_checkpoint, model_12_128, num_blocks=12, num_filters=128, path="ckpt.pt", relaxed=True)


# ==============================================================================
# ZC-285: Provenance builder includes seed and git commit in RL metadata
# ==============================================================================


def test_zc285_provenance_builder_seed_and_git_commit():
    """ZC-285: build_provenance accepts seed and git_commit and stores them in provenance."""
    prov = build_provenance(
        run_id="test-run-1",
        run_type="rl",
        seed=1337,
        git_commit="deadbeef1234",
    )
    assert prov["seed"] == 1337
    assert prov["git_commit"] == "deadbeef1234"


def test_zc285_rl_checkpoint_records_seed_and_git_commit(tmp_path):
    """ZC-285: RLTrainer records seed and git_commit in checkpoint provenance."""
    trainer = RLTrainer(
        model=ChessNet(19, 32, 2),
        replay_buffer=ReplayBuffer(buffer_dir=tmp_path / "buf", capacity=32, create_new=True),
        device="cpu",
        batch_size=4,
        checkpoint_dir=tmp_path / "ckpt",
        seed=4242,
    )
    ckpt_path = trainer.save_checkpoint(tmp_path / "ckpt" / "test.pt", keep_last_n=-1)
    saved = torch.load(ckpt_path, weights_only=False, map_location="cpu")

    assert saved["provenance"]["seed"] == 4242
    assert saved["run_metadata"]["seed"] == 4242
    assert "git_commit" in saved["provenance"]
    assert "git_commit" in saved["run_metadata"]


# ==============================================================================
# ZC-286: Supervised schema includes provenance in REQUIRED_FIELDS
# ==============================================================================


def test_zc286_supervised_required_fields_includes_provenance():
    """ZC-286: REQUIRED_FIELDS['supervised'] contains 'provenance'."""
    assert "provenance" in REQUIRED_FIELDS["supervised"]


def test_zc286_validate_checkpoint_schema_supervised_provenance(tmp_path):
    """ZC-286: validate_checkpoint_schema enforces provenance for current supervised checkpoints."""
    valid_supervised_ckpt = {
        "checkpoint_type": "supervised",
        "checkpoint_format": 1,
        "model": {"stem_conv.weight": torch.zeros((32, 19, 3, 3))},
        "optimizer": {"state": {}, "param_groups": [{"lr": 0.01, "params": [0]}]},
        "scheduler": {"current_step": 0},
        "step": 100,
        "epoch": 2,
        "num_blocks": 2,
        "num_filters": 32,
        "run_metadata": build_run_metadata(run_type="supervised"),
        "provenance": build_provenance(run_id="sup-1", run_type="supervised"),
    }

    # Should validate without errors
    verdict = validate_checkpoint_schema(
        valid_supervised_ckpt, path="dummy.pt", expected_family="supervised", allow_legacy=False
    )
    assert len(verdict.missing_required) == 0

    # Omitting provenance should raise CheckpointSchemaError mentioning provenance
    invalid_ckpt = dict(valid_supervised_ckpt)
    del invalid_ckpt["provenance"]
    with pytest.raises(CheckpointSchemaError, match="provenance"):
        validate_checkpoint_schema(
            invalid_ckpt, path="dummy.pt", expected_family="supervised", allow_legacy=False
        )


# ==============================================================================
# ZC-296: cuDNN benchmark mode disabled and deterministic mode enabled with seed
# ==============================================================================


def _train_supervised_tiny(
    tmp_path,
    monkeypatch,
    seed=None,
    capture_loads=None,
    **overrides,
):
    """Run the real ``train_supervised`` on a tiny synthetic split on CPU.

    ``capture_loads`` (a list) records ``(state_dict, strict)`` for every
    ``load_state_dict`` call the trainer makes on the model it builds.
    """
    import numpy as np

    from python.constants import PLANES_SHAPE
    from python.data.build_dataset import save_dataset_split
    from python.train import train_supervised as train_supervised_module
    from python.train.train_supervised import train_supervised

    fake_repo = tmp_path / "repo"
    (fake_repo / "models").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("python.common.artifacts.repo_root", lambda: fake_repo)

    def make_rows(n):
        return [
            SimpleNamespace(
                planes=np.zeros(PLANES_SHAPE, dtype=np.float32),
                move_idx=0,
                outcome=0,
                game_id=i,
                ply=1,
                pos_hash=0,
                legal_mask=np.packbits(np.ones(4672, dtype=bool)),
                stm=0,
                plies_left=-1,
            )
            for i in range(n)
        ]

    ds_dir = tmp_path / "synth"
    save_dataset_split(ds_dir / "train", make_rows(4), "train")
    save_dataset_split(ds_dir / "val", make_rows(4), "val")

    real_chnet = train_supervised_module.ChessNet

    class _ChessNetSpy(real_chnet):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if capture_loads is not None:
                orig_load = self.load_state_dict

                def _recording_load(state_dict, strict=True, **kwargs):
                    capture_loads.append((dict(state_dict), strict))
                    return orig_load(state_dict, strict=strict, **kwargs)

                self.load_state_dict = _recording_load

    monkeypatch.setattr(train_supervised_module, "ChessNet", _ChessNetSpy)

    kwargs = dict(
        train_dir=ds_dir / "train",
        val_dir=ds_dir / "val",
        batch_size=4,
        micro_batch_size=2,
        gradient_accumulation_steps=2,
        base_lr=0.001,
        warmup_steps=1,
        epochs=1,
        max_steps=1,
        checkpoint_dir=fake_repo / "models" / "ckpt_l04",
        log_dir=tmp_path / "runs_l04",
        num_blocks=2,
        num_filters=32,
        num_workers=0,
        gpu_resident=False,
        allow_uncertified_data=True,
        verify_identity="stat",
        device="cpu",
        seed=seed,
    )
    kwargs.update(overrides)
    return train_supervised(**kwargs)


def test_zc296_cudnn_deterministic_when_seed_provided(tmp_path, monkeypatch):
    """ZC-296: the real train_supervised entry point enables cuDNN deterministic
    mode and disables benchmark when a seed is provided."""
    prev_deterministic = torch.backends.cudnn.deterministic
    prev_benchmark = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False
        _train_supervised_tiny(tmp_path, monkeypatch, seed=42)
        assert torch.backends.cudnn.deterministic is True, (
            "train_supervised(seed=...) must set cudnn.deterministic (ZC-296)"
        )
        assert torch.backends.cudnn.benchmark is False, (
            "train_supervised(seed=...) must disable cudnn.benchmark (ZC-296)"
        )
    finally:
        torch.backends.cudnn.deterministic = prev_deterministic
        torch.backends.cudnn.benchmark = prev_benchmark


# ==============================================================================
# ZC-284: --resume-weights-only relaxed architecture matching
# ==============================================================================


def test_zc284_partial_weight_loading_for_transfer_learning(tmp_path, monkeypatch):
    """ZC-284: the production relaxed-resume path (train_supervised with
    resume_weights_only=True) loads exactly the shape-compatible subset of a
    foreign-architecture checkpoint with strict=False, skipping BatchNorm
    bookkeeping (ZC-072) and blocks the target does not have."""
    from python.model.chess_net import ChessNet

    num_blocks_source = 4
    source = ChessNet(in_channels=32, num_filters=32, num_blocks=num_blocks_source)
    # Distinctive marker so a real transfer is provable by value, not shape.
    with torch.no_grad():
        source.stem_conv.weight.fill_(7.25)

    src_ckpt_path = tmp_path / "foreign_4blocks.pt"
    torch.save(
        {
            "checkpoint_type": "supervised",
            "checkpoint_format": 1,
            "model": source.state_dict(),
            "optimizer": {"state": {}, "param_groups": [{"lr": 0.001, "params": [0]}]},
            "scheduler": {"current_step": 0},
            "num_blocks": num_blocks_source,
            "num_filters": 32,
            "step": 500,
            "epoch": 3,
            "run_metadata": build_run_metadata(run_type="supervised"),
            "provenance": build_provenance(run_id="src-4blocks", run_type="supervised"),
        },
        src_ckpt_path,
    )
    src_state = source.state_dict()

    loads: list = []
    _train_supervised_tiny(
        tmp_path,
        monkeypatch,
        seed=7,
        capture_loads=loads,
        num_blocks=2,
        num_filters=32,
        resume_path=str(src_ckpt_path),
        resume_weights_only=True,
    )

    # The trainer must have relaxed-loaded into the 2-block target model.
    target = ChessNet(in_channels=32, num_filters=32, num_blocks=2)
    relaxed = [(sd, strict) for sd, strict in loads if strict is False and sd]
    assert relaxed, "resume_weights_only must load weights with strict=False (ZC-284)"
    loaded_state = relaxed[-1][0]
    assert "stem_conv.weight" in loaded_state, (
        "the relaxed load must carry the shape-compatible stem weights"
    )

    # Only keys that exist in the target with equal shapes may be loaded...
    tgt_state = target.state_dict()
    for key, value in loaded_state.items():
        assert key in src_state, f"{key} was not in the source checkpoint"
        assert key in tgt_state, f"{key} does not exist in the 2-block target"
        assert value.shape == tgt_state[key].shape, f"{key} shape mismatch loaded anyway"
    # ...BatchNorm bookkeeping is never copied across networks (ZC-072)...
    assert not any("num_batches_tracked" in k for k in loaded_state)
    # ...and source blocks the target lacks are dropped, not force-loaded.
    assert not any(k.startswith("blocks.2.") or k.startswith("blocks.3.") for k in loaded_state)
    # The transfer is real: the loaded stem weight carries the checkpoint's value.
    assert torch.all(loaded_state["stem_conv.weight"] == src_state["stem_conv.weight"])
    assert loaded_state["stem_conv.weight"].shape == tgt_state["stem_conv.weight"].shape


# ==============================================================================
# ZC-297: RLTrainer.__init__ accepts seed parameter
# ==============================================================================


def test_zc297_rl_trainer_init_seed_parameter(tmp_path):
    """ZC-297: RLTrainer accepts seed: Optional[int] and seeds generators appropriately."""
    trainer = RLTrainer(
        model=ChessNet(19, 32, 2),
        replay_buffer=ReplayBuffer(buffer_dir=tmp_path / "buf_seed", capacity=32, create_new=True),
        device="cpu",
        batch_size=4,
        checkpoint_dir=tmp_path / "ckpt_seed",
        seed=123456,
    )
    assert trainer.seed == 123456
    assert trainer.run_metadata["seed"] == 123456

    # Default seed=None
    trainer_no_seed = RLTrainer(
        model=ChessNet(19, 32, 2),
        replay_buffer=ReplayBuffer(buffer_dir=tmp_path / "buf_none", capacity=32, create_new=True),
        device="cpu",
        batch_size=4,
        checkpoint_dir=tmp_path / "ckpt_none",
    )
    assert trainer_no_seed.seed is None
    assert trainer_no_seed.run_metadata["seed"] is None
