"""Regression tests for RL auto-resume selection and run-local pacing counters.

Covers the strength-audit findings PR-02 (poisoned auto-resume), PR-03
(pacing gate vs inherited supervised step counter), and RL-03 (staleness
filter arming + GPU-cache version provenance).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import python  # noqa: F401
from python.constants import PLANES_SHAPE
from python.model.chess_net import ChessNet
from python.selfplay.replay_buffer import (
    UNKNOWN_MODEL_VERSION,
    GpuResidentReplayCache,
    ReplayBuffer,
)
from python.selfplay.worker import SavedPosition
from python.train.train_rl import (
    RLTrainer,
    classify_optimizer_state,
    inspect_rl_checkpoint,
)
from scripts.run_phase4_rl import pacing_target_step


# ---------------------------------------------------------------------------
# Pacing gate (PR-03)
# ---------------------------------------------------------------------------


def test_pacing_target_step_floor_and_scaling():
    # Fresh buffer: floor of 500 supported steps, so a run can start training
    # before meaningful self-play production exists.
    assert pacing_target_step(0, 256, 16) == 500
    assert pacing_target_step(1000, 256, 16) == 500
    # Production-based growth: 100k positions * 16 reuses / 256 batch.
    assert pacing_target_step(100_000, 256, 16) == 6250
    # Ratio-8 scaling (audit 2026-11-28 W9 §d: absorbed from the deleted
    # test_phase4_triggers.py duplicate).
    assert pacing_target_step(50_000, 256, 8) == 1562
    assert pacing_target_step(50_000, 256, 16) == 3125


def test_warm_start_pacing_gate_is_open_immediately(tmp_path):
    """The Oct 26 failure: an inherited supervised step (6000) was compared
    against run-local buffer production, holding the gate closed ~100 minutes.
    Drive the REAL warm-start path (load_checkpoint on a supervised AdamW
    checkpoint with reset_step=True): the RL counter must reset to 0 so the
    pacing gate — exactly as the orchestrator computes it on the first check
    (run-local step vs pacing_target_step(run-local buffer production)) — is
    open on the first loop iteration, while the inherited counter alone would
    keep it closed."""
    trainer = _make_trainer(tmp_path, "warm")
    # Simulate a supervised AdamW checkpoint at step 6000 (the finetune shape).
    sup_ckpt = {
        "model": trainer.model.state_dict(),
        "optimizer": _opt_state({"exp_avg": 1, "exp_avg_sq": 1}),
        "_optimizer_type": "AdamW",
        "step": 6000,
    }
    p = tmp_path / "supervised_latest.pt"
    torch.save(sup_ckpt, p)
    trainer.load_checkpoint(p, reset_step=True)

    # The gate as Phase4Orchestrator._pacing_targets computes it on a fresh
    # (non-reset-buffer) run: paced_steps = trainer.step_num - 0.
    paced_steps = int(trainer.step_num)
    target = pacing_target_step(
        int(trainer.replay_buffer.total_added), trainer.batch_size, 16
    )
    assert trainer.step_num == 0, "warm start must reset the RL step counter"
    assert paced_steps <= target, (
        "warm start must open the pacing gate on the first loop iteration "
        f"(run-local step {paced_steps} > target {target})"
    )
    # The Oct 26 defect shape: comparing the inherited supervised step (6000)
    # against the fresh-run floor target would keep the gate closed.
    assert 6000 > target


# ---------------------------------------------------------------------------
# Optimizer-state classification and inspection (PR-02)
# ---------------------------------------------------------------------------


def _opt_state(per_param_keys: dict) -> dict:
    return {
        "state": {0: per_param_keys},
        "param_groups": [{"lr": 0.01, "params": [0]}],
    }


def test_classify_optimizer_state_variants():
    assert classify_optimizer_state({"optimizer": None}) == "empty"
    assert classify_optimizer_state({}) == "empty"
    # Adam-family per-param state (the supervised warm-start poison).
    assert (
        classify_optimizer_state({"optimizer": _opt_state({"exp_avg": 1, "exp_avg_sq": 1})})
        == "AdamW"
    )
    # SGD momentum buffer.
    assert classify_optimizer_state({"optimizer": _opt_state({"momentum_buffer": 1})}) == "SGD"
    # SGD before its first step has no per-param state.
    assert classify_optimizer_state({"optimizer": _opt_state({})}) == "empty"
    # Audit RL-09: the stamp no longer wins over contradicting contents — a
    # forged "SGD" stamp on Adam-family state classifies as AdamW so it can
    # never pass resume selection.
    assert (
        classify_optimizer_state(
            {"_optimizer_type": "SGD", "optimizer": _opt_state({"exp_avg": 1})}
        )
        == "AdamW"
    )
    # An agreeing stamp is honored.
    assert (
        classify_optimizer_state(
            {"_optimizer_type": "SGD", "optimizer": _opt_state({"momentum_buffer": 1})}
        )
        == "SGD"
    )
    # A stamp is authoritative when the state carries no per-param entries
    # (a first-save RL checkpoint legitimately has none yet).
    assert (
        classify_optimizer_state({"_optimizer_type": "SGD", "optimizer": _opt_state({})}) == "SGD"
    )
    # Unrecognizable keys.
    assert classify_optimizer_state({"optimizer": _opt_state({"something_else": 1})}) == "unknown"


def test_inspect_rl_checkpoint_metadata_and_rejection(tmp_path):
    ckpt = {
        "model": {"stem_conv.weight": torch.zeros(4)},
        "optimizer": _opt_state({"momentum_buffer": 1}),
        "_optimizer_type": "SGD",
        "step": 997,
        "model_version": 5,
        "buffer_write_head": 15947,
        "last_push_step": 800,
    }
    p = tmp_path / "phase4_ckpt_v5_step997.pt"
    torch.save(ckpt, p)
    info = inspect_rl_checkpoint(p)
    assert info is not None
    assert info["step"] == 997
    assert info["optimizer_class"] == "SGD"
    assert info["buffer_write_head"] == 15947

    # Garbage file → rejected, not raised.
    bad = tmp_path / "garbage.pt"
    bad.write_bytes(b"not a torch file")
    assert inspect_rl_checkpoint(bad) is None

    # Missing weights → rejected.
    no_model = tmp_path / "no_model.pt"
    torch.save({"step": 3}, no_model)
    assert inspect_rl_checkpoint(no_model) is None

    # Absent file → None.
    assert inspect_rl_checkpoint(tmp_path / "missing.pt") is None


# ---------------------------------------------------------------------------
# Auto-resume selection (PR-02 / B2)
# ---------------------------------------------------------------------------


def _write_ckpt(path: Path, *, step: int, optimizer_class: str, stamp: bool = True) -> None:
    if optimizer_class == "AdamW":
        opt = _opt_state({"exp_avg": 1, "exp_avg_sq": 1})
        opt_type = "AdamW"
    elif optimizer_class == "SGD":
        opt = _opt_state({"momentum_buffer": 1})
        opt_type = "SGD"
    else:  # empty SGD state (fresh optimizer, never stepped)
        opt = _opt_state({})
        opt_type = "SGD"
    ckpt = {
        "model": {"stem_conv.weight": torch.zeros(4)},
        "optimizer": opt,
        "step": step,
    }
    if stamp:
        ckpt["_optimizer_type"] = opt_type
    torch.save(ckpt, path)


def _select(path: Path):
    from scripts.run_phase4_rl import Phase4Orchestrator

    fake = types.SimpleNamespace(checkpoint_dir=path)
    return Phase4Orchestrator._select_resume_checkpoint(fake)


def test_auto_resume_skips_poisoned_and_picks_highest_step(tmp_path):
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    # The poisoned artifacts of the Oct 26 failed runs: full-strength AdamW
    # state under the highest-priority filenames.
    _write_ckpt(ckpt_dir / "phase4_final_checkpoint.pt", step=6000, optimizer_class="AdamW")
    _write_ckpt(ckpt_dir / "latest_checkpoint.pt", step=6000, optimizer_class="AdamW")
    _write_ckpt(ckpt_dir / "phase4_ckpt_v1_step6000.pt", step=6000, optimizer_class="AdamW")
    # The genuine Oct 22-23 SGD session checkpoint.
    _write_ckpt(ckpt_dir / "phase4_ckpt_v5_step997.pt", step=997, optimizer_class="SGD")
    # Unreadable junk that must not crash the scan.
    (ckpt_dir / "corrupt.pt").write_bytes(b"junk")

    choice = _select(ckpt_dir)
    assert choice is not None
    assert Path(choice).name == "phase4_ckpt_v5_step997.pt"


def test_auto_resume_all_poisoned_returns_none(tmp_path):
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    _write_ckpt(ckpt_dir / "phase4_final_checkpoint.pt", step=6000, optimizer_class="AdamW")
    assert _select(ckpt_dir) is None


def test_auto_resume_empty_dir_returns_none(tmp_path):
    assert _select(tmp_path / "does_not_exist") is None


def test_auto_resume_unstamped_healthy_sgd_selected(tmp_path):
    """Pre-stamp checkpoints (e.g. the Oct 22-23 step-997 file) are classified
    by their per-param state keys, not rejected for lacking a stamp."""
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    _write_ckpt(
        ckpt_dir / "phase4_ckpt_v5_step997.pt", step=997, optimizer_class="SGD", stamp=False
    )
    _write_ckpt(
        ckpt_dir / "phase4_ckpt_v1_step6000.pt", step=6000, optimizer_class="AdamW", stamp=False
    )
    choice = _select(ckpt_dir)
    assert choice is not None
    assert Path(choice).name == "phase4_ckpt_v5_step997.pt"


# ---------------------------------------------------------------------------
# Warm-start counter reset and provenance (PR-03 / B3)
# ---------------------------------------------------------------------------


def _one_hot(slot: int) -> np.ndarray:
    """Normalized one-hot visit distribution (valid policy target, SR-07)."""
    v = np.zeros(4672, dtype=np.float32)
    v[slot] = 1.0
    return v


def _make_trainer(tmp_path, name: str, reopen: bool = False) -> RLTrainer:
    """Build a trainer on a synthetic buffer.

    ``reopen=True`` reopens an EXISTING buffer directory (same buffer id and
    generation, no reset) — the legitimate same-buffer resume case of the
    audit SR-04 contract.
    """
    buf = ReplayBuffer(buffer_dir=tmp_path / f"buf_{name}", capacity=100, create_new=not reopen)
    if reopen:
        model = ChessNet(num_blocks=2, num_filters=32)
        return RLTrainer(
            model=model,
            replay_buffer=buf,
            batch_size=8,
            warmup_steps=5,
            total_steps=100,
            checkpoint_dir=tmp_path / f"ckpt_{name}",
            sync_weights_path=tmp_path / f"sync_{name}.pt",
        )
    # A few positions so train_step can sample immediately.
    rng = np.random.default_rng(0)
    positions = []
    for i in range(16):
        positions.append(
            SavedPosition(
                planes=(rng.random(PLANES_SHAPE) < 0.5).astype(np.float32),
                visits=_one_hot(i % 4672),
                outcome=i % 3,
                is_full_search=True,
                model_version=1,
                game_id=i + 1,
            )
        )
    buf.add_positions(positions)
    model = ChessNet(num_blocks=2, num_filters=32)
    return RLTrainer(
        model=model,
        replay_buffer=buf,
        batch_size=8,
        warmup_steps=5,
        total_steps=100,
        checkpoint_dir=tmp_path / f"ckpt_{name}",
        sync_weights_path=tmp_path / f"sync_{name}.pt",
    )


def test_warm_start_resets_rl_counters_and_records_provenance(tmp_path):
    trainer = _make_trainer(tmp_path, "a")
    # Simulate a supervised AdamW checkpoint at step 6000 (the finetune shape).
    sup_ckpt = {
        "model": trainer.model.state_dict(),
        "optimizer": _opt_state({"exp_avg": 1, "exp_avg_sq": 1}),
        "_optimizer_type": "AdamW",
        "step": 6000,
    }
    p = tmp_path / "supervised_latest.pt"
    torch.save(sup_ckpt, p)

    trainer.load_checkpoint(p, reset_step=True)
    assert trainer.step_num == 0
    assert trainer.last_push_step == 0
    assert trainer.inherited_step_num == 6000
    assert trainer.warm_start_step == 6000
    assert trainer.warm_start_path == str(p)
    # The first training step must be reachable immediately (no KeyError).
    metrics = trainer.train_step()
    assert metrics["step"] == 1


def test_rl_resume_keeps_step_counter_and_momentum(tmp_path):
    trainer = _make_trainer(tmp_path, "b")
    # A real optimizer step creates the momentum buffers a resume must preserve.
    metrics = trainer.train_step()
    assert metrics["step"] == 1
    p = Path(trainer.save_checkpoint(tmp_path / "resume_ckpt.pt", keep_last_n=-1))
    saved = torch.load(p, weights_only=False)
    assert saved["_optimizer_type"] == "SGD"
    assert saved["step"] == 1
    assert "inherited_supervised_step" not in saved or saved["inherited_supervised_step"] == 0
    # The format-2 artifact carries the buffer snapshot triple and generation.
    assert saved["buffer_state"]["generation"] == trainer.replay_buffer.buffer_generation

    # A restart re-opens the SAME buffer directory (create_new=False): the
    # generation persisted in meta.json round-trips, which is exactly the
    # real-process-restart path the resume contract must accept (CKP-05; the
    # same-buffer case of the SR-04 identity assertion).
    buf2 = ReplayBuffer(buffer_dir=tmp_path / "buf_b", capacity=100, create_new=False)
    model2 = ChessNet(num_blocks=2, num_filters=32)
    trainer2 = RLTrainer(
        model=model2,
        replay_buffer=buf2,
        batch_size=8,
        warmup_steps=5,
        total_steps=100,
        checkpoint_dir=tmp_path / "ckpt_b2",
        sync_weights_path=tmp_path / "sync_b2.pt",
    )
    trainer2.load_checkpoint(p)
    assert trainer2.step_num == 1
    # Momentum buffers survived the round trip.
    state = trainer2.optimizer.state_dict()["state"]
    assert any("momentum_buffer" in per_param for per_param in state.values())
    # The live buffer triple was adopted as a unit (no head/size desync).
    assert buf2.write_head == buf2.size
    assert trainer2.run_metadata["buffer_resume_decision"]["decision"] in (
        "identical_snapshot",
        "adopted_live_newer",
    )


def test_rl_resume_refuses_different_buffer_generation(tmp_path):
    """A checkpoint must not resume against an unrelated buffer generation.

    The healthy checkpoint's snapshot pointer refers to records in the buffer of
    its own generation; splicing it onto a freshly-created buffer (a different
    generation) is refused with a diagnostic instead of rewinding the head
    (audit CKP-05; the historical 15,947-vs-96,067 contradiction).
    """
    trainer = _make_trainer(tmp_path, "gen")
    trainer.train_step()
    p = trainer.save_checkpoint(tmp_path / "gen_ckpt.pt", keep_last_n=-1)

    # Same directory, but re-created from scratch: a NEW generation.
    buf_other = ReplayBuffer(buffer_dir=tmp_path / "buf_gen", capacity=100, create_new=True)
    trainer2 = RLTrainer(
        model=ChessNet(num_blocks=2, num_filters=32),
        replay_buffer=buf_other,
        batch_size=8,
        warmup_steps=5,
        total_steps=100,
        checkpoint_dir=tmp_path / "gen_ckpt_dir",
        sync_weights_path=tmp_path / "gen_sync.pt",
    )
    with pytest.raises(Exception, match="generation"):
        trainer2.load_checkpoint(p)
    # ...and the explicit acknowledgement path is available.
    trainer2.load_checkpoint(p, reset_buffer=True)
    assert trainer2.replay_buffer.size == 0  # nothing invented from the checkpoint

    # A checkpoint paired with a DIFFERENT buffer directory fails closed
    # unless the operator overrides it explicitly (SR-04).
    from python.train.train_rl import BufferCheckpointMismatchError

    trainer3 = _make_trainer(tmp_path, "c")
    with pytest.raises(BufferCheckpointMismatchError):
        trainer3.load_checkpoint(p)
    assert trainer3.load_checkpoint(p, allow_buffer_mismatch=True) == 1


# ---------------------------------------------------------------------------
# Staleness filter and version provenance (RL-03)
# ---------------------------------------------------------------------------


def _row(plane_val: float) -> np.ndarray:
    return np.full(PLANES_SHAPE, plane_val, dtype=np.float32)


def test_staleness_filter_excludes_unknown_and_stale_rows():
    cache = GpuResidentReplayCache(capacity=64, device="cpu")
    # 32 known-fresh rows (version 30) and 32 rows with unknown provenance.
    n_known, n_unknown = 32, 32
    planes = np.stack([_row(1.0)] * n_known + [_row(2.0)] * n_unknown)
    visits = np.zeros((n_known + n_unknown, 4672), dtype=np.float32)
    # Outcomes encode row class so sampled rows are identifiable.
    outcomes = np.array([1] * n_known + [2] * n_unknown, dtype=np.int64)
    full = np.ones(n_known + n_unknown, dtype=np.bool_)
    versions = np.array([30] * n_known + [UNKNOWN_MODEL_VERSION] * n_unknown, dtype=np.int32)
    cache.add_positions(
        planes=planes, visits=visits, outcomes=outcomes, full_search=full, versions=versions
    )

    batch = cache.sample_batch(batch_size=16)
    assert int(batch["outcomes"].min()) == 1  # unknown rows never sampled
    assert int(batch["outcomes"].max()) == 1


def test_staleness_filter_is_relative_from_first_push():
    cache = GpuResidentReplayCache(capacity=128, device="cpu")
    n = 128
    # Versions 0..127: rows more than 20 pushes behind the max (version < 107)
    # must be excluded even though the absolute max is well past any gate.
    versions = np.arange(n, dtype=np.int32)
    planes = np.stack([_row(1.0)] * n)
    visits = np.zeros((n, 4672), dtype=np.float32)
    outcomes = versions.astype(np.int64)  # outcome == version
    full = np.ones(n, dtype=np.bool_)
    cache.add_positions(
        planes=planes, visits=visits, outcomes=outcomes, full_search=full, versions=versions
    )

    # batch_size must not exceed the valid (fresh) row count, otherwise the
    # documented fallback (sample everything) kicks in.
    batch = cache.sample_batch(batch_size=16)
    assert int(batch["outcomes"].min()) >= 127 - cache.STALENESS_WINDOW


def test_staleness_filter_fallback_when_only_unknown_rows():
    cache = GpuResidentReplayCache(capacity=16, device="cpu")
    n = 8
    planes = np.stack([_row(1.0)] * n)
    visits = np.zeros((n, 4672), dtype=np.float32)
    outcomes = np.ones(n, dtype=np.int64)
    full = np.ones(n, dtype=np.bool_)
    # No versions argument → all rows stamped UNKNOWN.
    cache.add_positions(planes=planes, visits=visits, outcomes=outcomes, full_search=full)
    assert int(cache.gpu_versions[: cache.size].min()) == UNKNOWN_MODEL_VERSION
    batch = cache.sample_batch(batch_size=4)  # fallback must still sample
    assert batch["planes"].shape[0] == 4


def test_gpu_cache_restore_preserves_real_versions(tmp_path):
    buf = ReplayBuffer(buffer_dir=tmp_path / "buf", capacity=32, create_new=True)
    n = 16
    versions = np.arange(10, 10 + n, dtype=np.int32)
    positions = []
    for i in range(n):
        positions.append(
            types.SimpleNamespace(
                planes=_row(1.0),
                visits=_one_hot(i % 4672),
                outcome=int(i % 3),
                is_full_search=True,
                model_version=int(versions[i]),
                game_id=i + 1,
            )
        )
    buf.add_positions(positions)
    buf.enable_gpu_cache(capacity=8, device="cpu")
    assert buf.gpu_cache is not None
    restored = buf.gpu_cache.gpu_versions[: buf.gpu_cache.size].tolist()
    # The 8 most recent rows carry their true versions (18..25), not 0/unknown.
    assert restored == [18, 19, 20, 21, 22, 23, 24, 25]
