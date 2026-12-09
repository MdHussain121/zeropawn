"""Regression tests for the 2026-10-31 supervised-learning remediation (A-02, SLQ-01..24).

Each test names the finding it pins. A reintroduction of the original defect
must fail the corresponding test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from python.constants import NUM_PLANES, PLANES_SHAPE
from python.data.build_dataset import OUTCOME_UNAVAILABLE, save_dataset_split
from python.data.dataset import (
    MASK_PACKED_BYTES,
    BinaryChessDataset,
    GpuResidentDataLoader,
    SourceAwareCombinedDataset,
    decode_packed_masks,
)
from python.data.dataset_validation import (
    require_validated_dataset,
    validate_split,
    write_receipt,
)
from python.model.chess_net import ChessNet
from python.train.train_supervised import (
    WarmupCosineScheduler,
    legal_masked_policy_loss,
    save_checkpoint,
    train_step,
)

# ---------------------------------------------------------------------------
# Synthetic dataset helpers
# ---------------------------------------------------------------------------


def _make_positions(
    n: int, outcomes=None, plies=None, tactical=False, gid_offset: int = 1000, seed: int = 7
):
    """Synthetic PositionData objects for save_dataset_split."""
    from types import SimpleNamespace

    rng = np.random.default_rng(seed)
    positions = []
    for i in range(n):
        planes = rng.random(PLANES_SHAPE, dtype=np.float32)
        outcome = OUTCOME_UNAVAILABLE if outcomes is None else int(outcomes[i])
        ply = 0 if plies is None else int(plies[i])
        positions.append(
            SimpleNamespace(
                planes=planes,
                move_idx=int(rng.integers(0, 4672)),
                outcome=outcome,
                game_id=gid_offset + i,
                ply=ply,
                pos_hash=0,
                legal_mask=np.packbits(
                    np.concatenate([np.ones(100, dtype=bool), np.zeros(4572, dtype=bool)])
                ),
                stm=i % 2,
                plies_left=-1,  # Adoption ADP-13: MLH target (-1 = not computed)
            )
        )
    return positions


def _write_certified_dataset(root: Path, n_train=64, n_val=16, n_test=8):
    """Write a synthetic three-split dataset with role metadata and a genuine
    validation receipt, so the fail-closed gate certifies it."""
    # Deterministic WDL mix: 0/1/2 outcomes, all at ply >= 10 so the WDL mask
    # admits every row.
    outcomes_train = [0, 1, 2] * (n_train // 3) + [0] * (n_train % 3)
    outcomes_other = [0, 1, 2] * ((n_val + n_test) // 3)
    train = _make_positions(
        n_train, outcomes=outcomes_train, plies=[10] * n_train, gid_offset=1000, seed=7
    )
    val = _make_positions(
        n_val, outcomes=outcomes_other[:n_val], plies=[10] * n_val, gid_offset=2000, seed=8
    )
    test = _make_positions(
        n_test, outcomes=outcomes_other[n_val:], plies=[10] * n_test, gid_offset=3000, seed=9
    )
    save_dataset_split(root / "train", train, "train")
    save_dataset_split(root / "val", val, "val")
    save_dataset_split(root / "test", test, "test")

    reports = {}
    overall_ok = True
    for split in ("train", "val", "test"):
        # check_build_record=False: the synthetic fixture has no build record;
        # build-record agreement is exercised on the real rebuilt dataset.
        # scan_planes="full": the synthetic splits are tiny, so exhaustive is
        # cheap — and since P2-5 a bounded plane scan reports BOUNDED, which
        # makes report.overall "incomplete", never certifiable "pass"
        # (audit S2-03.2).
        report = validate_split(root / split, scan_planes="full", check_build_record=False)
        reports[split] = report
        overall_ok = overall_ok and report.overall == "pass"
    assert overall_ok, "synthetic fixture must pass validation"
    write_receipt(root, reports, overall="pass")
    return root


@pytest.fixture(scope="module")
def certified_dataset(tmp_path_factory):
    return _write_certified_dataset(tmp_path_factory.mktemp("cert_ds"))


# ---------------------------------------------------------------------------
# SLQ-05: the GPU-resident loader consumes the legal-mask stream
# ---------------------------------------------------------------------------


def test_slq05_mask_decode_matches_unpackbits():
    rng = np.random.default_rng(3)
    packed = rng.integers(0, 256, size=(9, MASK_PACKED_BYTES), dtype=np.uint8)
    ref = np.unpackbits(packed, axis=1)[:, :4672].astype(bool)
    got = decode_packed_masks(torch.from_numpy(packed))
    assert got.dtype == torch.bool
    assert (ref == got.numpy()).all()


def test_slq05_gpu_loader_yields_legal_mask_matching_disk_loader(certified_dataset):
    """The CUDA-default loader must expose the same mask stream as the
    disk-backed loader for identical row indices."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device("cuda")
    disk = BinaryChessDataset(certified_dataset / "train")
    gpu = GpuResidentDataLoader(
        certified_dataset / "train", batch_size=8, shuffle=False, device=device
    )
    assert gpu.has_masks, "schema-2 dataset must expose masks on the GPU path"
    batches = list(gpu)
    assert batches and "legal_mask" in batches[0]
    # Row i of the unshuffled loader must equal disk row i.
    gpu_masks = torch.cat([b["legal_mask"] for b in batches]).cpu()
    gpu_rows = torch.cat([b["move"] for b in batches]).cpu()
    for i in range(len(disk)):
        disk_sample = disk[i]
        assert torch.equal(gpu_masks[i], disk_sample["legal_mask"])
        assert int(gpu_rows[i]) == int(disk_sample["move"])
    gpu.close()


def test_slq05_mask_changes_loss_behavior():
    """The mask stream must change the loss: an illegal label raises when the
    mask is present and is silently smoothed when it is absent."""
    torch.manual_seed(0)
    logits = torch.randn(2, 4672)
    # Row 0: label 3 legal. Row 1: label 5 legal only when mask[1, 5] is set —
    # here it is not, so the mask path must raise (data-integrity gate).
    moves = torch.tensor([3, 5])
    mask = torch.zeros(2, 4672, dtype=torch.bool)
    mask[0, 3] = True
    mask[1, 7] = True
    with pytest.raises(ValueError):
        legal_masked_policy_loss(logits, moves, mask)
    # No mask → the same batch trains silently (fallback path).
    loss_unmasked = legal_masked_policy_loss(logits, moves, None)
    assert torch.isfinite(loss_unmasked)


# ---------------------------------------------------------------------------
# SLQ-06: tactical mate labels are live data through every loader
# ---------------------------------------------------------------------------


def _make_tactical_shard(root: Path):
    """Two-row tactical shard: one mate-labelled row (outcome 0, ply 10),
    one masked row (outcome 255, ply 0)."""
    mate = _make_positions(1, outcomes=[0], plies=[10])
    masked = _make_positions(1, outcomes=[OUTCOME_UNAVAILABLE], plies=[0])
    save_dataset_split(root, mate + masked, "train")
    return root


def test_slq06_disk_loader_passes_mate_labels_through(tmp_path):
    _make_tactical_shard(tmp_path / "tac")
    ds = BinaryChessDataset(tmp_path / "tac", is_tactical=True)
    mate_row = ds[0]
    masked_row = ds[1]
    assert int(mate_row["ply"]) == 10
    assert mate_row["value_target"].tolist() == [1.0, 0.0, 0.0]
    assert int(masked_row["ply"]) == 0
    assert masked_row["value_target"].tolist() == [0.0, 0.0, 0.0]


def test_slq06_combined_dataset_passes_mate_labels_through(tmp_path):
    _make_tactical_shard(tmp_path / "tac")
    # Build a minimal master shard next to the tactical one.
    save_dataset_split(
        tmp_path / "master",
        _make_positions(2, outcomes=[0, 1], plies=[12, 11]),
        "train",
    )
    master_ds = BinaryChessDataset(tmp_path / "master")
    tactics_ds = BinaryChessDataset(tmp_path / "tac", is_tactical=True)
    combined = SourceAwareCombinedDataset(master_ds, tactics_ds, tactics_ratio=0.5)
    # Rows 2..3 are the tactical rows: mate row must keep ply/target.
    assert int(combined[2]["ply"]) == 10
    assert combined[2]["value_target"].tolist() == [1.0, 0.0, 0.0]
    assert bool(combined[2]["is_tactical"]) is True
    assert int(combined[3]["ply"]) == 0
    assert combined[3]["value_target"].tolist() == [0.0, 0.0, 0.0]
    # Master rows keep their own labels.
    assert int(combined[0]["ply"]) == 12
    assert combined[0]["value_target"].tolist() == [1.0, 0.0, 0.0]


def test_slq06_gpu_tactics_path_passes_labels_through(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    _make_tactical_shard(tmp_path / "tac")
    save_dataset_split(
        tmp_path / "master", _make_positions(4, outcomes=[0, 1, 2, 0], plies=[12] * 4), "train"
    )
    loader = GpuResidentDataLoader(
        tmp_path / "master",
        batch_size=6,
        shuffle=False,
        device=torch.device("cuda"),
        tactics_dir=tmp_path / "tac",
    )
    batches = list(loader)
    all_ply = torch.cat([b["ply"] for b in batches]).cpu()
    all_targets = torch.cat([b["value_target"] for b in batches]).cpu()
    # Master rows (4) + tactics rows (2): the mate row sits at index 4.
    assert int(all_ply[4]) == 10, "mate row's stored ply must not be reset to 0"
    assert all_targets[4].tolist() == [1.0, 0.0, 0.0]
    assert all_targets[5].tolist() == [0.0, 0.0, 0.0]
    # The WDL mask the trainer computes must admit the mate row.
    mask = (all_ply >= 10) & (all_targets.sum(dim=-1) > 0)
    assert bool(mask[4]) and not bool(mask[5])
    loader.close()


# ---------------------------------------------------------------------------
# SLQ-01/Phase D: value-head gradient flow and direction
# ---------------------------------------------------------------------------


def _tiny_model():
    torch.manual_seed(11)
    return ChessNet(in_channels=NUM_PLANES, num_filters=16, num_blocks=1, num_actions=4672)


def test_value_head_receives_nonzero_gradient_on_valid_wdl():
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "planes": torch.randn(4, NUM_PLANES, 8, 8),
        "move": torch.tensor([10, 20, 30, 40]),
        "value_target": torch.eye(3)[[0, 1, 2, 0]],
        "ply": torch.tensor([10, 11, 12, 13]),
        "legal_mask": torch.ones(4, 4672, dtype=torch.bool),
    }
    result = train_step(model, batch, optimizer, "cpu", use_autocast=False, step_optimizer=True)
    grad_diag = result[7]
    assert grad_diag is not None
    assert grad_diag["value_grad_norm"] > 0.0, "valid WDL targets must reach the value head"


def test_value_head_gradient_exactly_zero_when_all_masked():
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "planes": torch.randn(4, NUM_PLANES, 8, 8),
        "move": torch.tensor([10, 20, 30, 40]),
        "value_target": torch.zeros(4, 3),
        "ply": torch.tensor([0, 1, 2, 3]),
        "legal_mask": torch.ones(4, 4672, dtype=torch.bool),
    }
    result = train_step(model, batch, optimizer, "cpu", use_autocast=False, step_optimizer=True)
    grad_diag = result[7]
    assert grad_diag is not None
    assert grad_diag["value_grad_norm"] == 0.0, "all-masked batches are not value supervision"
    assert grad_diag["total_grad_norm"] > 0.0, "policy loss must still produce gradients"


def test_value_head_gradient_direction_follows_labels():
    """Training toward win labels must increase P(win) and decrease P(loss)."""
    torch.manual_seed(5)
    model = ChessNet(in_channels=NUM_PLANES, num_filters=8, num_blocks=1, num_actions=4672)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    planes = torch.randn(8, NUM_PLANES, 8, 8)
    batch = {
        "planes": planes,
        "move": torch.randint(0, 4672, (8,)),
        "value_target": torch.zeros(8, 3),
        "ply": torch.full((8,), 10, dtype=torch.long),
        "legal_mask": torch.ones(8, 4672, dtype=torch.bool),
    }
    batch["value_target"][:, 0] = 1.0  # all wins

    def mean_probs():
        model.eval()
        with torch.no_grad():
            _, wdl = model(planes)
            p = torch.softmax(wdl, dim=-1).mean(dim=0)
        model.train()
        return p

    p_before = mean_probs()
    for _ in range(40):
        train_step(model, batch, optimizer, "cpu", use_autocast=False, step_optimizer=True)
    p_after = mean_probs()
    assert p_after[0] > p_before[0], "P(win) must increase under win supervision"
    assert p_after[2] < p_before[2], "P(loss) must decrease under win supervision"


# ---------------------------------------------------------------------------
# SLQ-11: single warmup formula + faithful resume geometry
# ---------------------------------------------------------------------------


def test_slq11_noarg_step_matches_get_lr():
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=2e-4)
    sched = WarmupCosineScheduler(opt, warmup_steps=4, total_steps=10, base_lr=2e-4)
    for expected_step in range(1, 11):
        lr = sched.step()  # no-arg advance
        assert abs(lr - sched.get_lr(expected_step)) < 1e-12, (
            f"no-arg step {expected_step} diverged from get_lr (SLQ-11)"
        )


def test_slq11_warmup_boundary_values():
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=2e-4)
    base_lr, min_lr, warmup = 2e-4, 1e-5, 500
    sched = WarmupCosineScheduler(opt, warmup_steps=warmup, total_steps=1000, base_lr=base_lr)
    assert sched.get_lr(0) == pytest.approx(min_lr)
    assert sched.get_lr(1) == pytest.approx(min_lr + (base_lr - min_lr) * (1 / warmup))
    assert sched.get_lr(warmup) == pytest.approx(base_lr)
    assert sched.get_lr(10_000) == pytest.approx(min_lr)


def test_slq11_resume_restores_checkpoint_geometry(tmp_path):
    """Resume continues the ORIGINAL schedule; CLI differences must not
    silently reshape it."""
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=2e-4)
    sched = WarmupCosineScheduler(opt, warmup_steps=50, total_steps=200, base_lr=2e-4)
    model = _tiny_model()
    ckpt = tmp_path / "c.pt"
    save_checkpoint(ckpt, model, opt, sched, step=10, epoch=0, best_val_loss=1.0)

    # Resume machinery equivalent: load the scheduler state the way the
    # trainer does (checkpoint geometry wins over differing CLI values).
    loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
    saved = loaded["scheduler"]
    cli_like = WarmupCosineScheduler(opt, warmup_steps=500, total_steps=9000, base_lr=2e-4)
    cli_like.warmup_steps = saved["warmup_steps"]
    cli_like.total_steps = saved["total_steps"]
    cli_like.base_lr = saved["base_lr"]
    cli_like.min_lr = saved["min_lr"]
    cli_like.current_step = saved.get("current_step", 0)
    assert cli_like.warmup_steps == 50
    assert cli_like.total_steps == 200
    # LR trajectory continues the original schedule exactly (the checkpoint's
    # scheduler counter was 0, so the next no-arg step is step 1).
    saved_step = saved.get("current_step", 0)
    assert abs(cli_like.step() - sched.get_lr(saved_step + 1)) < 1e-12


# ---------------------------------------------------------------------------
# SLQ-16: window skip clears gradients and steps nothing
# ---------------------------------------------------------------------------


def test_slq16_nonfinite_batch_clears_gradients(tmp_path):
    """SLQ-16, driven end to end through the REAL trainer: a non-finite
    micro-batch mid-window must leave no residual gradients behind. The
    clearing is done by the production window handler (train_supervised's
    ``_step_window`` skip branch calls ``optimizer.zero_grad(set_to_none=True)``);
    the test only spies on the real ``train_step`` boundary to observe the
    gradient state entering each call. The defect shape (handler stops
    clearing on skip) makes the first post-skip train_step see stale
    gradients and fails this test."""
    from types import SimpleNamespace

    import python.train.train_supervised as tsl
    from python.train.train_supervised import train_supervised

    rng = np.random.default_rng(0)

    def rows(n, outcomes, nan_row=None):
        out = []
        for i in range(n):
            planes = rng.random(PLANES_SHAPE, dtype=np.float32)
            if nan_row is not None and i == nan_row:
                planes[0, 0, 0] = float("nan")
            out.append(
                SimpleNamespace(
                    planes=planes,
                    move_idx=int(rng.integers(0, 4672)),
                    outcome=outcomes[i % 3],
                    game_id=500 + i,
                    ply=10,
                    pos_hash=0,
                    legal_mask=np.packbits(np.ones(4672, dtype=bool)),
                    stm=i % 2,
                    plies_left=-1,  # Adoption ADP-13: MLH target (-1 = not computed)
                )
            )
        return out

    ds_dir = tmp_path / "ds"
    # 8 rows, micro-batch 2, window 2 micro-batches: the NaN row (index 3)
    # lands in the SECOND micro-batch of window 0, after the first
    # micro-batch has already accumulated real gradients.
    save_dataset_split(ds_dir / "train", rows(8, [0, 1, 2], nan_row=3), "train")
    save_dataset_split(ds_dir / "val", rows(4, [0, 1, 2, 0]), "val")

    events: list[dict] = []
    real_train_step = tsl.train_step

    def spy_train_step(**kwargs):
        model = kwargs["model"]
        residual = sum(
            float(p.grad.abs().sum())
            for p in model.parameters()
            if p.grad is not None
        )
        result = real_train_step(**kwargs)
        events.append(
            {"residual_grad_on_entry": residual, "skip": bool(result[6])}
        )
        return result

    tsl.train_step = spy_train_step
    try:
        metrics = train_supervised(
            train_dir=ds_dir / "train",
            val_dir=ds_dir / "val",
            batch_size=4,
            micro_batch_size=2,
            gradient_accumulation_steps=2,
            base_lr=0.001,
            warmup_steps=1,
            epochs=1,
            max_steps=20,
            checkpoint_dir=tmp_path / "ckpts",
            num_blocks=2,
            num_filters=32,
            num_workers=0,
            gpu_resident=False,
            # The synthetic row carries a NaN plane, which the plane scan
            # rejects; the fail-closed gate would (correctly) refuse it. This
            # test exercises the loop's skip path, so it opts out explicitly.
            allow_uncertified_data=True,
            verify_identity="stat",
            # Deterministic batch order (SA5-03): with this seed the NaN row
            # lands in a mid-window micro-batch, not the epoch's last one.
            seed=7,
        )
    finally:
        tsl.train_step = real_train_step

    assert isinstance(metrics, dict) and metrics
    skip_idx = [i for i, e in enumerate(events) if e["skip"]]
    assert skip_idx, "the NaN micro-batch must report skip=True through train_step"
    first_skip = skip_idx[0]
    # Precondition: the skipped micro-batch is mid-window, i.e. real gradients
    # had accumulated from earlier micro-batches of the same window.
    assert first_skip > 0, "NaN row must not land in the very first micro-batch"
    assert events[first_skip]["residual_grad_on_entry"] > 0, (
        "the window must have partially accumulated gradients before the skip"
    )
    # SLQ-16 contract: the window handler cleared those gradients — the next
    # train_step (the following window's first micro-batch) must start from a
    # clean gradient state, WITHOUT the test calling zero_grad itself.
    assert first_skip + 1 < len(events), "the run must continue past the skipped window"
    assert events[first_skip + 1]["residual_grad_on_entry"] == 0, (
        "a skipped window must not leave residual gradients for the next "
        "window (SLQ-16): the handler must zero them on skip"
    )
    # The skip is also visible in the durable telemetry.
    telemetry_lines = (tmp_path / "ckpts" / "telemetry.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in telemetry_lines]
    assert any(
        r.get("event") == "train_step" and r.get("window_skipped") for r in records
    )


# ---------------------------------------------------------------------------
# SLQ-17: supervised saves carry optimizer/checkpoint stamps
# ---------------------------------------------------------------------------


def test_slq17_checkpoint_stamps(tmp_path):
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    sched = WarmupCosineScheduler(optimizer, warmup_steps=5, total_steps=10, base_lr=1e-4)
    ckpt = tmp_path / "c.pt"
    save_checkpoint(ckpt, model, optimizer, sched, step=1, epoch=0, best_val_loss=1.0)
    loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert loaded.get("checkpoint_type") == "supervised"
    assert loaded.get("_optimizer_type") == "AdamW"


# ---------------------------------------------------------------------------
# SLQ-18/SLQ-19: tactics default parity and combined __len__
# ---------------------------------------------------------------------------


def test_slq19_combined_len_is_total(tmp_path):
    save_dataset_split(
        tmp_path / "master", _make_positions(3, outcomes=[0, 1, 2], plies=[10] * 3), "train"
    )
    _make_tactical_shard(tmp_path / "tac")
    master_ds = BinaryChessDataset(tmp_path / "master")
    tactics_ds = BinaryChessDataset(tmp_path / "tac", is_tactical=True)
    combined = SourceAwareCombinedDataset(master_ds, tactics_ds, tactics_ratio=0.5)
    assert len(combined) == len(master_ds) + len(tactics_ds), (
        "direct iteration must see every sample (SLQ-19)"
    )
    sampler = combined.get_sampler(num_samples=combined.n_master)
    assert sampler.num_samples == combined.n_master


def test_slq18_tactics_ratio_default_shared(tmp_path, monkeypatch):
    """The trainer resolves the shared default before either loader branch:
    tactics-dir without an explicit ratio must mean 0.3 on BOTH paths."""
    from python.train import train_supervised as ts

    root = _write_certified_dataset(tmp_path / "ds", n_train=8, n_val=4)
    tac_dir = tmp_path / "tac"
    _make_tactical_shard(tac_dir)

    class _StopAfterCapture(RuntimeError):
        pass

    seen_cpu_ratios = []
    orig_combined = ts.SourceAwareCombinedDataset

    def _spy_combined(*args, **kwargs):
        seen_cpu_ratios.append(kwargs.get("tactics_ratio"))
        raise _StopAfterCapture()

    monkeypatch.setattr(ts, "SourceAwareCombinedDataset", _spy_combined)
    with pytest.raises(_StopAfterCapture):
        ts.train_supervised(
            train_dir=root / "train",
            val_dir=root / "val",
            tactics_dir=tac_dir,
            tactics_ratio=None,
            device="cpu",
            gpu_resident=False,
            allow_uncertified_data=True,
            checkpoint_dir=tmp_path / "ckpts_cpu",
            num_blocks=2,
            num_filters=32,
        )
    assert seen_cpu_ratios == [0.3]

    monkeypatch.setattr(ts, "SourceAwareCombinedDataset", orig_combined)
    seen_gpu_ratios = []

    def _spy_gpu_loader(*args, **kwargs):
        seen_gpu_ratios.append(kwargs.get("tactics_ratio"))
        raise _StopAfterCapture()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: "FakeGPU")
    monkeypatch.setattr(ts, "GpuResidentDataLoader", _spy_gpu_loader)
    with pytest.raises(_StopAfterCapture):
        ts.train_supervised(
            train_dir=root / "train",
            val_dir=root / "val",
            tactics_dir=tac_dir,
            tactics_ratio=None,
            device="cuda",
            gpu_resident=True,
            allow_uncertified_data=True,
            checkpoint_dir=tmp_path / "ckpts_gpu",
            num_blocks=2,
            num_filters=32,
        )
    assert seen_gpu_ratios == [0.3]


# ---------------------------------------------------------------------------
# SLQ-08: the consumption gate stays fail-closed
# ---------------------------------------------------------------------------


def test_slq08_gate_refuses_roleless_dataset(tmp_path):
    save_dataset_split(
        tmp_path / "train", _make_positions(4, outcomes=[0, 1, 2, 0], plies=[10] * 4), "train"
    )
    # Strip the role declaration → the gate must refuse.
    meta_path = tmp_path / "train" / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta.pop("role", None)
    meta.pop("label_semantics", None)
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(Exception) as excinfo:
        require_validated_dataset(tmp_path / "train", consumer="test")
    assert "role" in str(excinfo.value).lower()


def test_slq08_gate_refuses_uncertified_data(tmp_path):
    root = _write_certified_dataset(tmp_path / "ds", n_train=8, n_val=4)
    (root / "validation_receipt.json").unlink()
    with pytest.raises(Exception):
        require_validated_dataset(root / "train", consumer="test", deep=False)
    # Explicit uncertified opt-in warns but proceeds with the role invariants.
    gate = require_validated_dataset(
        root / "train", consumer="test", allow_uncertified=True, deep=False
    )
    assert gate.certified is False
    assert gate.warnings


def test_slq08_gate_accepts_certified_dataset(certified_dataset):
    gate = require_validated_dataset(certified_dataset / "train", consumer="test", deep=True)
    assert gate.certified is True
    assert gate.role is not None and gate.role.name == "games_wdl"


# ---------------------------------------------------------------------------
# SLQ-01/SLQ-07: registry fails closed on disqualified checkpoints
# ---------------------------------------------------------------------------


def test_registry_rejects_disqualified_warm_start(tmp_path, monkeypatch):
    from python.model import checkpoint_registry as cr

    # Build a real 12x128 file: architecture is now derived from the weight
    # tensors (ZC-023), so a spoofed header over a 2x32 payload no longer passes
    # the architecture gate. With conforming weights the status check (not the
    # arch check and not the weight-less-container rejection from finding CKP-06)
    # is what rejects it. The registry entry names this exact path: registry
    # matching is path-first (a byte-identical copy at another path must not
    # inherit the original's status).
    from python.model.chess_net import ChessNet

    ckpt = tmp_path / "latest_checkpoint.pt"
    torch.save(
        {
            "model": ChessNet(num_blocks=12, num_filters=128).state_dict(),
            "num_blocks": 12,
            "num_filters": 128,
        },
        ckpt,
    )
    registry = {
        "checkpoints": [
            {
                "path": str(ckpt),
                "file": str(ckpt),
                "sha256": "aa" * 32,
                "status": "disqualified",
                "disqualified_at": "2026-10-31",
                "disqualification": {
                    "reason": "superseded_value_head",
                    "detail": "value head trained on corrupted targets",
                },
            }
        ]
    }
    monkeypatch.setattr(cr, "load_registry", lambda repo_root=".": registry)
    monkeypatch.setattr(cr, "compute_sha256", lambda path, chunk_size=1 << 20: "aa" * 32)

    with pytest.raises(cr.WarmStartValidationError) as excinfo:
        cr.validate_warm_start(ckpt, repo_root=str(tmp_path))
    assert "DISQUALIFIED" in str(excinfo.value)
    assert "superseded_value_head" in str(excinfo.value)


# ---------------------------------------------------------------------------
# SLQ-09: the builder carves a real, disjoint test split
# ---------------------------------------------------------------------------

# Site tags whose sha256 identity hashes land in a known split bucket:
# val = hash % 100 in {0, 1}, test = 2, train = anything else (precomputed).
_SPLIT_SITE_TAGS = {"train": "bkt73", "val": "bkt79", "test": "bkt206"}


def test_slq09_builder_splits_and_stm(tmp_path):
    """build_binary_dataset produces train/val/test with real WDL labels,
    per-row stm sidecars, a build record, and disjoint game IDs."""
    import chess.pgn

    from python.data.build_dataset import build_binary_dataset

    moves_by_result = {
        "1-0": "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 1-0",
        "0-1": "1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Nf3 Be7 5. Bg5 O-O 6. e3 d5 0-1",
        "1/2-1/2": "1. Nf3 Nf6 2. g3 g6 3. Bg2 Bg7 4. O-O O-O 5. d3 d6 1/2-1/2",
    }
    pgn_path = tmp_path / "games.pgn"
    with open(pgn_path, "w", encoding="utf-8") as f:
        for split, tag in _SPLIT_SITE_TAGS.items():
            result = {"train": "1-0", "val": "0-1", "test": "1/2-1/2"}[split]
            f.write(
                f'[Event "T"]\n[Site "https://example.test/{tag}"]\n'
                f'[White "W_{tag}"]\n[Black "B_{tag}"]\n[Result "{result}"]\n\n'
                f"{moves_by_result[result]}\n\n"
            )

    out_dir = tmp_path / "ds"
    n_train, n_val, n_removed = build_binary_dataset(pgn_path, out_dir)
    assert n_train > 0 and n_val > 0
    assert (out_dir / "test" / "planes.bin").is_file(), "test split must be written"

    for split in ("train", "val", "test"):
        meta = json.loads((out_dir / split / "metadata.json").read_text())
        assert meta["role"] == "games_wdl"
        assert meta["schema_version"] == "1.1"
        outcomes = np.fromfile(out_dir / split / "outcomes.bin", dtype=np.uint8)
        assert (outcomes != OUTCOME_UNAVAILABLE).all(), "PGN games always carry WDL labels"
        assert set(np.unique(outcomes).tolist()) <= {0, 1, 2}
        stm = np.fromfile(out_dir / split / "stm.bin", dtype=np.uint8)
        assert set(np.unique(stm).tolist()) <= {0, 1}
        masks = np.fromfile(out_dir / split / "masks.bin", dtype=np.uint8)
        assert masks.size == len(outcomes) * MASK_PACKED_BYTES

    # Deterministic bucket routing: the tagged games must land in their
    # designated splits (verified through unique game IDs).
    import hashlib

    for split, tag in _SPLIT_SITE_TAGS.items():
        gid = int(hashlib.sha256(tag.encode()).hexdigest()[:16], 16)
        ids = np.fromfile(out_dir / split / "game_ids.bin", dtype=np.uint64)
        assert gid in set(ids.tolist()), f"game tagged {tag} must land in the {split} split"

    # Build record binds source + outputs.
    record = json.loads((out_dir / "build_record.json").read_text())
    assert record["source"]["sha256"]
    assert set(record["outputs"].keys()) == {"train", "val", "test"}
    assert record["counts"]["final_test_positions"] > 0

    # Cross-split integrity: exhaustive and clean on this tiny artifact.
    from python.data.dataset_validation import check_split_integrity

    results = check_split_integrity(
        out_dir / "train", out_dir / "val", exhaustive_states=True, test_dir=out_dir / "test"
    )
    for r in results:
        assert r.status.value == "pass", f"{r.name}: {r.detail}"
