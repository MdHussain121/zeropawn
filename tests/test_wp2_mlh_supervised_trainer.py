"""WP2 remediation (audit 2026-12-06): supervised MLH aux-loss wiring.

Covers findings S19-F04 (supervised half), S09-F03 and the trainer half of
S04-F02:

1. S19-F04: no test ever drove the supervised ``train_step`` with a batch
   carrying finite ``plies_left`` targets, so the ADP-13 auxiliary loss could
   regress to a no-op unnoticed. These tests drive the REAL ``train_step`` with
   a fixed-logit model that exposes ``forward_with_aux`` and assert the aux term
   enters the loss and the gradients exactly as
   ``mlh_weight * moves_left_loss(...)``.
2. S09-F03: ``train_supervised()`` mutated the module globals
   ``MLH_WEIGHT``/``MLH_MAX_EFFECT`` and never restored them, so a later
   in-process call with ``mlh_weight=None`` silently inherited the previous
   run's override. A tiny real run (through the certified data gate) must leave
   the module defaults untouched and a second run must resolve "None" back to
   the module default (ADP-13 default-ON preserved).
3. S04-F02 (trainer half): ``train_supervised(device=..., policy_target_temp=...,
   label_smoothing=..., value_loss_weight=...)`` were swallowed by ``**kwargs``.
   A tiny real run must honor them (observable in the run manifest).
"""

from __future__ import annotations

import json

import pytest
import torch

from python.train import train_supervised as sup_module
from python.train.train_supervised import train_step
from python.train.train_rl import moves_left_loss

NUM_PLANES = sup_module.NUM_PLANES

class _FixedAuxModel(torch.nn.Module):
    """Fixed-logit model with an aux head, so losses are exactly computable.

    The policy/WDL logits are constants (they do receive gradients, which is
    fine); the moves-left head is a single trainable scalar so the aux-loss
    gradient can be observed directly on ``mlh_head.grad``.
    """

    def __init__(self, mlh_pred: float = 0.0) -> None:
        super().__init__()
        self.num_blocks = 1
        self.num_filters = 8
        self.policy_logits = torch.nn.Parameter(torch.zeros(4672))
        self.wdl_logits = torch.nn.Parameter(torch.tensor([1.0, 0.0, -1.0]))
        self.mlh_head = torch.nn.Parameter(torch.tensor([mlh_pred]))
        self.forward_calls = 0
        self.aux_calls = 0

    def forward(self, planes: torch.Tensor):
        self.forward_calls += 1
        n = planes.shape[0]
        return (
            self.policy_logits.unsqueeze(0).expand(n, -1),
            self.wdl_logits.unsqueeze(0).expand(n, -1),
        )

    def forward_with_aux(self, planes: torch.Tensor):
        self.aux_calls += 1
        n = planes.shape[0]
        return (
            self.policy_logits.unsqueeze(0).expand(n, -1),
            self.wdl_logits.unsqueeze(0).expand(n, -1),
            self.mlh_head.unsqueeze(0).expand(n, 1),
        )


def _supervised_batch(plies_left, n=3):
    """A supervised micro-batch with soft targets and explicit plies_left."""
    pl = torch.as_tensor(plies_left, dtype=torch.float32)
    assert pl.shape[0] == n
    return {
        "planes": torch.randn(n, NUM_PLANES, 8, 8),
        # Soft policy target concentrated on action 2 (identical for every row,
        # so the policy loss is a known constant across differential runs).
        "policy_target": torch.nn.functional.one_hot(
            torch.full((n,), 2), num_classes=4672
        ).float(),
        "move": torch.full((n,), 2, dtype=torch.long),
        "value_target": torch.tensor([[1.0, 0.0, 0.0]] * n),
        "ply": torch.full((n,), 20, dtype=torch.long),  # >= 10: WDL loss active
        "plies_left": pl,
    }


# ────────────────────────── S19-F04: supervised step ──────────────────────────


def test_supervised_train_step_applies_mlh_aux_loss():
    """Finite plies_left + forward_with_aux + weight>0 => aux term in the loss.

    The reported scalar total excludes the aux term (it is added only to the
    backward loss), so the aux contribution is pinned through the ADP-13
    observability channel ``grad_diag["mlh_loss"]``, which must equal
    ``mlh_weight * moves_left_loss(...)`` exactly. lr=0 keeps the weights (and
    therefore the expected value) stable across the optimizer step.
    """
    torch.manual_seed(0)
    model = _FixedAuxModel(mlh_pred=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)  # no weight update
    batch = _supervised_batch([3.0, -1.0, 0.0])

    tot, pol, wdl, t1, t3, ent, skip, grad_diag = train_step(
        model=model,
        batch=batch,
        optimizer=optimizer,
        device="cpu",
        use_autocast=False,
        accum_steps=1,
        step_optimizer=True,
        zero_grad=True,
        mlh_weight=1.0,
        mlh_max_effect=0.0345,
    )
    assert not skip
    assert model.aux_calls == 1, "aux head was not queried despite mlh_weight>0"
    assert model.forward_calls == 0, "full model ran a second forward pass"

    expected = moves_left_loss(
        model.mlh_head.detach().expand(3, 1),
        batch["plies_left"],
        max_effect=0.0345,
    )
    assert expected is not None and float(expected) > 0.0
    assert grad_diag is not None
    assert grad_diag["mlh_loss"] == pytest.approx(float(expected), rel=1e-5)


def test_supervised_train_step_aux_term_reaches_gradients():
    """The aux term enters the backward graph: the aux head receives grads."""
    torch.manual_seed(0)
    model = _FixedAuxModel(mlh_pred=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)
    batch = _supervised_batch([3.0, -1.0, 0.0])

    *_, skip, grad_diag = train_step(
        model=model,
        batch=batch,
        optimizer=optimizer,
        device="cpu",
        use_autocast=False,
        accum_steps=1,
        step_optimizer=False,  # backward only: grads survive for inspection
        zero_grad=True,
        mlh_weight=1.0,
        mlh_max_effect=0.0345,
    )
    assert not skip
    assert grad_diag is None  # diagnostics are only built on optimizer steps
    # pred=0.0 vs log1p(3) targets is a non-trivial residual => non-zero grad.
    assert model.mlh_head.grad is not None
    assert float(model.mlh_head.grad.abs().sum()) > 0.0


def test_supervised_train_step_mlh_disabled_when_weight_zero():
    """mlh_weight=0 keeps the historical path: plain forward, no aux loss."""
    torch.manual_seed(0)
    model = _FixedAuxModel(mlh_pred=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)
    batch = _supervised_batch([3.0, -1.0, 0.0])

    tot, pol, wdl, t1, t3, ent, skip, grad_diag = train_step(
        model=model,
        batch=batch,
        optimizer=optimizer,
        device="cpu",
        use_autocast=False,
        accum_steps=1,
        step_optimizer=True,
        zero_grad=True,
        mlh_weight=0.0,
        mlh_max_effect=0.0345,
    )
    assert not skip
    assert model.aux_calls == 0
    assert grad_diag is not None
    assert grad_diag["mlh_loss"] == 0.0
    # And the disabled path never touches the aux head's gradient.
    *_, skip2, _ = train_step(
        model=model,
        batch=batch,
        optimizer=optimizer,
        device="cpu",
        use_autocast=False,
        accum_steps=1,
        step_optimizer=False,
        zero_grad=True,
        mlh_weight=0.0,
        mlh_max_effect=0.0345,
    )
    assert model.mlh_head.grad is None, "disabled aux head must not receive grads"


def test_supervised_train_step_mlh_mixed_sentinel_rows():
    """Sentinel (-1) rows are skipped: only finite targets shape the aux term."""
    torch.manual_seed(0)
    model = _FixedAuxModel(mlh_pred=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)
    batch = _supervised_batch([2.0, -1.0, -1.0])

    tot, pol, wdl, t1, t3, ent, skip, grad_diag = train_step(
        model=model,
        batch=batch,
        optimizer=optimizer,
        device="cpu",
        use_autocast=False,
        accum_steps=1,
        step_optimizer=True,
        zero_grad=True,
        mlh_weight=0.5,
        mlh_max_effect=0.02,
    )
    expected = moves_left_loss(
        model.mlh_head.detach().expand(3, 1),
        batch["plies_left"],
        max_effect=0.02,
    )
    assert expected is not None
    assert grad_diag["mlh_loss"] == pytest.approx(float(expected), rel=1e-5)

    # All-sentinel batch: the aux loss contributes nothing at all.
    model2 = _FixedAuxModel(mlh_pred=0.0)
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=0.0)
    batch_all_unknown = _supervised_batch([-1.0, -1.0, -1.0])
    *_, skip2, grad_diag2 = train_step(
        model=model2,
        batch=batch_all_unknown,
        optimizer=optimizer2,
        device="cpu",
        use_autocast=False,
        accum_steps=1,
        step_optimizer=True,
        zero_grad=True,
        mlh_weight=0.5,
        mlh_max_effect=0.02,
    )
    assert not skip2
    assert grad_diag2["mlh_loss"] == 0.0


# ───────────────── S09-F03 + S04-F02: real tiny supervised run ─────────────────


PGN_3_GAMES = (
    '[Event "T"]\n[White "W1"]\n[Black "B1"]\n[Result "1-0"]\n\n'
    "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 8. c3 O-O 9. h3 Nb8 10. d4 Nbd7 1-0\n\n"
    '[Event "T2"]\n[White "W2"]\n[Black "B2"]\n[Result "0-1"]\n\n'
    "1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Nf3 Be7 5. Bg5 O-O 6. e3 Nbd7 7. Rc1 c6 8. Bd3 dxc4 9. Bxc4 Nd5 10. Bxe7 Qxe7 0-1\n\n"
    '[Event "T3"]\n[White "W3"]\n[Black "B3"]\n[Result "1/2-1/2"]\n\n'
    "1. Nf3 Nf6 2. g3 g6 3. Bg2 Bg7 4. O-O O-O 5. d3 d6 6. e4 e5 7. Nc3 Nc6 8. h3 h6 9. Be3 Be6 10. Qd2 Qd7 1/2-1/2\n"
)


def _build_tiny_dataset(tmp_path):
    """A real certified train/val pair with the plies_left stream (ADP-13)."""
    import chess.pgn
    import io

    from python.data.build_dataset import process_pgn_game, save_dataset_split
    from python.data.dataset_validation import validate_split, write_receipt

    ds_dir = tmp_path / "synth_ds"
    train_positions, val_positions = [], []
    with io.StringIO(PGN_3_GAMES) as f:
        game_no = 0
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            _gid, _split, pos_list = process_pgn_game(game)
            (train_positions if game_no == 0 else val_positions).extend(pos_list[1:])
            game_no += 1
    assert train_positions and val_positions
    save_dataset_split(ds_dir / "train", train_positions, "train")
    save_dataset_split(ds_dir / "val", val_positions, "val")

    reports = {
        split: validate_split(ds_dir / split, scan_planes="full", check_build_record=False)
        for split in ("train", "val")
    }
    for split, report in reports.items():
        assert report.overall == "pass", f"{split} fixture must validate: {report.checks}"
    write_receipt(ds_dir, reports, overall="pass")
    return ds_dir


def _tiny_run(tmp_path, name, ds_dir, **overrides):
    ckpt_dir = tmp_path / f"ckpts_{name}"
    kwargs = dict(
        train_dir=ds_dir / "train",
        val_dir=ds_dir / "val",
        batch_size=4,
        micro_batch_size=2,
        gradient_accumulation_steps=2,
        base_lr=0.001,
        warmup_steps=1,
        epochs=1,
        max_steps=2,
        checkpoint_dir=ckpt_dir,
        log_dir=tmp_path / f"runs_{name}",
        num_blocks=2,
        num_filters=32,
        num_workers=0,
        gpu_resident=False,
        seed=1234,
    )
    kwargs.update(overrides)
    metrics = sup_module.train_supervised(**kwargs)
    manifest = json.loads((ckpt_dir / "run_manifest.json").read_text())
    return metrics, manifest


def test_tiny_supervised_run_mlh_default_on_and_no_global_leak(tmp_path):
    """S09-F03: explicit mlh overrides must not leak into the module globals.

    Run 1 passes mlh_weight=0.25 explicitly; run 2 passes nothing and must
    resolve back to the module default (1.0). Before the fix run 2 silently
    inherited 0.25 and the globals stayed mutated for every later caller.
    """
    ds_dir = _build_tiny_dataset(tmp_path)
    default_weight = float(sup_module.MLH_WEIGHT)
    default_effect = float(sup_module.MLH_MAX_EFFECT)
    try:
        _m1, manifest1 = _tiny_run(
            tmp_path, "leak1", ds_dir, mlh_weight=0.25, mlh_max_effect=0.05
        )
        # Run 1 applied its explicit override...
        assert manifest1["config"]["mlh_weight"] == pytest.approx(0.25)
        assert manifest1["config"]["mlh_max_effect"] == pytest.approx(0.05)
        # ...without mutating process-global state.
        assert float(sup_module.MLH_WEIGHT) == pytest.approx(default_weight)
        assert float(sup_module.MLH_MAX_EFFECT) == pytest.approx(default_effect)

        # Run 2 (mlh_weight=None) resolves to the module default, NOT run 1's
        # override, and stays default-ON (ADP-13).
        _m2, manifest2 = _tiny_run(tmp_path, "leak2", ds_dir)
        assert manifest2["config"]["mlh_weight"] == pytest.approx(default_weight)
        assert manifest2["config"]["mlh_weight"] == pytest.approx(1.0)
        assert manifest2["config"]["mlh_max_effect"] == pytest.approx(default_effect)
    finally:
        sup_module.MLH_WEIGHT = default_weight
        sup_module.MLH_MAX_EFFECT = default_effect


def test_tiny_supervised_run_honors_device_and_loss_kwargs(tmp_path):
    """S04-F02: device/policy_target_temp/label_smoothing/value_loss_weight
    forwarded by the CLI are trainer parameters, not silent **kwargs no-ops.

    A CPU request must train on CPU even on a CUDA box (manifest host device),
    and the loss kwargs must be visible in the run manifest's config section.
    """
    ds_dir = _build_tiny_dataset(tmp_path)
    _metrics, manifest = _tiny_run(
        tmp_path,
        "cli_kwargs",
        ds_dir,
        device="cpu",
        policy_target_temp=0.7,
        label_smoothing=0.1,
        value_loss_weight=0.6,
    )
    assert manifest["host"]["device"] == "cpu"
    assert manifest["config"]["policy_target_temp"] == pytest.approx(0.7)
    assert manifest["config"]["label_smoothing"] == pytest.approx(0.1)
    assert manifest["config"]["value_loss_weight"] == pytest.approx(0.6)
