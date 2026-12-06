"""WP2 remediation (audit 2026-12-06): RL-side MLH aux-loss wiring (S09-F02).

The RL moves-left auxiliary loss was unreachable dead code: ``RLTrainer`` had no
``mlh_weight``/``mlh_max_effect`` parameters and nothing in the repo assigned the
attributes its training step reads via ``getattr(self, "mlh_weight", 0.0)`` — the
launcher only wired MLH into the *search*. These tests drive the REAL
``RLTrainer.train_step`` (finding S19-F04, RL items) with a fixed-logit model
that exposes ``forward_with_aux`` and pin:

- the constructor accepts and records the weight (provenance in run_metadata),
- the aux term changes ``total_loss`` by exactly ``mlh_weight * moves_left_loss``,
- all-sentinel batches (buffers predating plies_left) contribute nothing,
- the default stays aux-off (legacy),
- ``legal_mask`` + ``legal_mask_exact`` reach the policy loss (S19-F04 item 3).
"""

from __future__ import annotations

import pytest
import torch

from python.train.train_rl import RLTrainer, moves_left_loss

NUM_PLANES = 119

class _RLAuxModel(torch.nn.Module):
    """RL-side stub: fixed logits + aux head, exactly computable losses."""

    def __init__(self, mlh_pred: float = 0.0) -> None:
        super().__init__()
        self.num_blocks = 1
        self.num_filters = 8
        self.policy_logits = torch.nn.Parameter(torch.zeros(4672))
        self.wdl_logits = torch.nn.Parameter(torch.tensor([1.0, 0.0, -1.0]))
        self.mlh_head = torch.nn.Parameter(torch.tensor([mlh_pred]))

    def forward(self, planes: torch.Tensor):
        n = planes.shape[0]
        return (
            self.policy_logits.unsqueeze(0).expand(n, -1),
            self.wdl_logits.unsqueeze(0).expand(n, -1),
        )

    def forward_with_aux(self, planes: torch.Tensor):
        n = planes.shape[0]
        return (
            self.policy_logits.unsqueeze(0).expand(n, -1),
            self.wdl_logits.unsqueeze(0).expand(n, -1),
            self.mlh_head.unsqueeze(0).expand(n, 1),
        )


def _rl_batch(plies_left, n=4):
    visits = torch.zeros(n, 4672)
    for i in range(n):
        visits[i, 10 + i] = 3.0  # full-search rows with a legal-action subset
    return {
        "planes": torch.randn(n, NUM_PLANES, 8, 8),
        "visits": visits,
        "outcomes": torch.zeros(n, dtype=torch.long),  # class targets: all masked (255? no: 0)
        "is_full_search": torch.ones(n, dtype=torch.bool),
        "plies_left": torch.as_tensor(plies_left, dtype=torch.float32),
    }


def _make_rl_trainer(tmp_path, name, mlh_weight, mlh_max_effect=0.02, base_lr=0.0):
    from python.selfplay.replay_buffer import ReplayBuffer

    buf = ReplayBuffer(buffer_dir=tmp_path / f"buf_{name}", capacity=64, create_new=True)
    return RLTrainer(
        model=_RLAuxModel(mlh_pred=0.0),
        replay_buffer=buf,
        device="cpu",
        batch_size=4,
        base_lr=base_lr,  # lr=0 keeps weights stable for exact arithmetic
        checkpoint_dir=tmp_path / f"ckpt_{name}",
        sync_weights_path=tmp_path / f"sync_{name}.pt",
        mlh_weight=mlh_weight,
        mlh_max_effect=mlh_max_effect,
    )


def test_rl_trainer_accepts_mlh_weight_and_wires_the_aux_branch(tmp_path):
    """S09-F02: RLTrainer must expose mlh_weight/mlh_max_effect and use them.

    Before the fix this constructor raised ``TypeError: unexpected keyword
    argument 'mlh_weight'`` and the aux branch was dead code.
    """
    trainer = _make_rl_trainer(tmp_path, "wired", mlh_weight=0.25, mlh_max_effect=0.02)
    assert trainer.mlh_weight == pytest.approx(0.25)
    assert trainer.mlh_max_effect == pytest.approx(0.02)
    # Provenance: the resolved weight is recorded in the run ledger config.
    assert trainer.run_metadata["config"]["mlh_weight"] == pytest.approx(0.25)

    batch = _rl_batch([4.0, 3.0, -1.0, 0.0])
    metrics = trainer.train_step(batch_dict=batch)
    assert metrics["total_loss"] > 0
    assert not metrics.get("skipped_nonfinite", False)


def test_rl_trainer_mlh_weight_changes_total_loss_by_expected_amount(tmp_path):
    """Differential: total(with mlh) - total(without) == w * moves_left_loss."""
    torch.manual_seed(7)
    batch = _rl_batch([4.0, 3.0, -1.0, 0.0])

    off = _make_rl_trainer(tmp_path, "off", mlh_weight=0.0)
    metrics_off = off.train_step(batch_dict=batch)

    on = _make_rl_trainer(tmp_path, "on", mlh_weight=0.5, mlh_max_effect=0.02)
    metrics_on = on.train_step(batch_dict=batch)

    # Same fixed logits on both sides => policy/WDL terms are identical; the
    # difference is exactly the weighted aux term over the finite rows.
    pred = on.model.mlh_head.detach().expand(4, 1)
    expected = moves_left_loss(pred, batch["plies_left"], max_effect=0.02)
    assert expected is not None and float(expected) > 0.0
    assert metrics_on["total_loss"] == pytest.approx(
        metrics_off["total_loss"] + 0.5 * float(expected), rel=1e-4
    )


def test_rl_trainer_mlh_all_sentinel_batch_contributes_nothing(tmp_path):
    """A buffer predating plies_left (all -1) must train exactly as before."""
    torch.manual_seed(7)
    batch = _rl_batch([-1.0, -1.0, -1.0, -1.0])

    off = _make_rl_trainer(tmp_path, "s_off", mlh_weight=0.0)
    metrics_off = off.train_step(batch_dict=batch)

    on = _make_rl_trainer(tmp_path, "s_on", mlh_weight=0.5)
    metrics_on = on.train_step(batch_dict=batch)
    assert metrics_on["total_loss"] == pytest.approx(metrics_off["total_loss"], rel=1e-5)


def test_rl_trainer_default_mlh_weight_is_off(tmp_path):
    """Default construction keeps the legacy behavior (aux branch inert)."""
    from python.selfplay.replay_buffer import ReplayBuffer

    buf = ReplayBuffer(buffer_dir=tmp_path / "buf_def", capacity=64, create_new=True)
    trainer = RLTrainer(
        model=_RLAuxModel(),
        replay_buffer=buf,
        device="cpu",
        batch_size=4,
        checkpoint_dir=tmp_path / "ckpt_def",
        sync_weights_path=tmp_path / "sync_def.pt",
    )
    assert trainer.mlh_weight == 0.0
    batch = _rl_batch([4.0, 3.0, 2.0, 1.0])
    metrics = trainer.train_step(batch_dict=batch)
    assert metrics["total_loss"] > 0


def test_rl_trainer_exact_legal_mask_zero_mass_on_illegal(tmp_path):
    """S19-F04 item 3: legal_mask + legal_mask_exact reach the RL policy loss.

    With an exact mask, the trained-row policy loss must equal the value
    implied by ``exact_masked_log_softmax`` over the legal subset — illegal
    actions carry zero mass even when their logits are the largest.
    """
    from python.train.train_rl import exact_masked_log_softmax

    torch.manual_seed(3)
    from python.selfplay.replay_buffer import ReplayBuffer

    buf = ReplayBuffer(buffer_dir=tmp_path / "buf_mask", capacity=64, create_new=True)
    model = _RLAuxModel()
    # Make an ILLEGAL action the argmax: it must get zero mass on exact rows.
    with torch.no_grad():
        model.policy_logits[5] = 4.0
    trainer = RLTrainer(
        model=model,
        replay_buffer=buf,
        device="cpu",
        batch_size=2,
        base_lr=0.0,  # no weight update: logits stay exactly as constructed
        policy_target_temp=1.0,  # raw visit targets: exactly reproducible
        normalize_policy_by_batch=True,
        checkpoint_dir=tmp_path / "ckpt_mask",
        sync_weights_path=tmp_path / "sync_mask.pt",
    )

    n = 2
    visits = torch.zeros(n, 4672)
    legal_mask = torch.zeros(n, 4672, dtype=torch.bool)
    for i in range(n):
        visits[i, 10] = 4.0
        visits[i, 20] = 1.0
        legal_mask[i, 10] = True
        legal_mask[i, 20] = True
    batch = {
        "planes": torch.randn(n, NUM_PLANES, 8, 8),
        "visits": visits,
        "outcomes": torch.zeros(n, dtype=torch.long),
        "is_full_search": torch.ones(n, dtype=torch.bool),
        "legal_mask": legal_mask,
        "legal_mask_exact": torch.ones(n, dtype=torch.bool),
    }
    metrics = trainer.train_step(batch_dict=batch)

    log_probs = exact_masked_log_softmax(
        model.policy_logits.detach().unsqueeze(0).expand(n, -1).float(),
        legal_mask,
        batch["legal_mask_exact"],
    )
    # tau=1.0 keeps the historical RAW visit target (audit RL-29): no
    # normalization, only the batch-size denominator from
    # normalize_policy_by_batch.
    target = visits
    expected = -(target * log_probs).sum() / n
    assert metrics["policy_loss"] == pytest.approx(float(expected), rel=1e-4)
