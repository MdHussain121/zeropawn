"""WP2 remediation (audit 2026-12-06), S04-F01: the --mlh-weight dest collision.

The main ``train`` parser's ``--mlh-weight`` is the RL PUCT-selection weight
(ADP-12) but shares its dest with the supervised MLH-aux-loss kwarg (ADP-13).
With the old ``default=0.0``, ``train --mode supervised`` forwarded an explicit
0.0 disable to ``train_supervised`` — silently differing from the equivalent
``zeropawn supervised`` invocation (module default 1.0), contradicting the
ADP-13 "normal, default-on parameter" contract. The shared dest now defaults to
None ("module default") and the RL path resolves its own 0.0 off-default at
dispatch time; the supervised parameter table surfaces the resolved weight.
"""

from __future__ import annotations

import argparse
import json

import pytest


def _train_parser() -> argparse.ArgumentParser:
    from python.cli.commands_train import register_parser

    parser = argparse.ArgumentParser(prog="zeropawn")
    subs = parser.add_subparsers(dest="command")
    register_parser(subs)
    return parser


def json_min_metadata(n: int) -> str:
    return json.dumps(
        {
            "num_samples": n,
            "schema_version": "3.0",
            "planes_shape": [119, 8, 8],
        }
    )


def test_train_mode_supervised_mlh_weight_default_is_module_default():
    """`train --mode supervised` must forward "module default" (None), not 0.0.

    Before the fix the main parser's --mlh-weight default was 0.0 (the RL
    selection semantics), so the supervised dispatch disabled the ADP-13 aux
    loss that `zeropawn supervised` enables by default.
    """
    parser = _train_parser()
    args = parser.parse_args(["train", "--mode", "supervised"])
    assert args.mlh_weight is None, (
        "train --mode supervised must leave mlh_weight at the module default "
        "(None), not the RL 0.0 off-default"
    )
    # An explicit value still lands on the shared dest.
    args = parser.parse_args(["train", "--mode", "supervised", "--mlh-weight", "0.3"])
    assert args.mlh_weight == pytest.approx(0.3)

    # The dedicated supervised subcommand is unchanged.
    args = parser.parse_args(["supervised"])
    assert args.mlh_weight is None
    args = parser.parse_args(["supervised", "--mlh-weight", "0.3"])
    assert args.mlh_weight == pytest.approx(0.3)


def test_train_rl_mode_resolves_mlh_weight_off_default():
    """The RL path resolves the shared dest to its historical 0.0 off-default."""
    from python.cli.commands_train import _resolve_rl_mlh_weight

    parser = _train_parser()
    assert _resolve_rl_mlh_weight(parser.parse_args(["train"])) == 0.0
    assert (
        _resolve_rl_mlh_weight(parser.parse_args(["train", "--mlh-weight", "0.4"]))
        == pytest.approx(0.4)
    )
    # The supervised dispatch short-circuits before this resolver, and the
    # supervised parse must resolve to "module default", never 0.0.
    args = parser.parse_args(["train", "--mode", "supervised"])
    assert args.mlh_weight is None


def test_run_supervised_training_forwards_mlh_and_loss_kwargs(tmp_path, monkeypatch):
    """The exact wiring function: run_supervised_training -> train_supervised.

    The parsed --mlh-weight/--mlh-max-effect and the four loss/device flags must
    reach the trainer call (captured through a stub at the trainer boundary).
    The trainer-side honoring of device/policy_target_temp/label_smoothing/
    value_loss_weight is proven by the real-run tests in test_wp2_mlh_trainer.py.
    """
    import python.train.train_supervised as sup_module
    from python.cli.commands_train import run_supervised_training
    from python.cli.main import build_parser

    tr = tmp_path / "train"
    va = tmp_path / "val"
    tr.mkdir()
    va.mkdir()
    # Minimal metadata so the command-layer sample counting finds rows.
    for d, n in ((tr, 8), (va, 4)):
        (d / "metadata.json").write_text(json_min_metadata(n), encoding="utf-8")

    captured = {}

    def _recorder(**kwargs):
        captured.update(kwargs)
        return {"total_loss": 0.5, "top1": 1.0, "top3": 1.0}

    monkeypatch.setattr(sup_module, "train_supervised", _recorder)

    parser = build_parser()
    args = parser.parse_args(
        [
            "train",
            "--mode",
            "supervised",
            "--train-dir",
            str(tr),
            "--val-dir",
            str(va),
            "--checkpoint-dir",
            str(tmp_path / "ckpts"),
            "--log-dir",
            str(tmp_path / "runs"),
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--policy-target-temp",
            "0.7",
            "--label-smoothing",
            "0.1",
            "--value-loss-weight",
            "0.6",
        ]
    )
    rc = run_supervised_training(args)
    assert rc == 0, "supervised command layer failed before reaching the trainer"
    # S04-F01: no --mlh-weight given => "module default" must be forwarded
    # (None), NOT the RL 0.0 off-default.
    assert captured.get("mlh_weight", "missing") is None
    assert captured.get("mlh_max_effect", "missing") is None
    # S04-F02: the loss/device flags must be forwarded.
    assert captured.get("device") == "cpu"
    assert captured.get("policy_target_temp") == pytest.approx(0.7)
    assert captured.get("label_smoothing") == pytest.approx(0.1)
    assert captured.get("value_loss_weight") == pytest.approx(0.6)

    # An explicit --mlh-weight is forwarded verbatim (via the dedicated
    # `supervised` subcommand, which carries the ADP-13 flag pair).
    captured.clear()
    args = parser.parse_args(
        [
            "supervised",
            "--train-dir",
            str(tr),
            "--val-dir",
            str(va),
            "--checkpoint-dir",
            str(tmp_path / "ckpts2"),
            "--log-dir",
            str(tmp_path / "runs2"),
            "--epochs",
            "1",
            "--mlh-weight",
            "0.3",
            "--mlh-max-effect",
            "0.02",
        ]
    )
    rc = run_supervised_training(args)
    assert rc == 0
    assert captured.get("mlh_weight") == pytest.approx(0.3)
    assert captured.get("mlh_max_effect") == pytest.approx(0.02)
