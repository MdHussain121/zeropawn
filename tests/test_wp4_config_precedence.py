"""WP4 regression tests for the S03 config-precedence family (audit 20261206).

Covers:
* S03-F02 — an invalid preset value must fall back to the *config-file* tier
  (the next lower tier), not to the built-in default.
* S03-F03 — Quick Run token builder must emit a store_true-backed bool flag
  whenever the final value is truthy, regardless of the op-registry default,
  and the op-registry bool defaults must agree with the real parser defaults.
* S03-F04 — op-registry numeric defaults for the audited operations must match
  the real parser defaults ("Quick Run with Defaults" == bare command), and the
  runtime enrichment must single-source every registry default from the parser.
* S03-F06 — the resolved-config display must canonicalize the typed command
  token (``mcts``/``think`` -> ``search``) before filtering rows.
* S03-F08 — Path A (``launch_preset_quick``) must thread the interactive
  menu's global ``--config`` into the preset launch, like every other path.
* S03-F15 — env tier: first *valid* env spelling wins (an invalid canonical
  spelling must not shadow a valid alias spelling); int coercion warns when it
  truncates a fractional value.
* S03-F17 — CLI-tier detection must be scoped to the canonical command's own
  fields: ``puzzles eval --batch-size`` (the policy-eval batch) must not be
  attributed to ``training.batch_size`` nor read as the ``mcts.batch_size``
  CLI value, while ``match run --batch-size`` still is.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pytest
from rich.console import Console

from python.cli.config import (
    CONFIG_REGISTRY,
    resolve_configuration,
)
from python.cli.main import build_parser


# ────────────────────────────── helpers ──────────────────────────────


def _find_subparser(parser: argparse.ArgumentParser, path: list[str]):
    cur = parser
    for tok in path:
        subaction = next(
            (a for a in cur._actions if isinstance(a, argparse._SubParsersAction)), None
        )
        if subaction is None or tok not in subaction.choices:
            return None
        cur = subaction.choices[tok]
    return cur


def _parser_default_for(op_id: str, arg_name: str):
    """Return the real parser default for an operation argument (or None)."""
    from python.cli.operations import OPERATIONS_REGISTRY

    op = next((o for o in OPERATIONS_REGISTRY if o.id == op_id), None)
    if op is None:
        return None
    parser = build_parser()
    parts = [
        p
        for p in op.direct_command.split()
        if p not in ("zeropawn", "chess") and not p.startswith(("-", "<", "["))
    ]
    sub = _find_subparser(parser, parts)
    if sub is None:
        return None
    arg = next((a for a in op.arguments if a.name == arg_name), None)
    if arg is None:
        return None
    action = next((x for x in sub._actions if arg.flag in x.option_strings), None)
    return None if action is None else action.default


def _render(resolved) -> str:
    buf = io.StringIO()
    Console(file=buf, width=250).print(resolved.summary_table())
    return buf.getvalue()


# ════════════════════════════ S03-F02 ════════════════════════════


class TestS03F02PresetFallback:
    def test_invalid_preset_value_falls_back_to_config_file_tier(self, tmp_path):
        cfg = tmp_path / "cfg.json"
        cfg.write_text(json.dumps({"settings": {"training.max_hours": 12}}), encoding="utf-8")
        preset = {"id": "broken", "parameters": {"max_hours": "abc"}}
        resolved = resolve_configuration(
            command_name="train", preset_dict=preset, config_path=cfg
        )
        rec = resolved.get_record("training.max_hours")
        assert rec.source == "config_file"
        assert rec.effective_value == 12

    def test_invalid_preset_extras_value_falls_back_to_config_file_tier(self, tmp_path):
        cfg = tmp_path / "cfg.json"
        cfg.write_text(json.dumps({"settings": {"simulations": 100}}), encoding="utf-8")
        preset = {"id": "broken", "parameters": {"simulations": "abc"}}
        resolved = resolve_configuration(
            command_name="match", preset_dict=preset, config_path=cfg
        )
        rec = resolved.get_record("eval.mcts_sims")
        assert rec.source == "config_file"
        assert rec.effective_value == 100

    def test_invalid_preset_value_without_lower_tier_still_uses_default(self, tmp_path):
        preset = {"id": "broken", "parameters": {"max_hours": "abc"}}
        resolved = resolve_configuration(command_name="train", preset_dict=preset)
        rec = resolved.get_record("training.max_hours")
        assert rec.source == "default"
        assert rec.effective_value == 72.0


# ════════════════════════════ S03-F03 ════════════════════════════


class TestS03F03BoolTokenBuilder:
    def _make_op(self, default):
        from python.cli.operations import OpArgument, OperationDef

        return OperationDef(
            id="probe",
            category_id=1,
            category_name="c",
            name="n",
            description="d",
            direct_command="zeropawn puzzles solve",
            requires_model="none",
            arguments=[OpArgument("human_guess", "--human-guess", "bool", default, "h")],
        )

    def test_truthy_bool_emits_flag_even_when_equal_to_registry_default(self):
        from python.cli.main import build_operation_tokens

        op = self._make_op(True)
        assert "--human-guess" in build_operation_tokens(op, {"human_guess": True})

    def test_falsy_bool_never_emits_store_true_flag(self):
        from python.cli.main import build_operation_tokens

        op = self._make_op(False)
        tokens = build_operation_tokens(op, {"human_guess": False})
        assert "--human-guess" not in tokens

    def test_store_true_backed_registry_bools_match_parser_default(self):
        """A bool op arg backed by a store_true parser flag must agree with the
        parser default, otherwise the menu advertises an inverted run (S03-F03):
        the menu showed True while the run executed the parser's False."""
        from python.cli.operations import OPERATIONS_REGISTRY

        parser = build_parser()
        checked = 0
        for op in OPERATIONS_REGISTRY:
            parts = [
                p
                for p in op.direct_command.split()
                if p not in ("zeropawn", "chess") and not p.startswith(("-", "<", "["))
            ]
            sub = _find_subparser(parser, parts)
            if sub is None:
                continue
            for a in op.arguments:
                if a.type != "bool" or getattr(a, "is_positional", False) or a.required:
                    # required bools are fixed-on action markers (train --verify),
                    # not operator-facing toggles — excluded like in F04's sweep.
                    continue
                action = next((x for x in sub._actions if a.flag in x.option_strings), None)
                if action is None or not isinstance(action, argparse._StoreTrueAction):
                    continue
                assert bool(a.default) == bool(action.default), (
                    f"{op.id}.{a.name} registry default {a.default!r} inverts its "
                    f"store_true parser flag {a.flag} (parser default {action.default!r})"
                )
                checked += 1
        assert checked >= 2  # puzzles_solve.human_guess + models_export.weights_only


# ════════════════════════════ S03-F04 ════════════════════════════


class TestS03F04RegistryDefaultsMatchParser:
    @pytest.mark.parametrize(
        ("op_id", "arg_name"),
        [
            ("train_rl", "concurrent_games"),
            ("train_rl", "batch_size"),
            ("match_run", "workers"),
            ("puzzles_eval", "mcts_puzzles"),
        ],
    )
    def test_audited_numeric_defaults_match_parser(self, op_id, arg_name):
        from python.cli.operations import OPERATIONS_REGISTRY

        op = next((o for o in OPERATIONS_REGISTRY if o.id == op_id), None)
        assert op is not None, f"operation {op_id} missing from static registry"
        arg = next((a for a in op.arguments if a.name == arg_name), None)
        assert arg is not None
        parser_default = _parser_default_for(op_id, arg_name)
        assert parser_default is not None
        assert arg.default == parser_default, (
            f"{op_id}.{arg_name}: registry default {arg.default!r} != parser default "
            f"{parser_default!r} — Quick Run with Defaults diverges from the bare command"
        )

    def test_enrichment_single_sources_defaults_from_parser(self):
        """After runtime enrichment, every non-positional, non-required registry
        argument with a parser counterpart carries the parser's own default."""
        from python.cli.operations import OPERATIONS_REGISTRY, enrich_operations_registry_from_parser

        enrich_operations_registry_from_parser()
        parser = build_parser()
        checked = 0
        for op in OPERATIONS_REGISTRY:
            parts = [
                p
                for p in op.direct_command.split()
                if p not in ("zeropawn", "chess") and not p.startswith(("-", "<", "["))
            ]
            sub = _find_subparser(parser, parts)
            if sub is None:
                continue
            for a in op.arguments:
                if getattr(a, "is_positional", False) or a.required:
                    continue
                action = next((x for x in sub._actions if a.flag in x.option_strings), None)
                if action is None:
                    continue
                assert a.default == action.default, (
                    f"{op.id}.{a.name}: enriched default {a.default!r} != parser default "
                    f"{action.default!r}"
                )
                checked += 1
        assert checked > 50  # the sweep must actually cover the registry


# ════════════════════════════ S03-F06 ════════════════════════════


class TestS03F06CanonicalCommandDisplay:
    def test_resolve_configuration_canonicalizes_alias_command(self):
        resolved = resolve_configuration(command_name="mcts", parser=build_parser())
        assert resolved.command_name.split()[0] == "search"

    def test_summary_table_shows_search_rows_for_think_alias(self):
        search_only = [
            cf
            for cf in CONFIG_REGISTRY.values()
            if "search" in cf.applicable_workflows
            and "mcts" not in cf.applicable_workflows
            and "think" not in cf.applicable_workflows
        ]
        assert search_only, "expected search-listed fields to pin the display"
        resolved = resolve_configuration(command_name="think", parser=build_parser())
        rendered = _render(resolved)
        for cf in search_only:
            assert cf.alias in rendered, (
                f"search field '{cf.alias}' hidden from the resolved-config table "
                f"when invoked via the 'think' alias"
            )


# ════════════════════════════ S03-F08 ════════════════════════════


class TestS03F08PresetQuickConfigThreading:
    def test_launch_preset_quick_honours_interactive_global_config(
        self, monkeypatch, tmp_path
    ):
        import python.cli.main as main_mod

        cfg = tmp_path / "opcfg.json"
        cfg.write_text(json.dumps({"settings": {"training.max_hours": 7}}), encoding="utf-8")
        monkeypatch.setattr(main_mod, "_INTERACTIVE_CONFIG_PATH", str(cfg))

        real_parser = build_parser()
        train_sub = _find_subparser(real_parser, ["train"])
        assert train_sub is not None
        captured: dict = {}

        def fake_run(args):
            captured["max_hours"] = getattr(args, "max_hours", None)
            captured["config"] = getattr(args, "config", None)
            return 0

        train_sub.set_defaults(func=fake_run)
        monkeypatch.setattr(main_mod, "build_parser", lambda: real_parser)

        rc = main_mod.launch_preset_quick("quick-smoke")
        assert rc == 0
        assert captured["config"] == str(cfg)
        assert captured["max_hours"] == 7


# ════════════════════════════ S03-F15 ════════════════════════════


class TestS03F15EnvTierSemantics:
    def test_invalid_canonical_env_spelling_does_not_shadow_valid_alias(
        self, monkeypatch
    ):
        monkeypatch.setenv("ZEROPAWN_TRAINING_MAX_HOURS", "abc")
        monkeypatch.setenv("ZEROPAWN_MAX_HOURS", "9")
        resolved = resolve_configuration(command_name="train")
        rec = resolved.get_record("training.max_hours")
        assert rec.source == "env"
        assert rec.effective_value == 9.0

    def test_int_coercion_warns_on_fractional_truncation(self, tmp_path, capsys):
        cfg = tmp_path / "cfg.json"
        cfg.write_text(json.dumps({"settings": {"eval.limit": 3.7}}), encoding="utf-8")
        resolved = resolve_configuration(command_name="puzzles", config_path=cfg)
        rec = resolved.get_record("eval.limit")
        assert rec.effective_value == 3  # truncation still applies (documented int field)
        err = capsys.readouterr().err
        assert "3.7" in err and "truncat" in err.lower(), (
            f"expected a truncation warning on stderr, got: {err!r}"
        )


# ════════════════════════════ S03-F17 ════════════════════════════


class TestS03F17CliTierScoping:
    def _resolve(self, argv):
        parser = build_parser()
        args = parser.parse_args(list(argv))
        return resolve_configuration(
            command_name=getattr(args, "command", "") or argv[0],
            cli_args=args,
            config_path=Path("unused.json"),
            raw_argv=list(argv),
            parser=parser,
        )

    def test_puzzles_policy_batch_is_not_attributed_to_training_or_mcts_tiers(self):
        resolved = self._resolve(["puzzles", "eval", "--batch-size", "32"])
        assert resolved.get_record("training.batch_size").source != "cli"
        mrec = resolved.get_record("mcts.batch_size")
        assert mrec.source != "cli", (
            "mcts.batch_size must not claim puzzles' policy-eval batch as a CLI override"
        )

    def test_match_batch_size_still_marks_mcts_batch_cli(self):
        resolved = self._resolve(["match", "run", "--batch-size", "32"])
        mrec = resolved.get_record("mcts.batch_size")
        assert mrec.source == "cli"
        assert str(mrec.effective_value) == "32"

    def test_train_batch_size_flag_still_marks_training_batch_cli(self):
        resolved = self._resolve(["train", "--batch-size", "64"])
        assert resolved.get_record("training.batch_size").source == "cli"
