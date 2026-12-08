"""Second-batch High sweep: interactive --config threading (ZC-031)."""

from __future__ import annotations

import pytest


def test_zc031_global_config_is_prepended_to_interactive_argv():
    from python.cli.main import with_global_config

    assert with_global_config(["match", "run"], "cfg.json") == [
        "--config",
        "cfg.json",
        "match",
        "run",
    ]
    assert with_global_config(["match", "run"], None) == ["match", "run"]
    # Never duplicate an already-present flag.
    assert with_global_config(["--config", "x.json", "status"], "y.json") == [
        "--config",
        "x.json",
        "status",
    ]


def test_zc031_wizard_resolution_honours_config_path(monkeypatch):
    import python.cli.config as cfg
    from python.cli import wizard

    seen = {}

    def fake_resolve(**kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(cfg, "resolve_configuration", fake_resolve)
    wizard.wizard_resolved_config("match", config_path="my.json")
    assert seen["config_path"] == "my.json"
    assert seen["command_name"] == "match"


def test_zc031_interactive_menu_forwards_config_to_wizard(monkeypatch):
    """The menu must hand the captured --config path to the wizard.

    Drives the REAL forwarder (run_operation_selection_flow's wizard leg, which
    reads the module global set by run_interactive_menu) — the old version only
    set the global and never called the menu code (audit S23-F01).
    """
    import python.cli.main as m
    from python.cli.operations import OPERATIONS_CATALOG

    captured = {}

    def fake_wizard(op, initial_model=None, config_path=None):
        captured["op"] = op
        captured["initial_model"] = initial_model
        captured["config_path"] = config_path
        return None

    monkeypatch.setattr(m, "run_configuration_wizard", fake_wizard)
    # Set the menu-entry state exactly as run_interactive_menu(config_path=...)
    # does; monkeypatch restores the module global after the test.
    monkeypatch.setattr(m, "_INTERACTIVE_CONFIG_PATH", "from-menu.json")

    class _StubConsole:
        """Console stand-in: renders nothing, answers one menu prompt with '2'."""

        def clear(self):
            pass

        def print(self, *args, **kwargs):
            pass

        def input(self, *args, **kwargs):
            return "2"  # choose the Wizard leg

    monkeypatch.setattr(m, "console", _StubConsole())
    monkeypatch.setattr(m, "wait_for_enter", lambda *a, **k: None)

    op = next(iter(OPERATIONS_CATALOG.values()))
    m.run_operation_selection_flow(op, active_model=None)

    # The real forwarding behavior: the wizard received the menu's config path.
    assert captured["config_path"] == "from-menu.json", (
        "run_operation_selection_flow must forward _INTERACTIVE_CONFIG_PATH to the wizard"
    )
    assert captured["op"] is op
    assert captured["initial_model"] is None

    # Sanity: the real wizard accepts the keyword the menu passes.
    import inspect

    from python.cli import wizard as wizard_mod

    params = inspect.signature(wizard_mod.run_configuration_wizard).parameters
    assert "config_path" in params


def test_zc051_capped_games_do_not_enter_score_or_denominator():
    from scripts.run_head_to_head import score_excluding_capped

    tally = {"a_wins": 10, "b_wins": 0, "draws": 0, "capped": 90}
    assert score_excluding_capped(tally) == 1.0  # old behaviour: 0.5
    assert score_excluding_capped({"a_wins": 0, "b_wins": 0, "draws": 0, "capped": 5}) == 0.0
    assert score_excluding_capped({"a_wins": 3, "b_wins": 1, "draws": 0, "capped": 2}) == 0.75


def test_zc031_generated_argv_resolves_config_file(tmp_path):
    """End to end at the parser level: a prepended --config reaches args.config."""
    from python.cli.main import build_parser, with_global_config

    cfg = tmp_path / "cfg.json"
    cfg.write_text("{}", encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(with_global_config(["status"], str(cfg)))
    assert args.config == str(cfg)
    with pytest.raises(AttributeError):
        _ = args.nonexistent_sanity_attribute
