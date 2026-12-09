"""Regression tests for WP5 medium findings (S03, S04, S08, S09)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


# ---------------------------------------------------------------------------
# S03-F05: --print-resolved and top-level exception handler must not write
# Rich UI / ANSI decor to stdout when running in PROTOCOL mode (uci).
# ---------------------------------------------------------------------------


def test_s03_f05_uci_print_resolved_does_not_pollute_stdout(monkeypatch, capsys):
    from python.cli import main as cli_main
    from python.cli import commands_uci
    from python.cli.output_context import OutputMode, set_output_mode

    monkeypatch.setattr(commands_uci, "run_uci", lambda args: 0)
    try:
        rc = cli_main.main(["--print-resolved", "uci"])
    finally:
        set_output_mode(OutputMode.PLAIN)

    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out == "", f"Unexpected stdout in PROTOCOL mode: {captured.out!r}"


def test_s03_f05_uci_exception_writes_to_stderr_not_stdout(monkeypatch, capsys):
    from python.cli import main as cli_main
    from python.cli import commands_uci
    from python.cli.output_context import OutputMode, set_output_mode

    def _boom(args):
        raise RuntimeError("boom-uci")

    monkeypatch.setattr(commands_uci, "run_uci", _boom)
    try:
        rc = cli_main.main(["uci"])
    finally:
        set_output_mode(OutputMode.PLAIN)

    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == "", f"Unexpected stdout on UCI error: {captured.out!r}"
    assert "boom-uci" in captured.err


# ---------------------------------------------------------------------------
# S03-F07: load_config_file must validate that data['settings'] is a dict
# and warn + return {} when it is not.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_settings", [[1, 2], "not-a-dict", 42, None])
def test_s03_f07_load_config_file_non_dict_settings_non_fatal(tmp_path: Path, capsys, bad_settings):
    from python.cli.config import get_config_option, load_config_file

    cfg = tmp_path / "bad_settings.json"
    cfg.write_text(json.dumps({"settings": bad_settings}), encoding="utf-8")

    loaded = load_config_file(cfg)
    assert loaded == {}
    err = capsys.readouterr().err
    assert "settings" in err.lower()

    # Downstream get_config_option must not crash with AttributeError
    val = get_config_option("mcts.simulations", config_path=cfg)
    assert val is not None
