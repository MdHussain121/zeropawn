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


# ---------------------------------------------------------------------------
# S04-F04: run_training must fail early via _fail when resolve_stockfish(None)
# returns None, instead of falling back to nonexistent tools/stockfish.exe.
# ---------------------------------------------------------------------------


def test_s04_f04_run_training_fails_when_stockfish_missing(monkeypatch, tmp_path: Path, capsys):
    from python.cli import commands_train
    import scripts.run_phase4_rl as p4

    monkeypatch.setattr(commands_train, "resolve_stockfish", lambda path: None)
    monkeypatch.setattr(
        "python.hardware.detector.detect_hardware",
        lambda: SimpleNamespace(
            device_type="cpu",
            cpu_cores=4,
            ram_gb=8.0,
            gpu_name="none",
            vram_gb=0.0,
        ),
    )
    monkeypatch.setattr(
        "python.hardware.recommender.recommend_configuration",
        lambda *a, **kw: SimpleNamespace(
            train_device="cpu",
            infer_device="cpu",
            batch_size=64,
            concurrent_games=1,
            mcts_simulations=32,
            summary_table=lambda: [],
        ),
    )

    def _should_not_reach_orchestrator(*args, **kwargs):
        raise AssertionError("Phase4Orchestrator must not be constructed when Stockfish is missing")

    monkeypatch.setattr(p4, "Phase4Orchestrator", _should_not_reach_orchestrator)

    args = SimpleNamespace(
        train_subcommand=None,
        supervised=False,
        mode="rl",
        checkpoint=None,
        random_init=True,
        resume=None,
        max_hours=0.1,
        eval_interval_sec=60,
        concurrent_games=1,
        buffer_capacity=10_000,
        device="cpu",
        train_device="cpu",
        infer_device="cpu",
        calibrate=False,
        verify=False,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
        tablebase_path=None,
        tablebase_max_pieces=5,
        max_wait_ms=1.0,
        watchdog_rss_gb=7.5,
        watchdog_free_ram_gb=2.0,
        mlh_weight=0.0,
    )

    rc = commands_train.run_training(args)
    assert rc == 1
    captured = capsys.readouterr()
    combined = (captured.out + "\n" + captured.err).lower()
    assert "stockfish" in combined


# ---------------------------------------------------------------------------
# S04-F08: --max-wait-ms help text must reflect that the flag is live.
# ---------------------------------------------------------------------------


def test_s04_f08_max_wait_ms_help_is_accurate():
    import argparse
    from python.cli import commands_train

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    commands_train.register_parser(sub)
    train_parser = sub.choices["train"]
    action = next(a for a in train_parser._actions if "--max-wait-ms" in a.option_strings)
    help_text = (action.help or "").lower()
    assert "ignored" not in help_text
    assert "no-op" not in help_text
    assert "wait" in help_text


# ---------------------------------------------------------------------------
# S04-F22: run_manual_add must reject empty/whitespace solution without
# IndexError and validate all solution moves sequentially.
# ---------------------------------------------------------------------------


def test_s04_f22_manual_add_rejects_whitespace_solution(tmp_path: Path):
    from python.cli import commands_add_puzzles

    out_csv = tmp_path / "custom_puzzles.csv"
    args = SimpleNamespace(
        fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        opponent_move="e2e4",
        solution="   ",
        rating=1500,
        themes="manual",
        id="test_ws",
        target_file=str(out_csv),
    )
    rc = commands_add_puzzles.run_manual_add(args)
    assert rc == 1
    assert not out_csv.exists()


def test_s04_f22_manual_add_validates_all_solution_moves(tmp_path: Path):
    from python.cli import commands_add_puzzles

    out_csv = tmp_path / "custom_puzzles.csv"
    args = SimpleNamespace(
        fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        opponent_move="e2e4",
        solution="e7e5 a1a8",  # e7e5 is legal, a1a8 is illegal for White
        rating=1500,
        themes="manual",
        id="test_multi",
        target_file=str(out_csv),
    )
    rc = commands_add_puzzles.run_manual_add(args)
    assert rc == 1
    assert not out_csv.exists()

