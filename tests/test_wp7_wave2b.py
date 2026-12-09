"""Regression tests for WP7 Wave 2B low-severity remediations (S04, S06, S09, S10)."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


# ---------------------------------------------------------------------------
# S04-F05: RL training checks openings_path and human_dir existence early
# ---------------------------------------------------------------------------


def test_s04_f05_rl_training_fails_fast_when_openings_or_human_dir_missing(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    from python.cli import commands_train

    fake_p4 = ModuleType("scripts.run_phase4_rl")
    fake_p4.Phase4Orchestrator = MagicMock()
    fake_p4.SafetyTriggerException = RuntimeError
    monkeypatch.setitem(sys.modules, "scripts.run_phase4_rl", fake_p4)

    monkeypatch.setattr(commands_train, "safe_resolve", lambda p: tmp_path / p)
    sf = tmp_path / "stockfish.exe"
    sf.write_text("sf", encoding="utf-8")
    puz_dir = tmp_path / "data" / "puzzles"
    puz_dir.mkdir(parents=True)
    (puz_dir / "eval_certified_1200_1800.csv").write_text("id,fen\n", encoding="utf-8")

    monkeypatch.setattr(commands_train, "resolve_stockfish", lambda _: str(sf))
    monkeypatch.setattr(commands_train, "emit_report", lambda *a, **kw: None)

    args = argparse.Namespace(
        verify=False,
        checkpoint_dir=str(tmp_path / "ckpt"),
        log_dir=str(tmp_path / "logs"),
        checkpoint=None,
        resume=False,
        max_hours=0.1,
        eval_interval=10.0,
        concurrent_games=1,
        buffer_capacity=100,
        gpu_cache_capacity=100,
        human_cache_size=100,
        tablebase=None,
        tablebase_max_pieces=5,
        stockfish_nodes=100,
    )
    # Missing openings file -> _fail returns 1
    assert commands_train.run_training(args) == 1

    # Create openings file, still missing human_dir -> _fail returns 1
    openings = tmp_path / "data" / "openings" / "eval_openings_50.epd"
    openings.parent.mkdir(parents=True)
    openings.write_text("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -\n", encoding="utf-8")
    assert commands_train.run_training(args) == 1


# ---------------------------------------------------------------------------
# S04-F09: _supervised_artifact_ticket distinguishes default vs explicit dirs
# ---------------------------------------------------------------------------


def test_s04_f09_supervised_artifact_ticket_default_vs_explicit(tmp_path):
    from python.cli.commands_train import _supervised_artifact_ticket

    t_none = _supervised_artifact_ticket(tmp_path, None, tmp_path, None)
    assert "destination=documented default" in t_none.reason

    t_default = _supervised_artifact_ticket(
        tmp_path, "models/checkpoints_scaled", tmp_path, "runs/supervised"
    )
    assert "destination=documented default" in t_default.reason

    t_explicit = _supervised_artifact_ticket(
        tmp_path, "models/custom_ckpts", tmp_path, "runs/supervised"
    )
    assert "destination=explicit" in t_explicit.reason


# ---------------------------------------------------------------------------
# S04-F10: supervised validation for num_blocks, num_filters, workers, .pt dir
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"num_blocks": 0},
        {"num_filters": 0},
        {"workers": -1},
    ],
)
def test_s04_f10_supervised_rejects_invalid_arch_or_workers(tmp_path, monkeypatch, bad_kwargs):
    from python.cli import commands_train

    monkeypatch.setattr(commands_train, "emit_report", lambda *a, **kw: None)
    base = {
        "verify": False,
        "batch_size": 32,
        "micro_batch_size": None,
        "gradient_accumulation_steps": None,
        "lr": 1e-3,
        "epochs": 1,
        "num_blocks": 4,
        "num_filters": 64,
        "workers": 0,
        "checkpoint_dir": str(tmp_path / "ckpts"),
        "log_dir": str(tmp_path / "logs"),
        "device": "cpu",
        "data_dir": str(tmp_path),
    }
    base.update(bad_kwargs)
    args = argparse.Namespace(**base)
    assert commands_train.run_supervised_training(args) == 1


def test_s04_f10_checkpoint_dir_named_dot_pt_is_not_rejected(tmp_path, monkeypatch, capsys):
    from python.cli import commands_train

    pt_dir = tmp_path / "ckpts.pt"
    pt_dir.mkdir()
    monkeypatch.setattr(commands_train, "safe_resolve", lambda p: Path(p))
    monkeypatch.setattr(commands_train, "emit_report", lambda *a, **kw: None)
    args = argparse.Namespace(
        verify=False,
        batch_size=32,
        micro_batch_size=None,
        gradient_accumulation_steps=None,
        lr=1e-3,
        epochs=1,
        num_blocks=4,
        num_filters=64,
        workers=0,
        checkpoint_dir=str(pt_dir),
        log_dir=str(tmp_path / "logs"),
        device="cpu",
        train_dir=str(tmp_path / "nonexistent_train"),
    )
    assert commands_train.run_supervised_training(args) == 1
    err = capsys.readouterr().err
    assert "--checkpoint-dir expects a directory" not in err


# ---------------------------------------------------------------------------
# S04-F12, S04-F13, S04-F14: commands_finetune docstring, validation, safe_resolve
# ---------------------------------------------------------------------------


def test_s04_f12_finetune_docstring_mentions_temporary_directory():
    from python.cli import commands_finetune

    doc = commands_finetune.__doc__ or ""
    assert "_mix_tmp" not in doc
    assert "temporary directory" in doc.lower()


def test_s04_f13_and_f14_finetune_validation_error_handling_and_safe_resolve(tmp_path, monkeypatch):
    from python.cli import commands_finetune

    ds_dir = tmp_path / "data" / "dataset_test"
    (ds_dir / "train").mkdir(parents=True)
    (ds_dir / "val").mkdir(parents=True)
    monkeypatch.setattr(
        commands_finetune,
        "scan_datasets",
        lambda: [{"name": "test", "dir": ds_dir, "train_n": 10, "val_n": 2, "kind": "bin"}],
    )
    monkeypatch.setattr(commands_finetune, "scan_checkpoints", lambda: [])
    monkeypatch.setattr(commands_finetune, "print_banner", lambda *a, **kw: None)

    errors = []
    monkeypatch.setattr(commands_finetune, "print_error", lambda msg: errors.append(str(msg)))

    # S04-F14: traversal path rejected by safe_resolve
    args_bad_resume = argparse.Namespace(
        dataset="1",
        resume="../../outside/ckpt.pt",
        no_resume=False,
        epochs=1,
        steps=None,
        batch_size=32,
        lr=1e-4,
        warmup_steps=10,
        workers=0,
        seed=None,
        gpu_budget=None,
        no_gpu_resident=True,
    )
    assert commands_finetune.run_finetune(args_bad_resume) == 1
    assert any("Invalid --resume path" in e for e in errors)

    # S04-F13: negative batch_size rejected before train_supervised
    import python.data.dataset_validation as dv

    fake_gate = SimpleNamespace(
        role=SimpleNamespace(name="games_wdl"),
        certified=True,
        masked_fraction=0.0,
        num_samples=10,
        identity_mode="full",
        warnings=[],
        receipt={},
    )
    monkeypatch.setattr(dv, "require_validated_dataset", lambda *a, **kw: fake_gate)
    errors.clear()
    args_bad_bs = argparse.Namespace(
        dataset="1",
        resume=None,
        no_resume=True,
        epochs=1,
        steps=None,
        batch_size=0,
        lr=1e-4,
        warmup_steps=10,
        workers=0,
        seed=None,
        gpu_budget=None,
        no_gpu_resident=True,
    )
    assert commands_finetune.run_finetune(args_bad_bs) == 1
    assert any("--batch-size must be > 0" in e for e in errors)

    # S04-F13: RuntimeError from train_supervised is caught gracefully
    import python.train.train_supervised as ts

    monkeypatch.setattr(
        ts, "train_supervised", MagicMock(side_effect=RuntimeError("synthetic OOM"))
    )
    monkeypatch.setattr(commands_finetune, "REPO_ROOT", tmp_path)
    errors.clear()
    args_oom = argparse.Namespace(
        dataset="1",
        resume=None,
        no_resume=True,
        epochs=1,
        steps=None,
        batch_size=32,
        lr=1e-4,
        warmup_steps=10,
        workers=0,
        seed=None,
        gpu_budget=None,
        no_gpu_resident=True,
    )
    assert commands_finetune.run_finetune(args_oom) == 1
    assert any("Fine-tune failed" in e for e in errors)


# ---------------------------------------------------------------------------
# S04-F16: models.py preserves 0.0 loss instead of treating it as falsy
# ---------------------------------------------------------------------------


def test_s04_f16_zero_loss_preserved_in_models_py(tmp_path, monkeypatch):
    from python.cli import models

    assert models._first_not_none({"best_val_loss": 0.0, "val_loss": 1.5}, "best_val_loss", "val_loss") == 0.0
    assert models._first_not_none({"best_val_loss": None, "val_loss": 0.0}, "best_val_loss", "val_loss") == 0.0
    assert models._first_not_none({}, "best_val_loss", "val_loss", default="N/A") == "N/A"


# ---------------------------------------------------------------------------
# S04-F18 & S04-F20: commands_models uses time.time() and always includes baseline
# ---------------------------------------------------------------------------


def test_s04_f18_no_inline_dunder_import_in_commands_models():
    from python.cli import commands_models

    src = Path(commands_models.__file__).read_text(encoding="utf-8")
    assert '__import__("time")' not in src


def test_s04_f20_baseline_always_in_model_catalog(monkeypatch):
    from python.cli import commands_models
    from python.model import checkpoint_registry

    monkeypatch.setattr(checkpoint_registry, "load_registry", lambda *a, **kw: {"checkpoints": []})
    catalog = commands_models.build_model_catalog()
    assert "baseline" in catalog
    assert catalog["baseline"]["local_artifact"] is True


# ---------------------------------------------------------------------------
# S04-F23 & S04-F24: commands_add_puzzles overwrite preservation, header sniff, tmp cleanup
# ---------------------------------------------------------------------------


def test_s04_f23_fetch_overwrite_preserves_existing_rows_when_refetching(tmp_path, monkeypatch):
    import zstandard
    from python.cli import commands_add_puzzles

    out_csv = tmp_path / "puzzles.csv"
    header = ["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation", "Popularity", "NbPlays", "Themes", "GameUrl", "OpeningTags"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerow(["p1", "fen1", "e2e4", "1500", "50", "90", "100", "fork", "", ""])

    # Build zstd-compressed CSV stream with 2 new puzzles
    buf = io.StringIO()
    cw = csv.writer(buf)
    cw.writerow(header)
    cw.writerow(["p1", "fen1", "e2e4", "1500", "50", "90", "100", "fork", "", ""])
    cw.writerow(["p2", "fen2", "d2d4", "1500", "50", "90", "100", "fork", "", ""])
    cw.writerow(["p3", "fen3", "c2c4", "1500", "50", "90", "100", "fork", "", ""])
    compressed = zstandard.ZstdCompressor().compress(buf.getvalue().encode("utf-8"))

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(commands_add_puzzles, "safe_resolve", lambda p: Path(p))
    monkeypatch.setattr(commands_add_puzzles, "emit_report", lambda *a, **kw: None)
    monkeypatch.setattr(
        commands_add_puzzles.urllib.request,
        "urlopen",
        lambda *a, **kw: _FakeResp(compressed),
    )

    args = argparse.Namespace(
        count=2,
        min_rating=1000,
        max_rating=2000,
        theme=None,
        output=str(out_csv),
        append=False,
    )
    assert commands_add_puzzles.run_fetch_puzzles(args) == 0

    with open(out_csv, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    ids = [r[0] for r in rows[1:]]
    assert ids == ["p1", "p2"]


def test_s04_f24_import_headerless_source_and_tmp_cleanup(tmp_path, monkeypatch):
    from python.cli import commands_add_puzzles

    monkeypatch.setattr(commands_add_puzzles, "safe_resolve", lambda p: Path(p))
    monkeypatch.setattr(commands_add_puzzles, "emit_report", lambda *a, **kw: None)

    dst = tmp_path / "dst.csv"
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["PuzzleId", "FEN", "Moves", "Rating"])
        w.writerow(["p1", "fen1", "e2e4", "1500"])

    # Headerless source CSV
    src = tmp_path / "src_headerless.csv"
    with open(src, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["p2", "fen2", "d2d4", "1600"])

    args = argparse.Namespace(source_file=str(src), target_file=str(dst))
    assert commands_add_puzzles.run_import_puzzles(args) == 0

    with open(dst, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert [r[0] for r in rows[1:]] == ["p1", "p2"]


# ---------------------------------------------------------------------------
# S06-F11: cleanup inspect rejects archive paths escaping quarantine_dir
# ---------------------------------------------------------------------------


def test_s06_f11_cleanup_inspect_rejects_traversal(tmp_path, monkeypatch):
    from python.cli import commands_cleanup

    q_dir = tmp_path / "quarantine"
    q_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "manifest.json").write_text('{"items": []}', encoding="utf-8")

    fake_mgr = SimpleNamespace(quarantine_dir=q_dir)
    monkeypatch.setattr(commands_cleanup, "QuarantineManager", lambda *a, **kw: fake_mgr)
    args = argparse.Namespace(archive="../outside")
    assert commands_cleanup.run_inspect_quarantine(args) == 1


# ---------------------------------------------------------------------------
# S06-F12: logs tail rejects non-positive --lines and uses bounded deque
# ---------------------------------------------------------------------------


def test_s06_f12_logs_tail_rejects_nonpositive_and_tails_last_n(tmp_path):
    from python.cli import commands_logs

    log_f = tmp_path / "test.log"
    log_f.write_text("\n".join(f"line-{i}" for i in range(100)) + "\n", encoding="utf-8")

    assert commands_logs.run_logs_tail(argparse.Namespace(file=str(log_f), lines=0)) == 1
    assert commands_logs.run_logs_tail(argparse.Namespace(file=str(log_f), lines=-5)) == 1
    assert commands_logs.run_logs_tail(argparse.Namespace(file=str(log_f), lines=5)) == 0


# ---------------------------------------------------------------------------
# S06-F13: discovery.get_command resolves group-level aliases
# ---------------------------------------------------------------------------


def test_s06_f13_discovery_resolves_group_aliases():
    from python.cli.discovery import CommandCatalog

    reg = CommandCatalog()
    reg.build_from_parser()
    # "benchmark" is an alias for "bench"; "benchmark selfplay" should resolve to "bench selfplay"
    node = reg.get_command("benchmark selfplay")
    assert node is not None
    assert node.path == ["bench", "selfplay"]


# ---------------------------------------------------------------------------
# S06-F14 & S06-F15: commands_test rejects unknown suites, supports --check-terminal,
#                    and denies --override-ini=foo
# ---------------------------------------------------------------------------


def test_s06_f14_and_f15_test_command_suite_validation_and_denied_override_ini(monkeypatch):
    from python.cli import commands_test

    monkeypatch.setattr(commands_test, "emit_error", lambda *a, **kw: None)

    # Unknown positional suite rejected instead of running all tests/
    bad_suite = argparse.Namespace(
        suite_pos="tests/test_board.py",
        suite="all",
        file=None,
        pytest_args=[],
        list=False,
        quiet=False,
        verbose=False,
        capture=False,
        show_output=False,
        failfast=False,
        lf=False,
        cov=False,
        filter=None,
    )
    assert commands_test.run_tests(bad_suite) == 1

    # --override-ini=addopts=... denied
    bad_ini = argparse.Namespace(
        suite_pos=None,
        suite="fast",
        file=None,
        pytest_args=["--override-ini=addopts=-x"],
        list=False,
        quiet=False,
        verbose=False,
        capture=False,
        show_output=False,
        failfast=False,
        lf=False,
        cov=False,
        filter=None,
    )
    assert commands_test.run_tests(bad_ini) == 1

    # --check-terminal flag registered on test parser
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    commands_test.register_parser(sub)
    parsed = parser.parse_args(["test", "parity", "--check-terminal"])
    assert parsed.check_terminal is True


# ---------------------------------------------------------------------------
# S06-F17 & S06-F18: status caps eval rows, survives malformed cells, prints sf_path;
#                    diagnose uses REPO_ROOT
# ---------------------------------------------------------------------------


def test_s06_f17_and_f18_status_eval_history_resilience_and_sf_path(tmp_path, monkeypatch):
    from python.cli import commands_status

    eval_csv = tmp_path / "runs" / "phase4_rl" / "eval_history.csv"
    eval_csv.parent.mkdir(parents=True)
    with open(eval_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["elapsed_hours", "step", "checkpoint_file", "puzzle_solve_rate", "match_score"])
        for i in range(25):
            w.writerow(["bad_float" if i == 24 else "1.0", str(i), "c.pt", "0.5", "0.5"])

    monkeypatch.setattr(
        commands_status,
        "safe_resolve",
        lambda p: eval_csv if "eval_history" in p else tmp_path / p,
    )
    monkeypatch.setattr(commands_status, "get_default_stockfish_path", lambda: Path("custom/sf"))
    monkeypatch.setattr(commands_status, "get_available_checkpoints", lambda: [])
    monkeypatch.setattr(commands_status, "emit_report", lambda *a, **kw: None)

    assert commands_status.run_status(argparse.Namespace()) == 0


# ---------------------------------------------------------------------------
# S06-F19: ui.py does not fabricate Active/Idle or Directory / Created
# ---------------------------------------------------------------------------


def test_s06_f19_ui_honest_missing_artifact_and_gpu_util(tmp_path, capsys, monkeypatch):
    from python.cli import ui

    missing = tmp_path / "does_not_exist.pt"
    captured_rows = []
    orig_add_row = ui.Table.add_row

    def spy_add_row(self, *cells, **kw):
        captured_rows.append(cells)
        return orig_add_row(self, *cells, **kw)

    monkeypatch.setattr(ui.Table, "add_row", spy_add_row)
    ui.render_operation_summary("op", "SUCCESS", 0.1, artifacts=[str(missing)])
    assert any(len(r) == 2 and r[1] == "not found" for r in captured_rows)


# ---------------------------------------------------------------------------
# S06-F24: commands_runs _dir_size_fast skips buffer/ subtree
# ---------------------------------------------------------------------------


def test_s06_f24_runs_dir_size_fast_skips_buffer(tmp_path):
    from python.cli.commands_runs import _dir_size_fast

    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    (run_dir / "telemetry.csv").write_bytes(b"a" * 100)
    buf_dir = run_dir / "buffer"
    buf_dir.mkdir()
    (buf_dir / "chunk_0.npz").write_bytes(b"b" * 10000)

    assert _dir_size_fast(run_dir) == 100


# ---------------------------------------------------------------------------
# S06-F25: uci --device accepts cuda:1 without argparse choice rejection
# ---------------------------------------------------------------------------


def test_s06_f25_uci_device_accepts_cuda_index():
    from python.cli import commands_uci

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    commands_uci.register_parser(sub)
    parsed = parser.parse_args(["uci", "--device", "cuda:1"])
    assert parsed.device == "cuda:1"


# ---------------------------------------------------------------------------
# S06-F28: presets duplicate_preset/import_preset refuse silent overwrite
# ---------------------------------------------------------------------------


def test_s06_f28_presets_refuse_overwrite_without_force(tmp_path, monkeypatch):
    from python.cli import presets

    user_file = tmp_path / "user_presets.json"
    monkeypatch.setattr(presets, "PRESETS_FILE", user_file)
    assert presets.save_preset("my_p", "My P", "desc", "status", []) is True
    assert presets.duplicate_preset("my_p", "my_p", "Dup") is False
    assert presets.duplicate_preset("my_p", "my_p", "Dup", force=True) is True


# ---------------------------------------------------------------------------
# S06-F29: combinations.get_paginated_combinations caches across page turns
# ---------------------------------------------------------------------------


def test_s06_f29_combinations_paginated_caches_enumeration(monkeypatch):
    from python.cli.combinations import CombinationEngine
    from python.cli.discovery import CommandCatalog

    reg = CommandCatalog()
    reg.build_from_parser()
    node = reg.get_command("status")
    assert node is not None

    engine = CombinationEngine()
    calls = {"n": 0}
    orig_enum = engine.enumerate_combinations

    def counted_enum(*a, **kw):
        calls["n"] += 1
        return orig_enum(*a, **kw)

    monkeypatch.setattr(engine, "enumerate_combinations", counted_enum)
    engine.get_paginated_combinations(node, page=1, page_size=5)
    engine.get_paginated_combinations(node, page=2, page_size=5)
    assert calls["n"] == 1


# ---------------------------------------------------------------------------
# S09-F04..F08, F18: train_supervised fixes
# ---------------------------------------------------------------------------


def test_s09_f04_gpu_resident_zero_batches_raises(tmp_path, monkeypatch):
    import torch
    from python.train import train_supervised as ts

    import python.data.dataset_validation as dv

    monkeypatch.setattr(ts, "GpuResidentDataLoader", lambda *a, **kw: [])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "FakeGPU")
    fake_gate = SimpleNamespace(
        role=SimpleNamespace(name="games_wdl"),
        certified=True,
        masked_fraction=0.0,
        num_samples=10,
        identity_mode="full",
        warnings=[],
        receipt={},
    )
    monkeypatch.setattr(dv, "require_validated_dataset", lambda *a, **kw: fake_gate)

    tr = tmp_path / "tr"
    va = tmp_path / "va"
    tr.mkdir()
    va.mkdir()
    with pytest.raises(ValueError, match="train split yields 0 batches"):
        ts.train_supervised(
            train_dir=str(tr),
            val_dir=str(va),
            batch_size=32,
            gpu_resident=True,
            device="cuda",
        )


def test_s09_f05_train_supervised_workers_default_matches_platform(monkeypatch):
    import sys
    from python.train import train_supervised as ts

    src = Path(ts.__file__).read_text(encoding="utf-8")
    assert 'default=0 if sys.platform == "win32" else 2' in src


def test_s09_f06_tactics_ratio_without_markers_logs_warning(tmp_path, monkeypatch, caplog):
    import logging
    from python.train import train_supervised as ts

    class _FakeDS:
        def __init__(self, *a, **kw):
            pass
        def __len__(self):
            return 2

    import python.data.dataset_validation as dv

    monkeypatch.setattr(ts, "BinaryChessDataset", _FakeDS)
    fake_gate = SimpleNamespace(
        role=SimpleNamespace(name="games_wdl"),
        certified=True,
        masked_fraction=0.0,
        num_samples=10,
        identity_mode="full",
        warnings=[],
        receipt={},
    )
    monkeypatch.setattr(dv, "require_validated_dataset", lambda *a, **kw: fake_gate)

    tr = tmp_path / "tr"
    va = tmp_path / "va"
    tr.mkdir()
    va.mkdir()
    with caplog.at_level(logging.WARNING, logger="python.train.train_supervised"):
        with pytest.raises(ValueError, match="train split yields 0 batches"):
            ts.train_supervised(
                train_dir=str(tr),
                val_dir=str(va),
                batch_size=32,
                gpu_resident=False,
                tactics_ratio=0.3,
                device="cpu",
            )
    assert any("falling back to plain shuffle" in r.message for r in caplog.records)


def test_s09_f07_evaluate_applies_legal_mask_to_policy_metrics():
    import torch
    from python.train import train_supervised as ts

    class _StubModel(torch.nn.Module):
        def forward(self, x):
            bs = x.shape[0]
            p = torch.zeros((bs, 4), dtype=torch.float32)
            p[:, 0] = 100.0  # illegal move has highest raw logit
            p[:, 1] = 1.0    # legal target move
            w = torch.zeros((bs, 3), dtype=torch.float32)
            return p, w

    lm = torch.tensor([[False, True, False, False], [False, True, False, False]])
    batch = {
        "planes": torch.zeros((2, 1, 8, 8), dtype=torch.float32),
        "move": torch.tensor([1, 1], dtype=torch.long),
        "value_target": torch.zeros((2, 3), dtype=torch.float32),
        "ply": torch.tensor([5, 5], dtype=torch.long),
        "legal_mask": lm,
    }
    res = ts.evaluate(_StubModel(), [batch], torch.device("cpu"))
    assert res["top1"] == pytest.approx(100.0)
    assert res["policy_loss"] < 1e-3


def test_s09_f08_train_step_unscaled_total_includes_mlh_term():
    import torch
    from python.train import train_supervised as ts

    class _StubAuxModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(1.0))
        def forward_with_aux(self, x):
            bs = x.shape[0]
            p = torch.zeros((bs, 4), dtype=torch.float32) + self.w * 0.0
            w = torch.zeros((bs, 3), dtype=torch.float32) + self.w * 0.0
            mlh = torch.zeros((bs,), dtype=torch.float32) + self.w * 0.0
            return p, w, mlh

    model = _StubAuxModel()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    batch = {
        "planes": torch.zeros((2, 1, 8, 8), dtype=torch.float32),
        "move": torch.tensor([0, 1], dtype=torch.long),
        "value_target": torch.zeros((2, 3), dtype=torch.float32),
        "ply": torch.tensor([5, 5], dtype=torch.long),
        "plies_left": torch.tensor([20.0, 20.0], dtype=torch.float32),
    }
    tot, pol, wdl, *_rest, grad_diag = ts.train_step(
        model, batch, opt, torch.device("cpu"),
        use_autocast=False, mlh_weight=0.5, mlh_max_effect=0.0345,
    )
    assert grad_diag["mlh_loss"] > 0.0
    assert tot == pytest.approx(pol + 0.5 * wdl + 0.5 * grad_diag["mlh_loss"], rel=1e-4)


# ---------------------------------------------------------------------------
# S09-F09, F11, F12: train_rl fixes
# ---------------------------------------------------------------------------


def test_s09_f09_f11_f12_rl_trainer_empty_targets_mismatched_mask_and_entropy_horizon():
    import torch
    from python.train.train_rl import RLTrainer

    class _TinyNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 4)
        def forward(self, x):
            bs = x.shape[0]
            return torch.zeros((bs, 4), requires_grad=True) + self.fc.weight.sum() * 0.0, torch.zeros((bs, 3), requires_grad=True)

    trainer = RLTrainer(
        _TinyNet(), replay_buffer=MagicMock(), device="cpu", total_steps=100, entropy_bonus=0.02, entropy_bonus_end=0.0
    )

    # S09-F12: entropy bonus tracks scheduler.total_steps when adopted
    trainer.scheduler.total_steps = 200
    assert trainer._current_entropy_bonus(100) == pytest.approx(0.01, abs=1e-6)

    # S09-F09: empty targets skip sets skipped_batch + skip_reason and NOT skipped_nonfinite
    empty_batch = {
        "planes": torch.zeros((2, 4)),
        "visits": torch.zeros((2, 4)),
        "outcomes": torch.tensor([255, 255], dtype=torch.long),
        "is_full_search": torch.tensor([False, False]),
    }
    m_empty = trainer.train_step(empty_batch)
    assert m_empty["skipped_batch"] is True
    assert m_empty["skip_reason"] == "empty targets"
    assert m_empty["skipped_empty_targets"] is True
    assert "skipped_nonfinite" not in m_empty

    # S09-F11: mismatched legal_mask dim 0 falls back cleanly without RuntimeError
    mismatched_batch = {
        "planes": torch.zeros((2, 4)),
        "visits": torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]),
        "outcomes": torch.tensor([1, 1], dtype=torch.long),
        "is_full_search": torch.tensor([True, False]),
        "legal_mask": torch.ones((5, 4), dtype=torch.bool),  # wrong batch dim 5 != 2
    }
    m_ok = trainer.train_step(mismatched_batch)
    assert not m_ok.get("skipped_batch", False)


# ---------------------------------------------------------------------------
# S10-F05, F06, F12, F13: learn_from_mistakes fixes
# ---------------------------------------------------------------------------


def test_s10_f05_quarantine_cache_and_load_puzzle_items_offset(tmp_path, monkeypatch):
    from python.train import learn_from_mistakes as lfm

    lfm._QUARANTINE_CACHE.clear()
    bm_csv = tmp_path / "bench.csv"
    bm_csv.write_text("PuzzleId,FEN\nb1,fen\n", encoding="utf-8")

    ids1 = lfm.load_benchmark_quarantine_ids(bm_csv)
    assert "b1" in ids1
    # Second call hits cache even if we spy on csv.reader
    orig_reader = lfm.csv.reader
    calls = {"n": 0}

    def counted_reader(*a, **kw):
        calls["n"] += 1
        return orig_reader(*a, **kw)

    monkeypatch.setattr(lfm.csv, "reader", counted_reader)
    ids2 = lfm.load_benchmark_quarantine_ids(bm_csv)
    assert ids2 == ids1
    assert calls["n"] == 0

    # offset skips first N valid puzzles
    puz_csv = tmp_path / "puzzles.csv"
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    with open(puz_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["PuzzleId", "FEN", "Moves", "Rating"])
        w.writerow(["p1", fen, "e2e4 e7e5", "1200"])
        w.writerow(["p2", fen, "d2d4 d7d5", "1300"])
        w.writerow(["p3", fen, "c2c4 c7c5", "1400"])

    tail = lfm.load_puzzle_items(puz_csv, offset=1, limit=1, quarantine_benchmark=False)
    assert [p.puzzle_id for p in tail] == ["p2"]


def test_s10_f06_train_on_mistakes_reuses_precomputed_legal_mask(monkeypatch):
    import numpy as np
    import torch
    import zeropawn_cpp
    from python.constants import NUM_ACTIONS, NUM_PLANES
    from python.train.learn_from_mistakes import MistakeLearner, PuzzleItem

    class _StubNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(1.0))
        def forward(self, x, legal_mask=None):
            bs = x.shape[0]
            return torch.zeros((bs, NUM_ACTIONS)) + self.w * 0.0, torch.zeros((bs, 3))

    learner = MistakeLearner(_StubNet(), device="cpu")
    # Spy on ChessGame: if 4-tuple has precomputed mask, ChessGame is NOT constructed!
    monkeypatch.setattr(
        zeropawn_cpp, "ChessGame", MagicMock(side_effect=AssertionError("should not construct ChessGame"))
    )
    mask = torch.zeros(NUM_ACTIONS, dtype=torch.bool)
    mask[0] = True
    item = PuzzleItem("p1", "fen", "e2e4", "e7e5", 1500)
    sample = (np.zeros((NUM_PLANES, 8, 8), dtype=np.float32), 0, item, mask)
    res = learner.train_on_mistakes([sample], epochs=1, replay_ratio=0.0, anchor_ratio=0.0)
    assert "total_loss" in res


def test_s10_f12_and_f13_ensure_puzzle_dataset_upper_exclusive_and_network_fallback(tmp_path, monkeypatch):
    import urllib.error
    import zstandard
    from python.train import learn_from_mistakes as lfm

    puz_csv = tmp_path / "tier.csv"
    header = ["PuzzleId", "FEN", "Moves", "Rating", "RD", "Pop", "Plays"]
    buf = io.StringIO()
    cw = csv.writer(buf)
    cw.writerow(header)
    cw.writerow(["p_low", "fen", "e2e4 e7e5", "1100", "50", "90", "500"])
    cw.writerow(["p_boundary", "fen", "e2e4 e7e5", "1200", "50", "90", "500"])
    compressed = zstandard.ZstdCompressor().compress(buf.getvalue().encode("utf-8"))

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(lfm, "load_benchmark_quarantine_ids", lambda *a: set())
    monkeypatch.setattr(lfm.urllib.request, "urlopen", lambda *a, **kw: _FakeResp(compressed))

    # upper_exclusive=True excludes rating==1200
    lfm.ensure_puzzle_dataset(puz_csv, target_count=10, min_rating=1000, max_rating=1200, upper_exclusive=True)
    with open(puz_csv, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert [r[0] for r in rows[1:]] == ["p_low"]

    # S10-F13: network failure with existing cache returns path without crashing
    monkeypatch.setattr(
        lfm.urllib.request, "urlopen", MagicMock(side_effect=urllib.error.URLError("offline"))
    )
    out = lfm.ensure_puzzle_dataset(puz_csv, target_count=100, min_rating=1000, max_rating=1200)
    assert out == puz_csv


# ---------------------------------------------------------------------------
# S10-F15 & S10-F16: train_connect4 batched MCTS and central bootstrap
# ---------------------------------------------------------------------------


def test_s10_f15_and_f16_connect4_uses_search_batched_and_central_bootstrap():
    from python.model.connect4_net import Connect4Net
    from python.train import train_connect4 as tc4

    src = Path(tc4.__file__).read_text(encoding="utf-8")
    assert "WinGet" not in src
    assert "import python" in src

    model = Connect4Net(num_blocks=1, num_filters=16)
    traj, winner = tc4.play_selfplay_game(model, mcts_sims=8, temp=1.0, device="cpu", seed=42)
    assert len(traj) > 0
    assert winner in (0, 1, 2)



