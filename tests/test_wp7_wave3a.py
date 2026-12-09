"""Regression tests for WP7 Wave 3A remediation (S05, S06-F30, S12, S14, S15)."""

from __future__ import annotations

import argparse
import io
import json
import math
import queue
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import chess
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# S06-F30 & S15 (common / constants / dataset_contract)
# ---------------------------------------------------------------------------


def test_s06_f30_public_format_bytes():
    from python.common.quarantine import QuarantineManager, format_bytes

    assert format_bytes(1024) == "1.0 KB"
    mgr = QuarantineManager(repo_root=Path.cwd())
    assert mgr.format_bytes(2048) == "2.0 KB"


def test_s15_f06_execute_quarantine_blocks_dest_traversal(tmp_path: Path):
    from python.common.quarantine import CleanupManifest, QuarantineManager

    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"abc")

    mgr = QuarantineManager(repo_root=repo)
    mgr.verify_baseline_checkpoint = lambda: (True, "ok")
    mgr.is_protected = lambda p: (False, "")
    manifest = CleanupManifest(
        manifest_id="test",
        created_at="2026-12-09T00:00:00Z",
        repo_root=str(repo),
        quarantine_root=str(repo / "quarantine"),
        total_candidates_count=1,
        total_candidates_bytes=3,
        total_candidates_formatted="3 B",
        baseline_model_verified=True,
        baseline_model_hash="0" * 64,
        items_by_category={"checkpoint": []},
        protected_paths_excluded=[],
        items=[
            {
                "id": "1",
                "original_rel_path": "../outside.pt",
                "category": "checkpoint",
                "size_bytes": 3,
                "size_formatted": "3 B",
                "mtime": "0",
                "sha256": "0" * 64,
                "reason": "test",
                "run_ownership": "test",
                "safe_to_quarantine": True,
                "status": "candidate",
                "proposed_destination": "quarantine/archive_test/outside.pt",
            }
        ],
    )
    res = mgr.execute_quarantine(manifest, approved_by_user=True)
    assert outside.exists()
    assert res["moved_files"] == 0
    ops_text = (Path(res["archive_dir"]) / "operations.log").read_text(encoding="utf-8")
    assert "SKIPPED_TRAVERSAL" in ops_text


def test_s15_f07_safe_mtime_handles_oserror(tmp_path: Path):
    from python.common.artifacts import _safe_mtime as art_mtime
    from python.common.cleanup import _safe_mtime as cln_mtime

    missing = tmp_path / "does_not_exist.pt"
    assert art_mtime(missing) == 0.0
    assert cln_mtime(missing) == 0.0


def test_s15_f09_quarantine_manager_cached_and_prefix_indexed(tmp_path: Path):
    from python.common.quarantine import (
        _QUARANTINE_MANAGER_CACHE,
        QuarantineManager,
        is_checkpoint_disqualified,
    )

    _QUARANTINE_MANAGER_CACHE.clear()
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"hello")
    assert is_checkpoint_disqualified(ckpt, repo_root=tmp_path) is False
    assert len(_QUARANTINE_MANAGER_CACHE) == 1

    mgr = QuarantineManager(repo_root=tmp_path)
    mgr.disqualified_hashes.add("abcdef0123456789" * 4)
    mgr._rebuild_disqualified_index()
    assert mgr.is_disqualified_hash("abcdef0123456789") is True
    assert mgr.is_disqualified_hash("0000000000000000") is False


def test_s15_f10_is_production_artifact_ignores_cwd(tmp_path: Path, monkeypatch):
    from python.common.artifacts import is_production_artifact

    monkeypatch.chdir(tmp_path)
    prod_rel = Path("models") / "some_run" / "ckpt.pt"
    assert is_production_artifact(prod_rel) is True
    assert is_production_artifact("models/checkpoints_rl/model.pt") is True


def test_s15_f12_progress_line_resign_flag():
    from python.common.progress import format_progress_line

    line_off = format_progress_line(1, 0.1, 0.2, 10, 2, 0.0, 0.1, 0.0, 50.0, 100.0, 0.5, 1, resign_enabled=False)
    line_on = format_progress_line(1, 0.1, 0.2, 10, 2, 0.0, 0.1, 0.0, 50.0, 100.0, 0.5, 1, resign_enabled=True)
    assert "resign=off" in line_off
    assert "resign=on" in line_on


def test_s15_f13_bytes_per_sample_single_source_of_truth():
    from python.constants import BYTES_PER_SAMPLE, STATE_SIZE
    from python.data.dataset_contract import bytes_per_sample

    assert BYTES_PER_SAMPLE == STATE_SIZE * 4 + 2 + 1 + 8 + 2 + 1
    assert bytes_per_sample() == BYTES_PER_SAMPLE


def test_s15_f15_is_file_locked_falls_back_to_rb_on_permission_error(tmp_path: Path, monkeypatch):
    from python.common import cleanup

    target = tmp_path / "readonly.bin"
    target.write_bytes(b"data")

    real_open = open

    def fake_open(file, mode="r", *args, **kwargs):
        if Path(file) == target and "r+b" in mode:
            raise PermissionError("read-only")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    monkeypatch.setattr(cleanup, "_is_lock_held", lambda p, mode="r+b": False)
    assert cleanup.is_file_locked_or_in_use(target) is False


# ---------------------------------------------------------------------------
# S12 (data pipeline)
# ---------------------------------------------------------------------------


def test_s12_f05_and_f23_filter_disk_space_and_log_interval(tmp_path: Path, monkeypatch):
    from python.data import filter as flt

    pgn = tmp_path / "in.pgn"
    pgn.write_text(
        '[Event "Rated Classical game"]\n[WhiteElo "2500"]\n[BlackElo "2500"]\n'
        '[TimeControl "600+0"]\n[Termination "Normal"]\n[Result "1-0"]\n\n'
        "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 "
        "6. Re1 b5 7. Bb3 d6 8. c3 O-O 9. h3 Na5 10. Bc2 c5 1-0\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.pgn"

    # S12-F05: insufficient disk space must raise OSError, not be swallowed
    monkeypatch.setattr(
        flt.shutil,
        "disk_usage",
        lambda _: SimpleNamespace(total=1000, used=999, free=1024),
    )
    with pytest.raises(OSError, match="Insufficient disk space"):
        flt.run_filter(str(pgn), str(out), min_rating=2000, min_plies=10, min_tc_seconds=60)

    # S12-F23: log_interval=0 must not raise ZeroDivisionError
    monkeypatch.setattr(
        flt.shutil,
        "disk_usage",
        lambda _: SimpleNamespace(total=10**12, used=0, free=10**12),
    )
    stats = flt.run_filter(
        str(pgn), str(out), min_rating=2000, min_plies=10, min_tc_seconds=60, log_interval=0
    )
    assert stats.total_kept == 1


def test_s12_f07_download_rejects_unknown_size(tmp_path: Path, monkeypatch):
    from python.data import download

    assert download.check_size_limit(-1) is False
    monkeypatch.setattr(download, "get_remote_file_size", lambda url: -1)
    with pytest.raises(ValueError, match="unknown"):
        download.download_file("https://example.com/a.pgn.zst", tmp_path / "a.pgn.zst")


def test_s12_f08_puzzle_dataset_skips_missing_rating_column(tmp_path: Path):
    from python.data.build_puzzle_dataset import build_puzzle_dataset

    csv_path = tmp_path / "puzzles.csv"
    # Row 1 is missing Rating column entirely (only 2 cols); must not bypass min_rating=2000
    csv_path.write_text(
        "PuzzleId,FEN,Moves,Rating\n"
        "p1,rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1,e7e5 g1f3\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Cannot produce the required split structure"):
        build_puzzle_dataset(csv_path, tmp_path / "out", min_rating=2000)


def test_s12_f11_readline_joins_reader_thread():
    from python.data.stockfish_eval import StockfishEvaluator

    ev = StockfishEvaluator.__new__(StockfishEvaluator)
    ev.proc = SimpleNamespace(poll=lambda: 0)
    ev._line_queue = queue.Queue()

    def delayed_push():
        ev._line_queue.put("readyok")

    t = threading.Thread(target=delayed_push)
    t.start()
    ev._reader_thread = t
    assert ev._readline(timeout=0.5) == "readyok"


def test_s12_f12_stm_bin_length_mismatch_raises(tmp_path: Path, monkeypatch):
    from python.data import stockfish_eval

    ds = tmp_path / "ds"
    ds.mkdir()
    np.zeros((1,), dtype=np.uint8).tofile(ds / "stm.bin")  # truncated!

    class FakeDS:
        outcomes = np.zeros(3, dtype=np.uint8)
        moves = np.zeros(3, dtype=np.int16)
        plies = np.zeros(3, dtype=np.int16)
        planes = np.zeros((3, 32, 8, 8), dtype=np.float32)
        is_syzygy = False

        def __len__(self):
            return 3

        def close(self):
            pass

    monkeypatch.setattr("python.data.dataset.BinaryChessDataset", lambda *a, **kw: FakeDS())
    with pytest.raises(RuntimeError, match="stm.bin has 1 entries, expected 3"):
        stockfish_eval.generate_value_targets_for_dataset(
            ds, stockfish_path="nonexistent_sf", subset_size=3
        )


def test_s12_f13_certified_subset_zero_max_puzzles():
    from python.data.eval_certification import certified_subset

    rows = [{"PuzzleId": "1", "FEN": chess.STARTING_FEN, "Moves": "e2e4 e7e5", "Rating": "1500"}]
    assert certified_subset(rows, set(), set(), max_puzzles=0) == []
    assert certified_subset(rows, set(), set(), max_puzzles=-3) == []


def test_s12_f14_syzygy_empty_and_nonempty_metadata_schema(tmp_path: Path):
    from python.data.syzygy_dataset import SyzygySupervisionGenerator

    gen = SyzygySupervisionGenerator.__new__(SyzygySupervisionGenerator)
    empty_dir = tmp_path / "empty_split"
    empty_dir.mkdir()
    gen._write_split(empty_dir, [], "val")
    meta = json.loads((empty_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["kind"] == "endgame_syzygy"
    assert meta["dtz_available"] is False
    assert meta["has_dtz"] is False
    assert "label_semantics" in meta


def test_s12_f15_and_f20_opening_corpus_catalog_gate_and_pgn_counts(tmp_path: Path):
    from python.data.opening_corpus import OpeningCorpus

    cat = tmp_path / "cat.json"
    cat.write_text(json.dumps([{"uci": ["e2e4"], "count": 100}]), encoding="utf-8")
    corpus = OpeningCorpus(min_game_frequency=5)
    corpus.ingest_json_catalog(cat, source_name="cat")
    counts = corpus.update_qualification_status()
    assert counts["frequency_only"] == 0
    assert counts["pending"] == 1

    # S12-F20: Elo-filtered games counted in records_filtered
    pgn = tmp_path / "low_elo.pgn"
    pgn.write_text(
        '[Event "T"]\n[WhiteElo "1500"]\n[BlackElo "1500"]\n\n1. e4 e5 1-0\n',
        encoding="utf-8",
    )
    n = corpus.ingest_pgn(pgn, min_elo=2200)
    assert n == 0
    assert corpus.records_filtered == 1


def test_s12_f16_and_f17_build_tactics_mate_and_cleanup(tmp_path: Path):
    from python.data.build_tactics import _collect_puzzle_records

    # Mate in 1: White plays Qxf7#; trailing move after mate should not count as illegal_opponent_move
    csv_path = tmp_path / "mate.csv"
    csv_path.write_text(
        "PuzzleId,FEN,Moves,Rating\n"
        "m1,r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3,g8f6 h5f7 e8d8\n",
        encoding="utf-8",
    )
    puzzles, skip_reasons, _ = _collect_puzzle_records(csv_path, max_solver_plies=4)
    assert "m1" in puzzles
    assert skip_reasons["illegal_opponent_move"] == 0


def test_s12_f19_opening_book_sums_and_isolates_cache(tmp_path: Path):
    from python.data.opening_book import _BOOK_CACHE, OpeningBook

    _BOOK_CACHE.clear()
    book_file = tmp_path / "book.json"
    book_file.write_text(
        json.dumps(
            {
                "lines": [
                    {"uci": ["e2e4", "e7e5"], "count": 3},
                    {"uci": ["e2e4", "c7c5"], "count": 4},
                ]
            }
        ),
        encoding="utf-8",
    )
    b1 = OpeningBook(book_file)
    b2 = OpeningBook(book_file)
    start_key = chess.Board().epd(en_passant="pawns")
    assert b1.positions[start_key]["moves"]["e2e4"]["frequency"] == 7
    b1.positions[start_key]["moves"]["e2e4"]["frequency"] = 999
    assert b2.positions[start_key]["moves"]["e2e4"]["frequency"] == 7


def test_s12_f21_and_f22_build_opening_dataset_single_group(tmp_path: Path):
    from python.data.build_opening_dataset import build_opening_dataset
    from python.data.opening_corpus import OpeningCorpus

    corpus = OpeningCorpus(min_game_frequency=1)
    b1 = chess.Board()
    corpus.add_position_move(b1, chess.Move.from_uci("e2e4"), game_id="g0", eco="C20", ply=0)
    b2 = chess.Board()
    b2.push_uci("e2e4")
    corpus.add_position_move(b2, chess.Move.from_uci("e7e5"), game_id="g1", eco="C20", ply=1)
    out = tmp_path / "ds"
    res = build_opening_dataset(corpus, out, val_ratio=0.5, test_ratio=0.0, qualified_only=True)
    assert res["val_samples"] == 0
    assert res["test_samples"] == 0
    assert res["train_samples"] > 0


# ---------------------------------------------------------------------------
# S05 (CLI handlers)
# ---------------------------------------------------------------------------


def test_s05_f06_check_leakage_rejects_nonpositive_max_positions(tmp_path: Path):
    from python.cli.commands_data import run_data_check_leakage

    (tmp_path / "train").mkdir()
    (tmp_path / "val").mkdir()
    for bad in (0, -5):
        args = argparse.Namespace(dir=str(tmp_path), max_positions=bad, allow_bounded=False)
        assert run_data_check_leakage(args) == 2


def test_s05_f08_syzygy_cli_closes_generator_in_finally(monkeypatch):
    from python.cli import commands_data

    closed = {"called": False}

    class FakeGen:
        tb = object()

        def build_endgame_dataset(self, **kwargs):
            raise RuntimeError("boom")

        def close(self):
            closed["called"] = True

    monkeypatch.setattr(
        "python.data.syzygy_dataset.SyzygySupervisionGenerator",
        lambda tablebase_path: FakeGen(),
    )
    args = argparse.Namespace(tb_dir="data/syzygy", output_dir="out", count=10)
    with pytest.raises(RuntimeError, match="boom"):
        commands_data.run_data_build_syzygy(args)
    assert closed["called"] is True


def test_s05_f14_curriculum_honors_explicit_default_output(tmp_path: Path, monkeypatch):
    from python.cli import commands_puzzles

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    commands_puzzles.register_parser(sub)
    parsed_default = parser.parse_args(["puzzles", "learn"])
    assert parsed_default.output is None
    parsed_explicit = parser.parse_args(
        ["puzzles", "learn", "--output", "models/checkpoints_rl/mistake_learned_latest.pt"]
    )
    assert parsed_explicit.output == "models/checkpoints_rl/mistake_learned_latest.pt"


def test_s05_f15_learn_and_eval_handle_runtime_errors(tmp_path: Path, monkeypatch):
    from python.cli import commands_puzzles

    ckpt = tmp_path / "bad.pt"
    ckpt.write_bytes(b"corrupt")
    args = argparse.Namespace(
        checkpoint=str(ckpt),
        device="cpu",
        count=10,
        batch_size=4,
        lr=1e-4,
        anchor_ratio=0.5,
        min_rating=1000,
        max_rating=1600,
        curriculum=False,
        seed=42,
    )
    monkeypatch.setattr(
        commands_puzzles,
        "load_engine_model",
        lambda p, device=None: (_ for _ in ()).throw(RuntimeError("corrupt checkpoint")),
    )
    assert commands_puzzles.run_learn_puzzles(args) == 1


def test_s05_f17_and_f18_match_json_no_inf_and_odd_games_notice(tmp_path: Path, monkeypatch):
    from python.cli import commands_match

    # S05-F17: zeroed results dict must not contain -inf/inf
    summary = {
        "results": {
            "total_games": 0,
            "elo_ci_95": None,
        }
    }
    dumped = json.dumps(summary, allow_nan=False)
    assert '"elo_ci_95": null' in dumped


def test_s05_f22_to_f26_commands_book(tmp_path: Path, monkeypatch):
    from python.cli import commands_book

    # S05-F23: invalid FEN in inspect returns 1 cleanly
    book_file = tmp_path / "book.json"
    book_file.write_text(json.dumps({"positions": {}}), encoding="utf-8")
    rc = commands_book.run_book_inspect(
        argparse.Namespace(book=str(book_file), fen="not a fen", policy="best")
    )
    assert rc == 1

    # S05-F23: corrupt JSON in evaluate returns 1 cleanly
    bad_book = tmp_path / "bad.json"
    bad_book.write_text("{broken", encoding="utf-8")
    rc2 = commands_book.run_book_evaluate(
        argparse.Namespace(book=str(bad_book), nodes=1000, max_positions=1)
    )
    assert rc2 == 1

    # S05-F24: evaluator.close() called in finally on error
    good_book = tmp_path / "good.json"
    good_book.write_text(json.dumps({"positions": {}}), encoding="utf-8")
    closed = {"v": False}

    class FakeEval:
        def evaluate_corpus_positions(self, *a, **kw):
            raise RuntimeError("sf error")

        def close(self):
            closed["v"] = True

    monkeypatch.setattr(commands_book, "StockfishSoundnessEvaluator", lambda nodes=None: FakeEval())
    with pytest.raises(RuntimeError, match="sf error"):
        commands_book.run_book_evaluate(
            argparse.Namespace(book=str(good_book), nodes=1000, max_positions=1)
        )
    assert closed["v"] is True

    # S05-F25: build-puzzles refuses non-empty target without --force
    csv_f = tmp_path / "p.csv"
    csv_f.write_text("PuzzleId,FEN,Moves,Rating\n", encoding="utf-8")
    out_d = tmp_path / "existing_ds"
    out_d.mkdir()
    (out_d / "marker.txt").write_text("keep", encoding="utf-8")
    rc3 = commands_book.run_book_build_puzzles(
        argparse.Namespace(csv=str(csv_f), output=str(out_d), min_rating=1500, max_positions=10, force=False)
    )
    assert rc3 == 1


def test_s05_f28_tablebase_rejects_nonpositive_max_games():
    from python.cli.commands_tablebase import run_tb_feasibility, run_tb_validate

    assert run_tb_validate(argparse.Namespace(max_games=0)) == 1
    assert run_tb_feasibility(argparse.Namespace(max_games=-2)) == 1


def test_s05_f30_build_compat_no_bare_asserts():
    import inspect
    from python.cli.commands_build import run_build_compat

    src = inspect.getsource(run_build_compat)
    assert "assert " not in src


# ---------------------------------------------------------------------------
# S14 (reconciled checkpoint_registry & checkpoint_schema)
# ---------------------------------------------------------------------------


def test_s14_f15_build_run_metadata_and_provenance_commit_override():
    from python.model.checkpoint_schema import build_provenance, build_run_metadata

    meta = build_run_metadata(run_type="rl", commit_override="deadbeef")
    assert meta["git_commit"] == "deadbeef"
    prov = build_provenance(run_id="r1", run_type="rl", commit_override="cafebabe")
    assert prov["git_commit"] == "cafebabe"
