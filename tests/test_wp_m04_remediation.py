"""Comprehensive regression test suite for Work Package WP-M04-SF-TB.

Covers findings:
- ZC-186 (SF-05): Stockfish cache key omits halfmove clock (50-move rule draws).
- ZC-187 (SF-06): Stockfish multi-threading and hash retention non-deterministic across evaluations.
- ZC-188 (SF-10): Shallow node budgets flip soundness labels (minimum 50,000 nodes).
- ZC-189 (TB-03): TablebaseAdjudicator.get_instance re-initializes on relative paths.
- ZC-190 (TB-06): Network probe failure counted as decisive win in tb_feasibility.py.
- ZC-261 (DOCS-08): download_syzygy.py fetches unauthenticated hashes and overwrites manifest.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import chess
import pytest

from python.data.stockfish_eval import (
    StockfishEvaluator,
    generate_value_targets_for_dataset,
    make_stockfish_cache_key,
)
from python.data.stockfish_soundness import (
    MIN_SOUNDNESS_NODES,
    StockfishSoundnessEvaluator,
)
from python.selfplay.tb_adjudicate import TablebaseAdjudicator
import scripts.download_syzygy as download_syzygy


# ─────────────────────────────────────────────────────────────────────────────
# ZC-186 (SF-05): Halfmove clock in cache key
# ─────────────────────────────────────────────────────────────────────────────


def test_zc186_halfmove_clock_in_cache_keys():
    """ZC-186: Cache keys must incorporate halfmove clock to prevent 50-move draw collisions."""
    board_fresh = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 40")
    board_near_draw = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 98 89")
    move = chess.Move.from_uci("h1h8")

    # 1. Test make_stockfish_cache_key helper
    key_fresh = make_stockfish_cache_key(board_fresh, move, nodes=50000)
    key_draw = make_stockfish_cache_key(board_near_draw, move, nodes=50000)

    assert key_fresh != key_draw
    assert "_0_" in key_fresh
    assert "_98_" in key_draw

    pos_key_fresh = make_stockfish_cache_key(board_fresh, nodes=50000)
    pos_key_draw = make_stockfish_cache_key(board_near_draw, nodes=50000)
    assert pos_key_fresh != pos_key_draw
    assert "_0_pos_" in pos_key_fresh
    assert "_98_pos_" in pos_key_draw

    # 2. Test StockfishSoundnessEvaluator cache isolation
    evaluator = StockfishSoundnessEvaluator(cache_path=None)

    # Prime cache for fresh board (eval = +500.0)
    evaluator.cache[f"{board_fresh.epd(en_passant='pawns')}_0_{move.uci()}_{MIN_SOUNDNESS_NODES}"] = {
        "cp": 500.0,
        "mate": None,
        "sound": True,
        "timestamp": 0.0,
    }

    # Querying near-draw board must NOT hit fresh board's cache entry
    cache_key_draw = f"{board_near_draw.epd(en_passant='pawns')}_98_{move.uci()}_{MIN_SOUNDNESS_NODES}"
    assert cache_key_draw not in evaluator.cache

    # Mock evaluation of near-draw board to return draw score (0.0 cp)
    with patch.object(evaluator, "_evaluate_fen", return_value=(0.0, None)):
        cp, mate, sound = evaluator.evaluate_candidate_move(
            board_near_draw, move, parent_eval_cp=0.0
        )
        assert cp == 0.0
        assert cache_key_draw in evaluator.cache
        assert evaluator.cache[cache_key_draw]["cp"] == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# ZC-187 (SF-06): Deterministic threads=1 and Clear Hash
# ─────────────────────────────────────────────────────────────────────────────


def test_zc187_stockfish_threads_one_and_clear_hash():
    """ZC-187: Evaluator defaults to Threads=1 and clears hash table before evaluations."""
    # 1. Check default threads in StockfishEvaluator.__init__ signature
    evaluator = StockfishEvaluator.__new__(StockfishEvaluator)
    evaluator.proc = MagicMock()
    evaluator.proc.poll.return_value = None
    evaluator.proc.stdin = MagicMock()
    evaluator._line_queue = MagicMock()
    evaluator._line_queue.empty.return_value = True

    commands_sent: list[str] = []

    def mock_send_cmd(cmd: str):
        commands_sent.append(cmd)

    evaluator._send_cmd = mock_send_cmd
    evaluator._wait_for = MagicMock(return_value=["readyok"])
    evaluator.flush_queue = MagicMock()

    # Clear hash sends UCI command
    evaluator.clear_hash()
    assert "setoption name Clear Hash" in commands_sent
    assert "isready" in commands_sent

    # evaluate_fen calls clear_hash by default
    commands_sent.clear()
    with patch.object(evaluator, "_readline", side_effect=["info score cp 25 pv e2e4", "bestmove e2e4"]):
        cp = evaluator.evaluate_fen("8/8/8/8/8/8/8/8 w - - 0 1", nodes=1000, clear_hash=True)
        assert cp == 25.0
        assert "setoption name Clear Hash" in commands_sent
        assert "position fen 8/8/8/8/8/8/8/8 w - - 0 1" in commands_sent
        assert "go nodes 1000" in commands_sent

    # 2. Check generate_value_targets_for_dataset threads parameter default
    import inspect
    sig = inspect.signature(generate_value_targets_for_dataset)
    assert sig.parameters["threads"].default == 1

    sig_eval = inspect.signature(StockfishEvaluator.__init__)
    assert sig_eval.parameters["threads"].default == 1


# ─────────────────────────────────────────────────────────────────────────────
# ZC-188 (SF-10): Minimum 50,000 nodes for soundness checks
# ─────────────────────────────────────────────────────────────────────────────


def test_zc188_soundness_minimum_node_budget_50000():
    """ZC-188: Minimum node budget for soundness checks must be at least 50,000 nodes."""
    assert MIN_SOUNDNESS_NODES == 50000

    # 1. Evaluator initializes with at least 50,000 nodes even if asked for fewer
    evaluator_default = StockfishSoundnessEvaluator(cache_path=None)
    assert evaluator_default.nodes >= 50000

    evaluator_shallow = StockfishSoundnessEvaluator(nodes=1000, cache_path=None)
    assert evaluator_shallow.nodes == 50000

    # 2. evaluate_candidate_move clamps any shallow budget up to MIN_SOUNDNESS_NODES
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")

    nodes_called: list[int] = []

    def mock_eval_fen(fen: str, nodes: int, timeout: float = 15.0):
        nodes_called.append(nodes)
        return (0.0, None)

    evaluator_shallow._evaluate_fen = mock_eval_fen
    evaluator_shallow.evaluate_candidate_move(board, move, nodes=500, parent_eval_cp=0.0)

    assert len(nodes_called) > 0
    for budget in nodes_called:
        assert budget >= 50000


# ─────────────────────────────────────────────────────────────────────────────
# ZC-189 (TB-03): Relative path idempotence for TablebaseAdjudicator
# ─────────────────────────────────────────────────────────────────────────────


def test_zc189_tablebase_adjudicator_relative_path_idempotence():
    """ZC-189: get_instance must resolve paths via Path.resolve() so relative calls do not re-initialize."""
    from python.data.syzygy_dataset import DEFAULT_SYZYGY_PATH

    TablebaseAdjudicator.reset_instance()

    # Pass relative path string
    rel_path = "data/syzygy"
    adj1 = TablebaseAdjudicator.get_instance(rel_path)

    # Pass Path object of relative path
    adj2 = TablebaseAdjudicator.get_instance(Path(rel_path))
    assert adj1 is adj2, "Relative Path instance must match existing singleton"

    # Pass explicit './data/syzygy'
    adj3 = TablebaseAdjudicator.get_instance(f"./{rel_path}")
    assert adj1 is adj3, "Dotted relative path must match existing singleton"

    # Pass canonical absolute path
    abs_path = str(Path(DEFAULT_SYZYGY_PATH).resolve())
    adj4 = TablebaseAdjudicator.get_instance(abs_path)
    assert adj1 is adj4, "Resolved absolute path must match existing singleton"

    # Resolved path must be an absolute string
    assert Path(adj1.tablebase_path).is_absolute()
    TablebaseAdjudicator.reset_instance()


# ─────────────────────────────────────────────────────────────────────────────
# ZC-190 (TB-06): Network probe failure treated as inconclusive
# ─────────────────────────────────────────────────────────────────────────────


def test_zc190_tb_feasibility_probe_network_error_not_decisive(
    tmp_path, monkeypatch, capsys
):
    """ZC-190: the real analyze_dataset counts failed Syzygy network probes as
    inconclusive — a drawn game whose probe fails must stay a draw, never
    become a decisive win."""
    import json

    import scripts.tb_feasibility as tbf

    # A legal 57-ply startpos line that captures down to 5 pieces with no
    # castling rights (generated once with seeded play, verified below).
    capture_line = (
        "d2d3 b7b5 a2a4 b5a4 a1a4 h7h6 a4a7 a8a7 c1h6 g7h6 g1f3 a7b7 b1a3 b7b2 "
        "c2c3 b2e2 f1e2 f7f5 a3b5 f8g7 b5c7 d8c7 e1d2 g7c3 d2c2 c7h2 h1h2 c3d4 "
        "f3d4 b8c6 d4c6 d7c6 h2h6 g8h6 d1e1 c8b7 e1g1 e8d8 g1c1 b7a6 c1h6 h8h6 "
        "e2f3 a6d3 c2d3 h6h8 f3c6 h8h7 d3c2 e7e5 g2g3 h7h3 c6b7 h3g3 f2g3 f5f4 "
        "g3f4"
    ).split()
    board = chess.Board()
    for uci in capture_line:
        board.push_uci(uci)
    assert len(board.piece_map()) <= 5
    assert not board.castling_rights

    games_file = tmp_path / "games.jsonl"
    games_file.write_text(
        json.dumps({"game_id": 1, "result": "1/2-1/2", "length_plies": 57, "moves": capture_line})
        + "\n"
        + json.dumps({"game_id": 2, "result": "1-0", "length_plies": 57, "moves": list(capture_line)})
        + "\n",
        encoding="utf-8",
    )

    # The Syzygy HTTP API is the true boundary: every probe fails (cat=None).
    monkeypatch.setattr(tbf, "probe_syzygy_wdl", lambda fen: None)

    tbf.analyze_dataset(str(games_file), "zc190-fixture")

    out = capsys.readouterr().out
    # Both probes failed and were counted as network failures (inconclusive).
    assert "network_failures: 2 (unresolved API probes, inconclusive) (M)" in out
    # The drawn game stays a draw: new draw rate 1/2, decisive rate 1/2.
    # (Row-exact: "draw_rate_orig" legitimately shows the same 1/2 tally.)
    # The pre-TB-06 defect mapped a failed probe for White to a decisive
    # 1-0, which would print draw_rate_new 0/2 and decisive_new 2/2.
    assert "draw_rate_new   : 1/2 (50.0%) (M)" in out
    assert "decisive_new    : 1/2 (50.0%) (M)" in out


# ─────────────────────────────────────────────────────────────────────────────
# ZC-261 (DOCS-08): Manifest as verification authority without rewriting
# ─────────────────────────────────────────────────────────────────────────────


def test_zc261_download_syzygy_manifest_authority_no_overwrite(tmp_path: Path):
    """ZC-261: download_syzygy.py loads authoritative manifest and does not rewrite it."""
    manifest_file = Path("docs/syzygy_manifest.txt").resolve()
    assert manifest_file.is_file()

    # 1. Load manifest records
    records = download_syzygy.load_manifest(manifest_file)
    assert len(records) == 145

    # Check structure of records
    sample_key = "KBBBvK.rtbw"
    assert sample_key in records
    sample = records[sample_key]
    assert sample["pieces"] == 5
    assert sample["size"] > 0
    assert sample["magic"] == "71e8235d"
    assert len(sample["sha256"]) == 64

    # 2. get_expected_checksums reads from manifest without network requests
    checksums = download_syzygy.get_expected_checksums(manifest_file)
    assert len(checksums) == 145
    assert checksums[sample_key] == sample["sha256"]

    # 3. Verify single file against manifest record
    dummy_file = tmp_path / "dummy.rtbw"
    dummy_data = b"\x71\xe8\x23\x5d" + b"\x00" * 100
    dummy_file.write_bytes(dummy_data)
    dummy_sha256 = download_syzygy.compute_sha256(dummy_file)

    rec = {
        "pieces": 3,
        "size": len(dummy_data),
        "magic": "71e8235d",
        "sha256": dummy_sha256,
    }

    fn, success, size, msg = download_syzygy.download_single_file(
        dummy_file.name, rec, dest_dir=tmp_path
    )
    assert success is True
    assert msg == "cached"
    assert size == len(dummy_data)

    # 4. Invariant: Manifest file on disk must not be modified or overwritten
    mtime_before = manifest_file.stat().st_mtime
    content_before = manifest_file.read_bytes()

    # Call get_expected_checksums and load_manifest
    _ = download_syzygy.get_expected_checksums()
    _ = download_syzygy.load_manifest()

    mtime_after = manifest_file.stat().st_mtime
    content_after = manifest_file.read_bytes()

    assert mtime_before == mtime_after
    assert content_before == content_after
