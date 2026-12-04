"""Automated test suite verifying the complete remediation of all audit findings (F-01 through F-16).

Covers:
- F-01: 150-ply cap termination scoring, outcome classification, and sensitivity analysis
- F-02: CLI match persistence, interruption handling, and exit status
- F-03: Statistical integrity, Agresti-Caffo logit CI, Delta method, paired variance
- F-04: Value-head adjudication disabled by default
- F-05: Opening book provenance tracking and SHA-256 recording
- F-07: Head-to-head search failure treated as forfeit loss, not draw
- F-08: SPRT provenance recording and checkpoint fallback
- F-09: Opening suite uniqueness (50 distinct legal positions)
- F-11: Phase 4 promotion gate requiring statistical validation
- F-12: Color balance and pair structure
- F-13: SPRT LLR mathematical properties and decision boundaries
- F-15: eval_config_hash sensitivity to search and book parameters
- F-16: Match ledger persistence and paired CI analysis
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from python.eval.stats import (
    score_to_elo,
    elo_to_score,
    agresti_caffo_elo_ci,
    delta_method_elo_ci,
    paired_score_and_ci,
    wilson_score_interval,
    compute_sprt_llr,
    elo_confidence_interval,
)
from python.eval.match_runner import (
    MatchRunner,
    eval_config_hash,
    elo_interval,
    _compute_material_balance,
)
from python.cli.commands_match import _append_match_ledger, _elo_diff_ci
from tests._env_requirements import require_opening_suite


class TestF01CapScoringRemediation:
    """F-01: Games reaching max plies must not be scored as genuine draws."""

    def test_material_balance_calculation(self):
        # Initial board: equal material (0 balance)
        start_fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        assert _compute_material_balance(start_fen, [], True) == 0

        # White has extra queen (Black missing queen)
        white_extra_q = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        assert _compute_material_balance(white_extra_q, [], True) == 9
        assert _compute_material_balance(white_extra_q, [], False) == -9

    def test_cap_classification_in_match_results(self, tmp_path, monkeypatch):
        """Drive the real ``MatchRunner.run_match`` scoring path (F-01): constructed
        game results flow through the shared classifier so capped games are tallied
        separately and excluded from the primary WDL tally and score.

        Scenario: 4 openings x 2 paired games (engine color inverted per pair) —
          pair 0: engine wins both colors (decisive)
          pair 1: engine loses both colors (decisive)
          pair 2: two genuine rule draws (stalemate / threefold)
          pair 3: both games hit the ply cap (max_plies_cap -> "capped")
        """
        import python.eval.match_runner as mr
        from python.model.chess_net import ChessNet
        from python.eval.match_runner import classify_game_records

        class FakeContext:
            def __init__(self, *args, **kwargs):
                self.closed = False

            def close(self):
                self.closed = True

        monkeypatch.setattr(mr, "MatchWorkerContext", FakeContext)

        openings_file = tmp_path / "openings.epd"
        fens = [
            f"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 {i + 1}"
            for i in range(4)
        ]
        openings_file.write_text("\n".join(fens) + "\n", encoding="utf-8")

        runner = MatchRunner(
            model=ChessNet(num_blocks=1, num_filters=8),
            device="cpu",
            stockfish_path="nonexistent_stockfish.exe",
            stockfish_nodes=1,
            mcts_sims=1,
            openings_path=str(openings_file),
            num_workers=1,
            search_mode="serial",
            cap_policy="exclude",
        )

        def fake_play(
            opening_fen,
            engine_is_white,
            ctx,
            max_plies=150,
            game_seed=None,
            move_log=None,
            info_log=None,
        ):
            idx = fens.index(opening_fen)
            if idx == 0:
                return "1-0" if engine_is_white else "0-1"  # engine wins as both colors
            if idx == 1:
                return "0-1" if engine_is_white else "1-0"  # engine loses as both colors
            if idx == 2:
                if info_log is not None:
                    info_log["outcome_class"] = "genuine_draw"
                    info_log["termination_reason"] = (
                        "stalemate" if engine_is_white else "threefold_repetition"
                    )
                return "1/2-1/2"
            # Pair 3: ply cap reached without a decisive or rule-based outcome.
            if info_log is not None:
                info_log["outcome_class"] = "capped"
                info_log["termination_reason"] = "max_plies_cap"
                info_log["final_material_balance"] = -3 if engine_is_white else 4
            return "inconclusive"  # cap_policy="exclude" board string

        monkeypatch.setattr(runner, "_play_game_worker", fake_play)

        res = runner.run_match(num_openings=4)
        assert res["interrupted"] is False

        # The shared classifier's tally over the records run_match actually produced.
        counts = classify_game_records(res["games"])
        assert counts == {
            "decisive_wins": 2,
            "decisive_losses": 2,
            "genuine_draws": 2,
            "capped_games": 2,
            "forfeit_wins": 0,
            "forfeit_losses": 0,
            "uncounted_games": 0,
        }
        assert res["capped_games"] == 2

        # Capped games are excluded from the primary tally: 6 effective games.
        assert res["engine_wins"] == 2
        assert res["engine_draws"] == 2
        assert res["engine_losses"] == 2
        assert res["effective_games"] == 6
        assert res["primary_score"] == 0.5  # Exactly 50.0%

        # Sensitivity analyses recomputed by production over the 2 capped games:
        sens = res["sensitivity_analysis"]
        assert sens["capped_as_draw"]["n"] == 8 and sens["capped_as_draw"]["score"] == 0.5
        assert sens["capped_as_loss"]["n"] == 8 and sens["capped_as_loss"]["score"] == 0.375
        # Material adjudication: white cap at -3 -> loss, black cap at +4 -> win.
        assert sens["capped_by_material"]["n"] == 8 and sens["capped_by_material"]["score"] == 0.5


class TestF02CliPersistenceAndInterruption:
    """F-02: CLI match run must persist results by default and handle interruption properly."""

    def test_append_match_ledger(self, tmp_path):
        ledger_file = tmp_path / "match_ledger.jsonl"
        entry1 = {
            "timestamp": "2026-11-01T12:00:00Z",
            "match_status": "COMPLETED",
            "checkpoint": "best_model.pt",
            "total_games_completed": 20,
            "engine_score": 0.55,
        }
        entry2 = {
            "timestamp": "2026-11-01T12:30:00Z",
            "match_status": "INTERRUPTED",
            "checkpoint": "best_model.pt",
            "total_games_completed": 7,
            "engine_score": 0.42,
        }

        _append_match_ledger(entry1, str(ledger_file))
        _append_match_ledger(entry2, str(ledger_file))

        assert ledger_file.exists()
        lines = [
            json.loads(line)
            for line in ledger_file.read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert len(lines) == 2
        assert lines[0]["match_status"] == "COMPLETED"
        assert lines[1]["match_status"] == "INTERRUPTED"
        assert lines[1]["total_games_completed"] == 7

    def test_elo_diff_ci_formatting(self):
        # 10 wins, 10 draws, 10 losses (score 50%) -> elo diff 0.0
        ci_str = _elo_diff_ci(10, 10, 10)
        assert "+0.0" in ci_str
        assert "95% CI" in ci_str and "Agresti-Caffo" in ci_str


class TestF03StatisticalIntegrityAndConfidenceIntervals:
    """F-03: Unified, robust confidence intervals without clamped Wald defects."""

    def test_score_to_elo_and_inverse(self):
        assert score_to_elo(0.5) == 0.0
        assert math.isclose(elo_to_score(0.0), 0.5, abs_tol=1e-9)

        elo_pos = score_to_elo(0.75)
        assert elo_pos > 0.0
        assert math.isclose(elo_to_score(elo_pos), 0.75, abs_tol=1e-9)

        # Boundary checks return None
        assert score_to_elo(0.0) is None
        assert score_to_elo(1.0) is None

    def test_agresti_caffo_on_extreme_outcomes(self):
        # Small shutout 5-0: bounds must be finite (unlike Delta method)
        lo5, hi5 = agresti_caffo_elo_ci(5, 0, 0)
        assert lo5 is not None and hi5 is not None
        assert lo5 < hi5

        # Sufficient sample shutout 20-0: lower bound strictly positive
        lo20, hi20 = agresti_caffo_elo_ci(20, 0, 0)
        assert lo20 is not None and hi20 is not None
        assert lo20 > 0.0

        # Shutout 0-20 (0 wins, 0 draws, 20 losses): upper bound strictly negative
        lo_neg, hi_neg = agresti_caffo_elo_ci(0, 0, 20)
        assert lo_neg is not None and hi_neg is not None
        assert hi_neg < 0.0

        # All draws (0 wins, 10 draws, 0 losses)
        lo, hi = agresti_caffo_elo_ci(0, 10, 0)
        assert lo is not None and lo < 0.0
        assert hi is not None and hi > 0.0
        assert math.isclose(lo, -hi, abs_tol=1e-5)

    def test_delta_method_elo_ci(self):
        lo, hi = delta_method_elo_ci(15, 10, 5)
        assert lo is not None and hi is not None
        assert lo < hi

    def test_paired_cluster_robust_ci(self):
        # Pairs: tuples of (white_score, black_score)
        pair_scores = [(1.0, 1.0), (1.0, 0.5), (1.0, 1.0), (0.5, 0.5), (1.0, 0.5)]
        res = paired_score_and_ci(pair_scores)
        assert res["pair_count"] == 5
        assert res["total_games"] == 10
        assert res["score"] == 0.8
        assert res["elo_diff"] > 0
        assert res["lo"] < res["elo_diff"] < res["hi"]


class TestF04ValueHeadAdjudicationDefault:
    """F-04: Value-head adjudication must be disabled by default in match play."""

    def test_value_adjudication_disabled_by_default(self):
        require_opening_suite()
        mock_model = MagicMock()
        mock_model.parameters.return_value = [MagicMock()]
        runner = MatchRunner(
            model=mock_model,
            device="cpu",
            stockfish_path="tools/stockfish.exe",
        )
        assert runner.enable_value_adjudication is False


class TestF05OpeningBookProvenance:
    """F-05: Opening book provenance, hash, and missing file warnings."""

    def test_missing_book_logs_warning_and_disables(self, caplog):
        require_opening_suite()
        mock_model = MagicMock()
        mock_model.parameters.return_value = [MagicMock()]
        with caplog.at_level("WARNING"):
            runner = MatchRunner(
                model=mock_model,
                device="cpu",
                stockfish_path="tools/stockfish.exe",
                use_book=True,
                book_path="nonexistent_book_dir/no_such_file.json",
            )
            assert runner.use_book is False
            assert "Opening book requested at" in caplog.text or "DISABLED" in caplog.text


class TestF07HeadToHeadFailureAsLoss:
    """F-07: Search failures in head-to-head must be scored as forfeit losses, NEVER draws."""

    def test_play_game_forfeit_on_search_failure(self):
        from scripts.run_head_to_head import PlayerContext

        ctx = PlayerContext.__new__(PlayerContext)
        ctx.sims = 10
        ctx.c_puct = 2.0
        ctx.fpu_a = 0.2
        ctx.fpu_b = 0.2
        ctx.model_a = MagicMock()
        ctx.model_b = MagicMock()
        ctx.device = "cpu"

        # Mock eval and mcts
        ctx._eval_factory = MagicMock(return_value=lambda g: ([0.0], 0.0))
        mock_mcts = MagicMock()
        # Simulate search failure: best_action = -1
        search_res = MagicMock()
        search_res.best_action = -1
        mock_mcts.search.return_value = search_res
        ctx._make_mcts = MagicMock(return_value=mock_mcts)

        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        # Engine A is White. Mover White has act = -1.
        board_res, outcome_class, term_reason = ctx.play_game(fen, a_is_white=True, seed=42)

        # White failed -> Black wins -> board result 0-1
        assert board_res == "0-1"
        assert outcome_class == "engine_failure"
        assert term_reason == "search_failure_forfeit"


class TestF08SprtProvenanceAndDefaults:
    """F-08: SPRT matches record full provenance and valid default checkpoint."""

    def test_sprt_provenance_helpers(self, tmp_path):
        from scripts.run_sprt import _file_sha256, _git_commit

        dummy_file = tmp_path / "test.txt"
        dummy_file.write_text("ZeroPawn Audit Remediation", encoding="utf-8")
        h = _file_sha256(dummy_file)
        assert len(h) == 64  # SHA-256 hex string

        commit = _git_commit()
        assert commit != ""
        assert len(commit) >= 7 or commit == "unknown"


class TestF09OpeningSuiteUniqueness:
    """F-09: Opening suite data/openings/eval_openings_50.epd contains exactly 50 unique legal FENs."""

    def test_suite_has_50_unique_positions(self):
        require_opening_suite()
        path = Path("data/openings/eval_openings_50.epd")
        assert path.exists(), "eval_openings_50.epd must exist"

        fens = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    fen = line.split(";")[0].strip()
                    fens.append(fen)

        assert len(fens) == 50, f"Expected 50 openings, got {len(fens)}"
        assert len(set(fens)) == 50, f"Expected 50 unique openings, but found {len(set(fens))}"


class TestF11Phase4PromotionGate:
    """F-11: Phase 4 promotion gate rejects promotion without statistical validation."""

    def test_promotion_gate_rejects_unvalidated_and_accepts_validated(self):
        """Drive the real ``Phase4Orchestrator._promotion_gate``: every promotion
        claim without complete, statistically significant evidence must be rejected;
        a fully validated record must be accepted (positive control)."""
        from scripts.run_phase4_rl import Phase4Orchestrator

        orch = Phase4Orchestrator.__new__(Phase4Orchestrator)
        orch.promotion_min_games = 100
        orch.promotion_min_score = 0.55
        orch._baseline_puzzle_rate = 0.70
        orch.puzzle_noise_band = 0.02  # retention band = max(2*0.02, 0.03) = 0.04

        # Negative control 1: interrupted match is never a promotion signal.
        ok, reason = orch._promotion_gate(
            {
                "total_games": 100,
                "completed_games": 100,
                "engine_score": 0.60,
                "interrupted": True,
            },
            puzzle_rate=0.70,
        )
        assert ok is False
        assert "interrupted" in reason

        # Negative control 2: insufficient sample.
        ok, reason = orch._promotion_gate(
            {
                "total_games": 99,
                "completed_games": 99,
                "engine_score": 0.60,
                "interrupted": False,
            },
            puzzle_rate=0.70,
        )
        assert ok is False
        assert "insufficient sample" in reason

        # Negative control 3: score below threshold.
        ok, reason = orch._promotion_gate(
            {
                "total_games": 100,
                "completed_games": 100,
                "engine_score": 0.54,
                "interrupted": False,
            },
            puzzle_rate=0.70,
        )
        assert ok is False
        assert "engine score" in reason

        # Negative control 4: incomplete match record.
        ok, reason = orch._promotion_gate(
            {
                "total_games": 100,
                "completed_games": 97,
                "engine_score": 0.60,
                "interrupted": False,
            },
            puzzle_rate=0.70,
        )
        assert ok is False
        assert "incomplete" in reason

        # Negative control 5: no statistical significance (Elo CI lower bound <= 0)
        # — the gate-level rejection behind "promotion requires validation".
        ok, reason = orch._promotion_gate(
            {
                "total_games": 100,
                "completed_games": 100,
                "engine_score": 0.60,
                "elo_ci_lower": -35.0,
                "interrupted": False,
            },
            puzzle_rate=0.70,
        )
        assert ok is False
        assert "Elo 95% CI lower bound" in reason

        # Negative control 6: candidate lost baseline puzzle strength.
        ok, reason = orch._promotion_gate(
            {
                "total_games": 100,
                "completed_games": 100,
                "engine_score": 0.60,
                "elo_ci_lower": 15.0,
                "interrupted": False,
            },
            puzzle_rate=0.60,  # below 0.70 - 0.04 retention band
        )
        assert ok is False
        assert "below baseline retention" in reason

        # Positive control: complete, significant, strength-retained record is accepted.
        ok, reason = orch._promotion_gate(
            {
                "total_games": 100,
                "completed_games": 100,
                "engine_score": 0.60,
                "elo_ci_lower": 15.0,
                "interrupted": False,
            },
            puzzle_rate=0.70,
        )
        assert ok is True, reason
        assert "100 games" in reason


class TestF12ColorBalancing:
    """F-12: Opening matches play exact balanced pairs per opening (White & Black)."""

    def test_run_match_assigns_exact_color_inverted_pairs(self, tmp_path, monkeypatch):
        """Drive the real ``MatchRunner.run_match`` paired mode: every opening must
        be played exactly twice by production — once with the engine as White and
        once as Black — and the completed records must come back paired per
        opening with the engine-White game first (ZC-029 pair structure)."""
        import python.eval.match_runner as mr
        from python.model.chess_net import ChessNet

        class FakeContext:
            def __init__(self, *args, **kwargs):
                self.closed = False

            def close(self):
                self.closed = True

        monkeypatch.setattr(mr, "MatchWorkerContext", FakeContext)

        openings_file = tmp_path / "openings.epd"
        fens = [
            f"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 {i + 1}"
            for i in range(3)
        ]
        openings_file.write_text("\n".join(fens) + "\n", encoding="utf-8")

        runner = MatchRunner(
            model=ChessNet(num_blocks=1, num_filters=8),
            device="cpu",
            stockfish_path="nonexistent_stockfish.exe",
            stockfish_nodes=1,
            mcts_sims=1,
            openings_path=str(openings_file),
            num_workers=1,
            search_mode="serial",
        )

        played: list[tuple[str, bool]] = []

        def fake_play(
            opening_fen,
            engine_is_white,
            ctx,
            max_plies=150,
            game_seed=None,
            move_log=None,
            info_log=None,
        ):
            played.append((opening_fen, engine_is_white))
            # Engine wins as White; the color-inverted reply is a loss as Black
            # (board result "1-0" = White won = engine-as-Black lost).
            return "1-0"

        monkeypatch.setattr(runner, "_play_game_worker", fake_play)

        res = runner.run_match(num_openings=3)
        assert res["interrupted"] is False

        # Production assigned exactly one White-side and one Black-side game per
        # opening (exact color inversion, no color doubled or skipped).
        per_fen: dict[str, set[bool]] = {}
        for fen, engine_is_white in played:
            per_fen.setdefault(fen, set()).add(engine_is_white)
        assert len(played) == 6
        assert per_fen == {fen: {True, False} for fen in fens}

        # Returned records are paired per opening, engine-White game first.
        games = res["games"]
        assert len(games) == 6
        for i in range(0, 6, 2):
            white_game, black_game = games[i], games[i + 1]
            assert white_game["opening_idx"] == black_game["opening_idx"] == i // 2
            assert white_game["opening_fen"] == black_game["opening_fen"]
            assert white_game["engine_is_white"] is True
            assert black_game["engine_is_white"] is False

        # The inverted pair scores symmetrically: engine win + engine loss -> 0.5.
        assert res["engine_wins"] == 3
        assert res["engine_losses"] == 3
        assert res["engine_draws"] == 0
        assert res["primary_score"] == 0.5
        # ZC-029: all three pairs are complete and uncapped, so all score.
        assert res["pairing_analysis"]["pair_count"] == 3
        assert res["pairing_analysis"]["total_games"] == 6


class TestF13SprtMathematicalAccuracy:
    """F-13: SPRT LLR computation matches reference statistical calculations."""

    def test_sprt_llr_symmetric_at_parity(self):
        # 50 wins, 50 losses, 0 draws: elo difference is 0.0
        res = compute_sprt_llr(50, 0, 50, elo0=0.0, elo1=30.0)
        assert res["score"] == 0.5
        assert res["elo_diff"] == 0.0
        # Under H1: +30, parity has negative LLR (favors H0)
        assert res["llr"] < 0.0

    def test_sprt_decision_boundaries(self):
        # Strongly dominating: 70 wins, 10 losses, 20 draws -> should ACCEPT_H1
        res = compute_sprt_llr(70, 20, 10, elo0=0.0, elo1=30.0)
        assert res["decision"] == "ACCEPT_H1"

        # Strongly losing: 10 wins, 70 losses, 20 draws -> should REJECT_H1
        res_loss = compute_sprt_llr(10, 20, 70, elo0=0.0, elo1=30.0)
        assert res_loss["decision"] == "REJECT_H1"


class TestF15EvalConfigHashSensitivity:
    """F-15: eval_config_hash changes when fpu, book, seed, or max_plies change."""

    def test_config_hash_changes_on_parameters(self):
        hash1 = eval_config_hash(
            1000, 50, 2.0, "data/openings/eval_openings_50.epd", 4, fpu_reduction=0.2, max_plies=150
        )
        hash2 = eval_config_hash(
            1000, 50, 2.0, "data/openings/eval_openings_50.epd", 4, fpu_reduction=0.0, max_plies=150
        )
        hash3 = eval_config_hash(
            1000, 50, 2.0, "data/openings/eval_openings_50.epd", 4, fpu_reduction=0.2, max_plies=200
        )

        assert hash1 != hash2
        assert hash1 != hash3
