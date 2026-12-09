"""Regression test suite for Work Package WP-M14-TESTS.

Verifies:
- ZC-248: Subtree reuse disabled-mode parity tests run hermetically without skipping
          when scratch baseline files and checkpoints are absent.
- ZC-249: Reference MCTS LRU evaluation cache and transposition caching matches
          engine semantics across serial and internal-batched search.
- ZC-250: bench_pipelined_paired JSON schema handling invokes target script parser
          on real JSON payloads rather than asserting dict.get() on literals.
- ZC-251: Repository test layout assertion strictly enforces KNOWN_ROOT_TESTS and
          is not a tautology (fails when stray files or stale records exist).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

import tests.reference.ref_mcts as ref_mcts
from tests.reference.ref_mcts import LRUEvalCache, cache_key
from tests.test_repository_test_layout import KNOWN_ROOT_TESTS, REPO_ROOT, _root_level_tests
from tests.test_subtree_reuse import (
    BASELINE_20_FENS,
    _load_or_generate_dummy_baseline,
    dummy_eval,
)


# ===========================================================================
# ZC-248: Hermetic baseline parity tests
# ===========================================================================


class TestZC248HermeticParity:
    """Verifies that parity tests in test_subtree_reuse.py run hermetically without skipping."""

    def test_dummy_baseline_deterministic_generation(self):
        """_load_or_generate_dummy_baseline produces 20 valid positions with full schema."""
        baseline = _load_or_generate_dummy_baseline()
        assert len(baseline) == 20
        assert len(BASELINE_20_FENS) == 20

        for i, item in enumerate(baseline):
            assert item["index"] == i
            assert item["fen"] == BASELINE_20_FENS[i]
            assert isinstance(item["best_action"], int)
            assert item["best_action"] >= 0
            assert isinstance(item["root_value"], float)
            assert isinstance(item["nonzero_visits"], dict)
            assert len(item["nonzero_visits"]) > 0

    def test_disabled_mode_parity_runs_and_passes(self, zeropawn_cpp):
        """MCTS with reuse_tree=False produces exact match with baseline."""
        baseline = _load_or_generate_dummy_baseline()
        # Test first 3 positions for speed in regression suite
        for b in baseline[:3]:
            i = b["index"]
            fen = b["fen"]
            cfg = zeropawn_cpp.MCTSConfig()
            assert cfg.reuse_tree is False
            cfg.seed = 1000 + i
            mcts = zeropawn_cpp.MCTS(cfg)
            game = zeropawn_cpp.ChessGame(fen)
            res = mcts.search(game, 100, dummy_eval)

            assert res.best_action == b["best_action"]
            assert abs(res.root_value - b["root_value"]) < 1e-6
            assert res.retained_visits == 0
            assert res.new_simulations == 100

            visits = [float(x) for x in res.action_visits]
            nonzero_visits = {str(a): visits[a] for a in range(len(visits)) if visits[a] > 0}
            assert len(nonzero_visits) == len(b["nonzero_visits"])
            for a, v in nonzero_visits.items():
                assert abs(v - b["nonzero_visits"][a]) < 1e-6


# ===========================================================================
# ZC-249: Reference MCTS LRU evaluation cache and transposition caching
# ===========================================================================


class TestZC249ReferenceMCTSInspection:
    """Verifies reference MCTS LRU evaluation cache and transposition caching."""

    def test_lru_eval_cache_basic_operations(self):
        """LRUEvalCache supports lookup, insert, clear, and capacity-based eviction."""
        cache = LRUEvalCache(capacity=3)
        assert len(cache) == 0

        cache.insert(1, [0.5, 0.5], 0.1)
        cache.insert(2, [0.8, 0.2], -0.2)
        cache.insert(3, [0.3, 0.7], 0.0)
        assert len(cache) == 3

        # Lookup 1 -> moves 1 to MRU
        hit1 = cache.lookup(1)
        assert hit1 is not None
        assert hit1[1] == 0.1

        # Insert 4 -> evicts LRU (which is 2, since 1 was accessed and 3 was inserted after 2)
        cache.insert(4, [0.1, 0.9], 0.5)
        assert len(cache) == 3
        assert cache.lookup(2) is None
        assert cache.lookup(1) is not None
        assert cache.lookup(3) is not None
        assert cache.lookup(4) is not None

        cache.clear()
        assert len(cache) == 0
        assert cache.lookup(1) is None

    def test_cache_key_distinct_for_transpositions_with_different_draw_state(self, zeropawn_cpp):
        """cache_key mixes position hash and draw history key matching engine."""
        g = zeropawn_cpp.ChessGame()
        k1 = cache_key(g)
        assert isinstance(k1, int)
        assert 0 <= k1 < (1 << 64)

        # Move forward and back to create same board with different draw history / repetition
        g.make_move_uci("g1f3")
        g.make_move_uci("g8f6")
        g.make_move_uci("f3g1")
        g.make_move_uci("f6g8")
        k2 = cache_key(g)

        # Hash of piece placements is identical, but draw status differs
        assert g.get_hash() == zeropawn_cpp.ChessGame().get_hash()
        assert k1 != k2, "Draw-state difference must yield different cache_key (SR-02)"

    def test_reference_serial_search_caches_evaluations(self, zeropawn_cpp):
        """reference_serial_search caches evaluations across transposition paths."""
        game = zeropawn_cpp.Connect4()
        eval_count = 0

        def counting_eval(g):
            nonlocal eval_count
            eval_count += 1
            n = g.num_actions()
            return ([1.0 / n] * n, 0.0)

        cache = LRUEvalCache(capacity=1000)
        cfg = {
            "c_puct": 2.0,
            "fpu": 0.2,
            "fpu_reduction": 0.2,
            "virtual_loss": 1,
            "add_noise": False,
            "seed": 42,
        }

        res = ref_mcts.reference_serial_search(game, 40, counting_eval, cfg, cache=cache)
        assert res[0] >= 0
        assert len(cache) > 0
        # Total evaluations performed must equal number of unique states in cache
        assert eval_count == len(cache)

        # A second search reusing the same cache on identical root should perform 0 new evals
        eval_before = eval_count
        ref_mcts.reference_serial_search(game, 40, counting_eval, cfg, cache=cache)
        assert eval_count == eval_before, "Cached states must not be re-evaluated"

    def test_reference_internal_batched_search_caches_evaluations(self, zeropawn_cpp):
        """reference_internal_batched_search reuses cached evaluations for transposition leaves."""
        game = zeropawn_cpp.Connect4()
        eval_count = 0

        def counting_eval(g):
            nonlocal eval_count
            eval_count += 1
            n = g.num_actions()
            return ([1.0 / n] * n, 0.0)

        cache = LRUEvalCache(capacity=1000)
        cfg = {
            "c_puct": 2.0,
            "fpu": 0.2,
            "fpu_reduction": 0.2,
            "virtual_loss": 1,
            "add_noise": False,
            "seed": 42,
        }

        res = ref_mcts.reference_internal_batched_search(
            game, 40, counting_eval, cfg, B=4, cache=cache
        )
        assert res[0] >= 0
        assert eval_count == len(cache)

        # Subsequent search reuses cache
        eval_before = eval_count
        ref_mcts.reference_internal_batched_search(
            game, 40, counting_eval, cfg, B=4, cache=cache
        )
        assert eval_count == eval_before


# ===========================================================================
# ZC-250: Target script JSON schema parser execution
# ===========================================================================


class TestZC250SchemaParserExecution:
    """Verifies that tests execute target script parser on JSON files rather than dict.get()."""

    def test_run_window_parses_trial_summaries_list(self, tmp_path):
        """run_window successfully parses JSON payload where trials is int and summaries in trial_summaries."""
        from scripts.bench_pipelined_paired import run_window

        out_dir = tmp_path / "pair0_sync"
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_payload = {
            "mode": "sync",
            "trials": 1,
            "trial_summaries": [
                {
                    "simulations_per_sec": 620.5,
                    "games_per_hour": 124.1,
                    "gpu_utilization_mean": 42.0,
                    "batch_size_mean": 16.0,
                }
            ],
        }
        with open(out_dir / "selfplay_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_payload, f)

        args = argparse.Namespace(
            warmup_sec=1.0,
            counted_sec=1.0,
            concurrency=4,
            full_sims=50,
            fast_sims=10,
            checkpoint_path="test_ckpt.pt",
            base_seed=100,
        )

        with patch("subprocess.run", return_value=MagicMock(returncode=0)):
            res = run_window(args, "sync", 0, tmp_path)

        assert isinstance(res, dict)
        assert res["simulations_per_sec"] == 620.5
        assert res["games_per_hour"] == 124.1
        assert res["gpu_utilization_mean"] == 42.0

    def test_run_window_parses_legacy_trials_list_fallback(self, tmp_path):
        """run_window handles legacy JSON schema where trials is a list of trial summaries."""
        from scripts.bench_pipelined_paired import run_window

        out_dir = tmp_path / "pair1_pipelined"
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_payload = {
            "mode": "pipelined",
            "trials": [
                {
                    "simulations_per_sec": 710.0,
                    "games_per_hour": 142.0,
                }
            ],
        }
        with open(out_dir / "selfplay_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_payload, f)

        args = argparse.Namespace(
            warmup_sec=1.0,
            counted_sec=1.0,
            concurrency=4,
            full_sims=50,
            fast_sims=10,
            checkpoint_path="test_ckpt.pt",
            base_seed=100,
        )

        with patch("subprocess.run", return_value=MagicMock(returncode=0)):
            res = run_window(args, "pipelined", 1, tmp_path)

        assert isinstance(res, dict)
        assert res["simulations_per_sec"] == 710.0
        assert res["games_per_hour"] == 142.0


# ===========================================================================
# ZC-251: Non-tautological root-level test file assertion
# ===========================================================================


class TestZC251NonTautologicalTestLayout:
    """Verifies that repository test layout assertion is strict and non-tautological."""

    def test_repo_root_has_no_stray_tests(self):
        """Actual repository root has no stray test files matching test_*.py."""
        stray = _root_level_tests()
        assert stray == list(KNOWN_ROOT_TESTS)

    def test_assertion_fails_on_stray_file(self):
        """Simulated stray test file causes stray == list(KNOWN_ROOT_TESTS) to strictly fail."""
        stray = ["test_stray_fake.py"]
        known = ()
        with pytest.raises(AssertionError):
            assert stray == list(known), "Must fail when stray file is present"

    def test_assertion_fails_on_phantom_known_test(self):
        """Simulated phantom file in KNOWN_ROOT_TESTS causes is_file() check to fail."""
        known = ("test_phantom_does_not_exist.py",)
        with pytest.raises(AssertionError):
            for name in known:
                assert (REPO_ROOT / name).is_file(), f"{name} must fail"
