"""Unit tests for WP-L05 remediation (ZC-269, ZC-287, ZC-288, ZC-289, ZC-290, ZC-298)."""

from __future__ import annotations

import ast
import io
import math
import random
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from python import constants
import python.eval.batched as batched
from python.eval.stats import (
    agresti_caffo_elo_ci,
    delta_method_elo_ci,
    elo_ci,
    elo_confidence_interval,
)
from python.uci.time_management import SearchTimeManager, ThroughputKey
from python.uci.uci_engine import UCIEngine
from python.train.learn_from_mistakes import MistakeLearner
from python.model.chess_net import ChessNet


# ============================================================================
# ZC-269: Local constant redefinitions in batched.py
# ============================================================================


def test_zc269_batched_constants_imported_from_constants():
    """batched.py must import constants from python.constants rather than redefining."""
    assert batched.NUM_PLANES == constants.NUM_PLANES
    assert batched.STATE_SIZE == constants.STATE_SIZE
    assert batched.NUM_ACTIONS == constants.NUM_ACTIONS
    assert batched.BOARD_HW == constants.BOARD_SIZE

    # Inspect source AST to verify import from python.constants
    src_path = Path(batched.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    imported_constants = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "python.constants":
            for alias in node.names:
                imported_constants.add(alias.name)

    expected = {"NUM_PLANES", "BOARD_SIZE", "STATE_SIZE", "NUM_ACTIONS"}
    assert expected.issubset(imported_constants), (
        f"batched.py must import {expected} from python.constants, got {imported_constants}"
    )


# ============================================================================
# ZC-287: Accurate docstring in scripts/learn_from_mistakes.py
# ============================================================================


def test_zc287_learn_from_mistakes_docstring_accurate():
    """Docstring in scripts/learn_from_mistakes.py must accurately describe the CLI tool."""
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "learn_from_mistakes.py"
    content = script_path.read_text(encoding="utf-8")
    tree = ast.parse(content)
    docstring = ast.get_docstring(tree)

    assert docstring is not None
    # Must NOT claim disjoint code or deprecated status
    assert "share no code" not in docstring
    assert "LEGACY/DEV variant" not in docstring

    # Must describe actual capabilities and connection to MistakeLearner
    assert "MistakeLearner" in docstring
    assert "python.train.learn_from_mistakes" in docstring
    assert "puzzles learn" in docstring
    assert "Curriculum" in docstring or "curriculum" in docstring
    assert "--sweet-spot" in docstring


# ============================================================================
# ZC-288: elo_ci uses passed z parameter
# ============================================================================


def test_zc288_elo_ci_uses_z_parameter():
    """elo_ci and agresti_caffo_elo_ci must use the passed z parameter to scale interval width."""
    wins, draws, losses = 50, 20, 30

    lo_1, hi_1 = elo_ci(wins, draws, losses, z=1.0)
    lo_default, hi_default = elo_ci(wins, draws, losses)
    lo_wide, hi_wide = elo_ci(wins, draws, losses, z=2.576)

    assert lo_1 is not None and hi_1 is not None
    assert lo_default is not None and hi_default is not None
    assert lo_wide is not None and hi_wide is not None

    width_1 = hi_1 - lo_1
    width_default = hi_default - lo_default
    width_wide = hi_wide - lo_wide

    # Larger z must yield strictly wider confidence intervals
    assert width_1 < width_default < width_wide
    assert lo_wide < lo_default < lo_1
    assert hi_1 < hi_default < hi_wide


def test_zc288_agresti_caffo_elo_ci_explicit_z():
    """agresti_caffo_elo_ci directly accepts and respects z."""
    wins, draws, losses = 40, 10, 50

    lo_narrow, hi_narrow = agresti_caffo_elo_ci(wins, draws, losses, z=1.28)
    lo_wide, hi_wide = agresti_caffo_elo_ci(wins, draws, losses, z=3.0)

    assert (hi_wide - lo_wide) > (hi_narrow - lo_narrow)


def test_zc288_delta_method_elo_ci_explicit_z():
    """delta_method_elo_ci accepts and respects z."""
    wins, draws, losses = 40, 10, 50

    lo_narrow, hi_narrow = delta_method_elo_ci(wins, draws, losses, z=1.0)
    lo_wide, hi_wide = delta_method_elo_ci(wins, draws, losses, z=2.576)

    assert (hi_wide - lo_wide) > (hi_narrow - lo_narrow)


def test_zc288_elo_confidence_interval_passes_z():
    """elo_confidence_interval forwards z parameter to underlying estimator."""
    res_narrow = elo_confidence_interval(50, 20, 30, z=1.0)
    res_wide = elo_confidence_interval(50, 20, 30, z=2.576)

    width_narrow = res_narrow["hi"] - res_narrow["lo"]
    width_wide = res_wide["hi"] - res_wide["lo"]
    assert width_wide > width_narrow


# ============================================================================
# ZC-289: Simulations option constrained to safe range
# ============================================================================


def test_zc289_simulations_option_clamped_to_safe_range():
    """setoption Simulations must clamp excessively large or small values."""
    engine = UCIEngine(device="cpu")

    # Excessive simulations clamped to max_nodes (default 25000)
    assert engine.handle_line("setoption name Simulations value 50000") is True
    assert engine.default_sims == 25000

    assert engine.handle_line("setoption name Simulations value 100000") is True
    assert engine.default_sims == 25000

    # Values <= 0 clamped to 1
    assert engine.handle_line("setoption name Simulations value 0") is True
    assert engine.default_sims == 1

    assert engine.handle_line("setoption name Simulations value -50") is True
    assert engine.default_sims == 1

    # Valid values accepted within range [1, 25000]
    assert engine.handle_line("setoption name Simulations value 1200") is True
    assert engine.default_sims == 1200

    # Non-integer value handled gracefully without corrupting default_sims
    assert engine.handle_line("setoption name Simulations value not_a_number") is True
    assert engine.default_sims == 1200


def test_zc289_simulations_advertised_range():
    """UCI option advertising must state safe spin bounds min 1 max 25000."""
    engine = UCIEngine(device="cpu")
    stdout_buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = stdout_buf
        assert engine.handle_line("uci") is True
        output = stdout_buf.getvalue()
        assert f"option name Simulations type spin default {engine.default_sims} min 1 max 25000" in output
    finally:
        sys.stdout = old_stdout


# ============================================================================
# ZC-290: Reloading weights resets throughput EWMA
# ============================================================================


def test_zc290_search_time_manager_reset_throughput():
    """SearchTimeManager.reset_throughput() must clear all EWMA and sample history."""
    tm = SearchTimeManager()
    key = ThroughputKey("cpu", "serial", 1)

    tm.record(key, sims=500, elapsed_sec=1.0)
    assert tm.observed_rate(key) is not None
    assert tm.sample_count(key) == 1

    tm.reset_throughput()
    assert tm.observed_rate(key) is None
    assert tm.sample_count(key) == 0

    # Test reset() alias
    tm.record(key, sims=500, elapsed_sec=1.0)
    assert tm.sample_count(key) == 1
    tm.reset()
    assert tm.sample_count(key) == 0


def test_zc290_uci_engine_load_model_resets_throughput():
    """UCIEngine._load_model and setoption WeightsFile must reset throughput EWMA."""
    engine = UCIEngine(device="cpu")
    key = ThroughputKey("cpu", "serial", 1)

    # Simulate accumulated throughput measurements
    engine.time_manager.record(key, sims=600, elapsed_sec=1.0)
    assert engine.time_manager.observed_rate(key) is not None

    # Mock load_engine_model to return a dummy model
    dummy_model = MagicMock(spec=torch.nn.Module)
    dummy_model.eval = MagicMock()
    with patch("python.uci.uci_engine.load_engine_model", return_value=(dummy_model, {"blocks": 6})):
        assert engine._load_model("mock_model.pt") is True

    # Throughput EWMA must be cleared following model reload
    assert engine.time_manager.observed_rate(key) is None
    assert engine.time_manager.sample_count(key) == 0


# ============================================================================
# ZC-298: MistakeLearner seeds both numpy and torch RNGs
# ============================================================================


def test_zc298_mistake_learner_seeds_both_numpy_and_torch():
    """MistakeLearner with seed must seed python, numpy, and torch RNGs."""
    model = ChessNet(num_blocks=2, num_filters=32)

    # Initialize learner with seed 42
    learner1 = MistakeLearner(model=model, seed=42, device="cpu")
    py_rand1 = random.random()
    np_rand1 = np.random.rand()
    torch_rand1 = torch.rand(5)

    # Initialize learner with same seed 42
    learner2 = MistakeLearner(model=model, seed=42, device="cpu")
    py_rand2 = random.random()
    np_rand2 = np.random.rand()
    torch_rand2 = torch.rand(5)

    assert py_rand1 == py_rand2
    assert np_rand1 == np_rand2
    assert torch.equal(torch_rand1, torch_rand2)

    # Initialize learner with different seed 999
    learner3 = MistakeLearner(model=model, seed=999, device="cpu")
    py_rand3 = random.random()
    np_rand3 = np.random.rand()
    torch_rand3 = torch.rand(5)

    assert py_rand1 != py_rand3
    assert np_rand1 != np_rand3
    assert not torch.equal(torch_rand1, torch_rand3)
