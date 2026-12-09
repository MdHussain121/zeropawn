"""Tests for Stockfish evaluation, WDL calibration, target blending, and process safety."""

import os
import math
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from python.cli.common import resolve_stockfish, get_default_stockfish_path
from python.data.stockfish_eval import (
    DEFAULT_STOCKFISH_PATH,
    StockfishEvaluator,
    centipawns_to_wdl,
    blend_targets,
)


def test_zc053_stockfish_path_env_and_external(tmp_path: Path):
    """ZC-053: Verify STOCKFISH_PATH override and support for external binaries."""
    # Create a dummy external executable
    fake_engine = tmp_path / "custom_stockfish.exe"
    fake_engine.write_text("fake binary")

    # 1. Direct external path passed to resolve_stockfish
    resolved = resolve_stockfish(fake_engine)
    assert resolved == fake_engine.resolve()

    # 2. STOCKFISH_PATH environment variable override
    with patch.dict(os.environ, {"STOCKFISH_PATH": str(fake_engine)}):
        resolved_env = resolve_stockfish()
        assert resolved_env == fake_engine.resolve()

        default_env = get_default_stockfish_path()
        assert default_env == fake_engine.resolve()


def test_zc068_centipawns_to_wdl_draw_rate():
    """ZC-068: Invariant - centipawn to WDL conversion allows draw probability to approach 1.0."""
    w0, d0, l0 = centipawns_to_wdl(0.0)
    assert math.isclose(w0 + d0 + l0, 1.0, rel_tol=1e-5)
    assert math.isclose(w0, l0, rel_tol=1e-5)
    # Calibrated draw rate at cp=0 must be high (~98%), NOT capped at 33.3%
    assert d0 > 0.90
    assert w0 < 0.05

    # Check symmetry
    w_pos, d_pos, l_pos = centipawns_to_wdl(300.0)
    w_neg, d_neg, l_neg = centipawns_to_wdl(-300.0)
    assert math.isclose(w_pos, l_neg, rel_tol=1e-5)
    assert math.isclose(l_pos, w_neg, rel_tol=1e-5)
    assert math.isclose(d_pos, d_neg, rel_tol=1e-5)
    assert w_pos > l_pos


def test_zc069_blend_targets_outcome_255_normalization():
    """ZC-069: Invariant - target probability distributions sum to 1.0 for sentinel outcome 255."""
    sf_wdl = (0.7, 0.2, 0.1)

    # Standard outcomes
    for outcome in (0, 1, 2):
        target = blend_targets(sf_wdl, outcome=outcome)
        assert math.isclose(float(target.sum()), 1.0, rel_tol=1e-5)

    # Sentinel outcome 255 (unknown/unlabelled game outcome)
    target_sentinel = blend_targets(sf_wdl, outcome=255)
    assert math.isclose(float(target_sentinel.sum()), 1.0, rel_tol=1e-5)
    assert np.allclose(target_sentinel, sf_wdl)


def test_zc067_crashed_stockfish_fast_exit():
    """ZC-067: Engine evaluators must detect process termination immediately without hanging."""
    # Create evaluator with mock process
    with patch.object(StockfishEvaluator, "_send_cmd"), patch.object(StockfishEvaluator, "_wait_for"):
        evaluator = StockfishEvaluator.__new__(StockfishEvaluator)
        evaluator.proc = MagicMock()
        evaluator._line_queue = MagicMock()
        evaluator._line_queue.empty.return_value = True

        # Process is dead (poll returns 1)
        evaluator.proc.poll.return_value = 1

        start = time.monotonic()
        # _readline should return None immediately rather than waiting 30 seconds
        res = evaluator._readline(timeout=30.0)
        elapsed = time.monotonic() - start

        assert res is None
        assert elapsed < 1.0

        # evaluate_fen should raise RuntimeError immediately
        with pytest.raises(RuntimeError, match="not running|terminated"):
            evaluator.evaluate_fen("8/8/8/8/8/8/8/8 w - - 0 1", timeout=30.0)


def test_zc064_stockfish_timeout_recovery():
    """ZC-064: Engine evaluation timeouts must flush pending stdout to prevent queue desync."""
    with patch.object(StockfishEvaluator, "_send_cmd") as mock_send, \
         patch.object(StockfishEvaluator, "_wait_for") as mock_wait:
        evaluator = StockfishEvaluator.__new__(StockfishEvaluator)
        evaluator.proc = MagicMock()
        evaluator.proc.poll.return_value = None  # alive
        evaluator._line_queue = MagicMock()

        # Simulate timeout: readline returns None
        with patch.object(evaluator, "_readline", return_value=None):
            with patch.object(evaluator, "recover_from_timeout") as mock_recover:
                with pytest.raises(TimeoutError):
                    evaluator.evaluate_fen("8/8/8/8/8/8/8/8 w - - 0 1", timeout=0.1)
                # recover_from_timeout must be called on timeout
                mock_recover.assert_called_once()


def test_hash_mb_wired_through_generate_value_targets_for_dataset(tmp_path, monkeypatch):
    """NEW-BUG (audit 2026-11-28 w4b-1): the Hash option must actually reach the
    engine — hash_mb is a real parameter of generate_value_targets_for_dataset,
    forwarded to StockfishEvaluator (never silently dropped at the CLI surface).
    """
    import inspect

    from python.data import stockfish_eval as se

    sig = inspect.signature(se.generate_value_targets_for_dataset)
    assert "hash_mb" in sig.parameters, "dataset-level function must expose hash_mb"
    sig_eval = inspect.signature(StockfishEvaluator.__init__)
    assert sig.parameters["hash_mb"].default == sig_eval.parameters["hash_mb"].default

    seen_hash_mb = []

    class _StopAfterInit(RuntimeError):
        pass

    class _FakeEval:
        def __init__(self, *args, hash_mb=None, **kwargs):
            seen_hash_mb.append(hash_mb)
            raise _StopAfterInit()

    import python.data.dataset as ds_mod

    class _FakeDS:
        outcomes = np.array([0], dtype=np.uint8)
        moves = np.array([0], dtype=np.int16)
        plies = np.array([0], dtype=np.int16)
        planes = np.zeros((1, 32, 8, 8), dtype=np.float32)

        def __len__(self):
            return 1

        def close(self):
            pass

    (tmp_path / "planes.bin").write_bytes(b"\x00" * (32 * 8 * 8 * 4))
    monkeypatch.setattr(ds_mod, "BinaryChessDataset", lambda *a, **k: _FakeDS())
    monkeypatch.setattr(se, "StockfishEvaluator", _FakeEval)
    with pytest.raises(_StopAfterInit):
        se.generate_value_targets_for_dataset(
            data_dir=tmp_path,
            stockfish_path="sf",
            hash_mb=512,
        )
    assert seen_hash_mb == [512]
