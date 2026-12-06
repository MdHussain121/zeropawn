"""Regression tests for audit finding S16-F01 (WP1).

``Phase4Orchestrator.__init__`` used to do ``Path(stockfish_path)`` with the
ctor default ``stockfish_path=None``; ``Path(None)`` raises ``TypeError``, so
every standalone ``python scripts/run_phase4_rl.py ...`` invocation died in the
constructor before any work. ``main()`` never passed a stockfish path and
``build_parser()`` defined no ``--stockfish-path`` flag.

Contract under test:
- constructing the orchestrator without an explicit Stockfish path must not
  raise, and ``self.stockfish_path`` must stay ``None`` so ``MatchRunner`` /
  ``StockfishPlayer`` performs its own default resolution
  (``get_default_stockfish_path``) exactly as designed;
- the CLI must expose ``--stockfish-path`` and forward it to the orchestrator.

The tests drive the REAL constructor and the REAL ``main()`` wiring; only the
heavy downstream components (inference server, worker, trainer, replay buffer,
puzzle loader) are replaced with lightweight fakes, since the defect fires long
before any of them is used.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import scripts.run_phase4_rl as p4


class _FakeServer:
    """Minimal stand-in for InferenceServer (tiny real model for the trainer hop)."""

    def __init__(self, checkpoint_path=None, device=None, max_batch_size=None, use_bfloat16=False):
        from python.model.chess_net import ChessNet

        self.model = ChessNet(num_blocks=2, num_filters=16)
        self.model_version = 0


class _FakeClient:
    def __init__(self, server):
        self.server = server


class _FakeMetrics:
    def __init__(self, log_dir=None, csv_path=None, inference_server=None):
        self.run_id = ""


class _FakeWorker:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _FakeTrainer:
    def __init__(self, **kwargs):
        self.run_metadata = {"config": {}}
        self.step_num = 0

    def save_checkpoint(self, path, **kwargs):
        pass


class _FakeBuffer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


@pytest.fixture
def light_ctor(monkeypatch, tmp_path):
    """Let the real constructor run with cheap stand-ins for heavy components."""
    monkeypatch.setattr(p4, "InferenceServer", _FakeServer)
    monkeypatch.setattr(p4, "DirectInferenceClient", _FakeClient)
    monkeypatch.setattr(p4, "MetricsTracker", _FakeMetrics)
    monkeypatch.setattr(p4, "SelfPlayWorker", _FakeWorker)
    monkeypatch.setattr(p4, "RLTrainer", _FakeTrainer)
    monkeypatch.setattr(p4, "ReplayBuffer", _FakeBuffer)
    monkeypatch.setattr(p4, "load_puzzles", lambda path: [])
    # Run from a scratch cwd so repo-relative data candidates never interfere.
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _build(tmp_path: Path, **overrides) -> p4.Phase4Orchestrator:
    kwargs = dict(
        max_hours=0.01,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
        base_checkpoint="none",  # random init; skips registry warm-start validation
        buffer_capacity=1000,
        # The scratch cwd has no certified eval puzzle set; the certification
        # gate is orthogonal to this finding, so bypass it explicitly.
        allow_uncertified_eval=True,
    )
    kwargs.update(overrides)
    return p4.Phase4Orchestrator(**kwargs)


def test_ctor_without_stockfish_path_does_not_raise(light_ctor, tmp_path):
    """S16-F01: Path(None) used to kill every standalone launch in __init__."""
    orch = _build(tmp_path)
    # None must be preserved so MatchRunner/StockfishPlayer resolves the
    # default binary (get_default_stockfish_path) as designed.
    assert orch.stockfish_path is None


def test_ctor_with_explicit_stockfish_path_uses_it(light_ctor, tmp_path):
    sf = tmp_path / "tools" / "stockfish.exe"
    sf.parent.mkdir(parents=True)
    sf.write_bytes(b"")
    orch = _build(tmp_path, stockfish_path=str(sf))
    assert Path(orch.stockfish_path) == sf


class _Recorder:
    """Captures the kwargs main() forwards to the orchestrator."""

    last_kwargs: dict = {}

    def __init__(self, **kwargs):
        _Recorder.last_kwargs = kwargs

    def run(self):
        return 0

    def shutdown(self):
        pass


def test_main_exposes_and_forwards_stockfish_path(monkeypatch, tmp_path):
    """build_parser() used to define no --stockfish-path flag (S16-F01)."""
    monkeypatch.setattr(p4, "Phase4Orchestrator", _Recorder)
    monkeypatch.chdir(tmp_path)
    for extra in ([], ["--test-verify"]):
        _Recorder.last_kwargs = {}
        monkeypatch.setattr(
            sys, "argv", ["prog", "--stockfish-path", "tools/sf.exe", *extra]
        )
        with pytest.raises(SystemExit) as exc:
            p4.main()
        assert exc.value.code == 0
        assert _Recorder.last_kwargs.get("stockfish_path") == "tools/sf.exe", (
            f"main() must forward --stockfish-path (argv={extra})"
        )


def test_main_default_leaves_stockfish_path_unset(monkeypatch, tmp_path):
    """Without the flag, main() must not invent a path: None keeps the
    MatchRunner default-resolution contract intact."""
    monkeypatch.setattr(p4, "Phase4Orchestrator", _Recorder)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["prog", "--test-verify"])
    with pytest.raises(SystemExit) as exc:
        p4.main()
    assert exc.value.code == 0
    assert _Recorder.last_kwargs.get("stockfish_path") is None
