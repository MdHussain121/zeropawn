"""Regression tests for audit finding S16-F15 (WP1).

Flag-plumbing gaps in the phase-4 launcher's own CLI:
- ``--stockfish-path`` / ``--human-data-dir`` / ``--puzzle-csv-path`` /
  ``--openings-path`` are orchestrator ctor parameters with sensible defaults
  but had no argparse flags, so the standalone CLI could not redirect any of
  them (the missing stockfish flag is what makes S16-F01 fatal);
- the eval-puzzle fallback chain ended in ``tactics_train_300k.csv`` — a
  TRAINING tactics file — so with ``--allow-uncertified-eval`` a run could
  silently evaluate on training data and report contaminated solve rates;
- ``--eval-sims`` help claimed "default: 400" while the real default is
  ``None`` (400 only in normal mode, 10 in --test-verify).

The tests drive the REAL parser, the REAL ``main()`` wiring and the REAL
constructor path-resolution code; only heavy downstream components (inference
server, worker, trainer, replay buffer, puzzle loader) are faked.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import scripts.run_phase4_rl as p4


class _FakeServer:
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
    # Scratch cwd: repo-relative candidates never interfere with the fallback
    # chain test; _repo_root is patched separately where the chain under test
    # must be fully controlled.
    monkeypatch.chdir(tmp_path)
    return tmp_path


# ── 1. The four path flags exist on the parser ────────────────────────────────


def test_parser_exposes_the_four_path_flags():
    parser = p4.build_parser()
    args = parser.parse_args(
        [
            "--stockfish-path",
            "tools/sf.exe",
            "--human-data-dir",
            "data/human_train",
            "--puzzle-csv-path",
            "data/puzzles/my_eval.csv",
            "--openings-path",
            "data/openings/my_openings.epd",
        ]
    )
    assert args.stockfish_path == "tools/sf.exe"
    assert args.human_data_dir == "data/human_train"
    assert args.puzzle_csv_path == "data/puzzles/my_eval.csv"
    assert args.openings_path == "data/openings/my_openings.epd"


class _Recorder:
    """Captures the kwargs main() forwards to the orchestrator."""

    last_kwargs: dict = {}

    def __init__(self, **kwargs):
        _Recorder.last_kwargs = kwargs

    def run(self):
        return 0

    def shutdown(self):
        pass


@pytest.mark.parametrize("extra", [[], ["--test-verify"]], ids=["normal", "verify"])
def test_main_forwards_all_four_path_flags(monkeypatch, tmp_path, extra):
    """main() must wire every new flag into BOTH construction sites."""
    monkeypatch.setattr(p4, "Phase4Orchestrator", _Recorder)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--stockfish-path",
            "tools/sf.exe",
            "--human-data-dir",
            "data/human_train",
            "--puzzle-csv-path",
            "data/puzzles/my_eval.csv",
            "--openings-path",
            "data/openings/my_openings.epd",
            *extra,
        ],
    )
    with pytest.raises(SystemExit) as exc:
        p4.main()
    assert exc.value.code == 0
    kw = _Recorder.last_kwargs
    assert kw.get("stockfish_path") == "tools/sf.exe"
    assert kw.get("human_data_dir") == "data/human_train"
    assert kw.get("puzzle_csv_path") == "data/puzzles/my_eval.csv"
    assert kw.get("openings_path") == "data/openings/my_openings.epd"


def test_main_default_human_data_dir_preserved(monkeypatch, tmp_path):
    """Without --human-data-dir, main() must reproduce the ctor's smart default
    (dataset_training/train when present, else dataset_scaled/train) instead of
    passing None — passing None would silently disable the human mix."""
    monkeypatch.setattr(p4, "Phase4Orchestrator", _Recorder)
    human_dir = tmp_path / "data" / "dataset_training" / "train"
    human_dir.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["prog", "--test-verify"])
    with pytest.raises(SystemExit) as exc:
        p4.main()
    assert exc.value.code == 0
    # The helper returns the same literal the ctor default uses (forward slashes).
    assert _Recorder.last_kwargs.get("human_data_dir") == "data/dataset_training/train"


# ── 2. Eval-puzzle fallback chain must never land on a training CSV ──────────


def test_eval_fallback_chain_never_selects_training_csv(light_ctor, monkeypatch, tmp_path):
    """S16-F15: the fallback chain ended in tactics_train_300k.csv, so with
    --allow-uncertified-eval a run could silently evaluate on training data.
    When only that training file exists, the chain must find nothing and the
    orchestrator must keep the operator-requested path (which then fails loudly
    at eval/load time) instead of resolving to the contaminated set."""
    # Only the TRAINING tactics CSV exists anywhere the chain looks.
    train_csv = tmp_path / "data" / "puzzles" / "tactics_train_300k.csv"
    train_csv.parent.mkdir(parents=True)
    train_csv.write_text("FEN,Move\n", encoding="utf-8")
    # Point the module's repo-root at the scratch dir so every fallback
    # candidate (including _repo_root-qualified ones) resolves under tmp_path.
    monkeypatch.setattr(p4, "_repo_root", tmp_path)

    requested = "data/puzzles/eval_certified_1200_1800.csv"
    orch = None
    # Reproduce the ctor body's puzzle resolution without the full ctor: the
    # full ctor is driven below via the light fixture when possible.
    orch = _build_orchestrator(
        tmp_path,
        puzzle_csv_path=requested,
        allow_uncertified_eval=True,
    )
    resolved = Path(str(orch.puzzle_csv_path))
    assert "tactics_train_300k" not in resolved.name.replace("\\", "/"), (
        f"eval fallback resolved to the TRAINING tactics file: {resolved}"
    )
    # The operator-requested (certified) path is preserved as-is.
    assert resolved == Path(requested)


def _build_orchestrator(tmp_path: Path, **overrides) -> p4.Phase4Orchestrator:
    kwargs = dict(
        max_hours=0.01,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
        base_checkpoint="none",
        buffer_capacity=1000,
        allow_uncertified_eval=True,
    )
    kwargs.update(overrides)
    return p4.Phase4Orchestrator(**kwargs)


# ── 3. --eval-sims help must state the real (mode-dependent) default ─────────


def test_eval_sims_help_does_not_claim_a_bare_400_default():
    parser = p4.build_parser()
    action = next(a for a in parser._actions if "--eval-sims" in a.option_strings)
    assert action.default is None, "actual default is None (mode-dependent resolution)"
    help_text = action.help or ""
    # The stale claim "(default: 400)" must be gone...
    assert "default: 400" not in help_text
    # ...and the real semantics must be documented (unset -> mode decides).
    assert "400" in help_text
    assert "test-verify" in help_text or "verify" in help_text
    assert action.default is None or "unset" in help_text.lower()
