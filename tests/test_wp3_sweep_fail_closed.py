"""WP3 regression tests (S17-F05): the MCTS sweep scripts must fail closed on
a missing/invalid checkpoint instead of silently benchmarking randomized
weights.

benchmark_batch_sweep / benchmark_concurrency_sweep / benchmark_verification
used to print "using randomized weights" and continue, while still recording
best_action / root_value / solve_rate into their JSON reports as if
meaningful — silently corrupting tuning decisions. The runs below exercise
each script's REAL main() up to (and including) the checkpoint gate; the
fail-fast happens before any benchmark work starts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import scripts.benchmark_batch_sweep as batch_sweep  # noqa: E402
import scripts.benchmark_concurrency_sweep as concurrency_sweep  # noqa: E402
import scripts.benchmark_verification as verification  # noqa: E402

_CASES = [
    (batch_sweep, "benchmark_batch_sweep"),
    (concurrency_sweep, "benchmark_concurrency_sweep"),
    (verification, "benchmark_verification"),
]


def _run_main(monkeypatch, module, argv):
    monkeypatch.setattr(sys, "argv", ["prog"] + argv)
    module.main()


@pytest.mark.parametrize("module,name", _CASES, ids=[n for _, n in _CASES])
def test_missing_checkpoint_fails_closed(monkeypatch, tmp_path, module, name):
    missing = tmp_path / "no_such_checkpoint.pt"
    with pytest.raises(SystemExit, match="refusing to benchmark randomized weights"):
        _run_main(monkeypatch, module, ["--checkpoint", str(missing)])


@pytest.mark.parametrize("module,name", _CASES, ids=[n for _, n in _CASES])
def test_invalid_checkpoint_fails_closed(monkeypatch, tmp_path, module, name):
    garbage = tmp_path / "garbage.pt"
    garbage.write_bytes(b"not a torch checkpoint")
    with pytest.raises(SystemExit, match="Failed loading checkpoint"):
        _run_main(monkeypatch, module, ["--checkpoint", str(garbage)])


@pytest.mark.parametrize("module,name,downstream", [
    (batch_sweep, "benchmark_batch_sweep", "benchmark_pure_inference"),
    (concurrency_sweep, "benchmark_concurrency_sweep", "benchmark_selfplay_concurrency"),
    (verification, "benchmark_verification", "benchmark_equal_simulations"),
], ids=["benchmark_batch_sweep", "benchmark_concurrency_sweep", "benchmark_verification"])
def test_valid_checkpoint_loads_and_runs(monkeypatch, tmp_path, module, name, downstream):
    """A valid trainer-format checkpoint loads; the sentinel raised by the
    (patched) first benchmark proves main() got PAST the fail-closed gate."""
    from python.model.chess_net import ChessNet

    ckpt = tmp_path / "valid.pt"
    net = ChessNet(num_blocks=12, num_filters=128)
    torch.save({"model": net.state_dict(), "num_blocks": 12, "num_filters": 128}, ckpt)

    sentinel = RuntimeError(f"{name}-reached-benchmarks")

    def _fail(*args, **kwargs):
        raise sentinel

    monkeypatch.setattr(module, downstream, _fail)
    with pytest.raises(RuntimeError, match="reached-benchmarks"):
        _run_main(monkeypatch, module, ["--checkpoint", str(ckpt)])
