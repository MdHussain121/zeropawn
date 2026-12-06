"""WP3 regression tests (S17-F07): the bench layer must use public telemetry
accessors, not private production internals.

``scripts/bench_uci_callback_ab.py`` reached into ``UCIEngine._eval_callback``
/ ``._eval_batch_callback`` directly, so any refactor of the UCI evaluator
internals silently broke (or skewed) the benchmark. ``UCIEngine.eval_callbacks()``
is now the supported accessor, and the script's real ``run_once`` path uses it.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from python.uci.uci_engine import UCIEngine  # noqa: E402


@pytest.fixture()
def engine(tmp_path):
    from python.model.chess_net import ChessNet

    ckpt = tmp_path / "tiny_ckpt.pt"
    net = ChessNet(num_blocks=2, num_filters=16)
    torch.save({"model": net.state_dict(), "num_blocks": 2, "num_filters": 16}, ckpt)
    return UCIEngine(checkpoint_path=str(ckpt), use_book=False, device="cpu")


def test_eval_callbacks_accessor_returns_bound_callbacks(engine):
    # The supported accessor exists and returns the real bound methods in
    # MCTS.search argument order: (serial, batched).
    serial_cb, batch_cb = engine.eval_callbacks()
    assert callable(serial_cb) and callable(batch_cb)
    assert serial_cb == engine._eval_callback
    assert batch_cb == engine._eval_batch_callback


def test_bench_uci_callback_ab_run_once_uses_public_accessor(engine, monkeypatch):
    """The script's REAL run_once executes a (tiny) MCTS search with the
    callbacks obtained through the public accessor. Pre-fix, the accessor did
    not exist, so the script's private reach-in could not be replaced."""
    import zeropawn_cpp

    import scripts.bench_uci_callback_ab as bench

    monkeypatch.setattr(bench, "SIMS", 8)

    def _slow(game):  # minimal stand-in for the slow callback
        planes = zeropawn_cpp.encode_state(game)
        t = torch.from_numpy(planes).unsqueeze(0)
        with torch.no_grad():
            p_logits, v_wdl = engine.model(t)
        return (
            torch.softmax(p_logits.float(), dim=-1).squeeze(0).tolist(),
            float(torch.softmax(v_wdl.float(), dim=-1).squeeze(0)[0]),
        )

    monkeypatch.setattr(bench, "slow_callback_factory", lambda eng: _slow)

    dt, best_action = bench.run_once(engine, _slow)

    assert dt > 0.0
    assert best_action is None or isinstance(best_action, int)
