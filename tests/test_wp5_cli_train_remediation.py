"""Regression tests for WP5 medium findings (S03, S04, S08, S09)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


# ---------------------------------------------------------------------------
# S03-F05: --print-resolved and top-level exception handler must not write
# Rich UI / ANSI decor to stdout when running in PROTOCOL mode (uci).
# ---------------------------------------------------------------------------


def test_s03_f05_uci_print_resolved_does_not_pollute_stdout(monkeypatch, capsys):
    from python.cli import main as cli_main
    from python.cli import commands_uci
    from python.cli.output_context import OutputMode, set_output_mode

    monkeypatch.setattr(commands_uci, "run_uci", lambda args: 0)
    try:
        rc = cli_main.main(["--print-resolved", "uci"])
    finally:
        set_output_mode(OutputMode.PLAIN)

    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out == "", f"Unexpected stdout in PROTOCOL mode: {captured.out!r}"


def test_s03_f05_uci_exception_writes_to_stderr_not_stdout(monkeypatch, capsys):
    from python.cli import main as cli_main
    from python.cli import commands_uci
    from python.cli.output_context import OutputMode, set_output_mode

    def _boom(args):
        raise RuntimeError("boom-uci")

    monkeypatch.setattr(commands_uci, "run_uci", _boom)
    try:
        rc = cli_main.main(["uci"])
    finally:
        set_output_mode(OutputMode.PLAIN)

    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == "", f"Unexpected stdout on UCI error: {captured.out!r}"
    assert "boom-uci" in captured.err


# ---------------------------------------------------------------------------
# S03-F07: load_config_file must validate that data['settings'] is a dict
# and warn + return {} when it is not.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_settings", [[1, 2], "not-a-dict", 42, None])
def test_s03_f07_load_config_file_non_dict_settings_non_fatal(tmp_path: Path, capsys, bad_settings):
    from python.cli.config import get_config_option, load_config_file

    cfg = tmp_path / "bad_settings.json"
    cfg.write_text(json.dumps({"settings": bad_settings}), encoding="utf-8")

    loaded = load_config_file(cfg)
    assert loaded == {}
    err = capsys.readouterr().err
    assert "settings" in err.lower()

    # Downstream get_config_option must not crash with AttributeError
    val = get_config_option("mcts.simulations", config_path=cfg)
    assert val is not None


# ---------------------------------------------------------------------------
# S04-F04: run_training must fail early via _fail when resolve_stockfish(None)
# returns None, instead of falling back to nonexistent tools/stockfish.exe.
# ---------------------------------------------------------------------------


def test_s04_f04_run_training_fails_when_stockfish_missing(monkeypatch, tmp_path: Path, capsys):
    from python.cli import commands_train
    import scripts.run_phase4_rl as p4

    monkeypatch.setattr(commands_train, "resolve_stockfish", lambda path: None)
    monkeypatch.setattr(
        "python.hardware.detector.detect_hardware",
        lambda: SimpleNamespace(
            device_type="cpu",
            cpu_cores=4,
            ram_gb=8.0,
            gpu_name="none",
            vram_gb=0.0,
        ),
    )
    monkeypatch.setattr(
        "python.hardware.recommender.recommend_configuration",
        lambda *a, **kw: SimpleNamespace(
            train_device="cpu",
            infer_device="cpu",
            batch_size=64,
            concurrent_games=1,
            mcts_simulations=32,
            summary_table=lambda: [],
        ),
    )

    def _should_not_reach_orchestrator(*args, **kwargs):
        raise AssertionError("Phase4Orchestrator must not be constructed when Stockfish is missing")

    monkeypatch.setattr(p4, "Phase4Orchestrator", _should_not_reach_orchestrator)

    args = SimpleNamespace(
        train_subcommand=None,
        supervised=False,
        mode="rl",
        checkpoint=None,
        random_init=True,
        resume=None,
        max_hours=0.1,
        eval_interval_sec=60,
        concurrent_games=1,
        buffer_capacity=10_000,
        device="cpu",
        train_device="cpu",
        infer_device="cpu",
        calibrate=False,
        verify=False,
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
        tablebase_path=None,
        tablebase_max_pieces=5,
        max_wait_ms=1.0,
        watchdog_rss_gb=7.5,
        watchdog_free_ram_gb=2.0,
        mlh_weight=0.0,
    )

    rc = commands_train.run_training(args)
    assert rc == 1
    captured = capsys.readouterr()
    combined = (captured.out + "\n" + captured.err).lower()
    assert "stockfish" in combined


# ---------------------------------------------------------------------------
# S04-F08: --max-wait-ms help text must reflect that the flag is live.
# ---------------------------------------------------------------------------


def test_s04_f08_max_wait_ms_help_is_accurate():
    import argparse
    from python.cli import commands_train

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    commands_train.register_parser(sub)
    train_parser = sub.choices["train"]
    action = next(a for a in train_parser._actions if "--max-wait-ms" in a.option_strings)
    help_text = (action.help or "").lower()
    assert "ignored" not in help_text
    assert "no-op" not in help_text
    assert "wait" in help_text


# ---------------------------------------------------------------------------
# S04-F22: run_manual_add must reject empty/whitespace solution without
# IndexError and validate all solution moves sequentially.
# ---------------------------------------------------------------------------


def test_s04_f22_manual_add_rejects_whitespace_solution(tmp_path: Path):
    from python.cli import commands_add_puzzles

    out_csv = tmp_path / "custom_puzzles.csv"
    args = SimpleNamespace(
        fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        opponent_move="e2e4",
        solution="   ",
        rating=1500,
        themes="manual",
        id="test_ws",
        target_file=str(out_csv),
    )
    rc = commands_add_puzzles.run_manual_add(args)
    assert rc == 1
    assert not out_csv.exists()


def test_s04_f22_manual_add_validates_all_solution_moves(tmp_path: Path):
    from python.cli import commands_add_puzzles

    out_csv = tmp_path / "custom_puzzles.csv"
    args = SimpleNamespace(
        fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        opponent_move="e2e4",
        solution="e7e5 a1a8",  # e7e5 is legal, a1a8 is illegal for White
        rating=1500,
        themes="manual",
        id="test_multi",
        target_file=str(out_csv),
    )
    rc = commands_add_puzzles.run_manual_add(args)
    assert rc == 1
    assert not out_csv.exists()



# ---------------------------------------------------------------------------
# S08-F03: Legacy SHM serving loop must retry predict_batch once after
# emptying CUDA cache on OOM before failing pending/queued requests.
# ---------------------------------------------------------------------------


def test_s08_f03_shm_loop_retries_once_after_cuda_oom(monkeypatch):
    import queue
    import threading
    import numpy as np
    from python.selfplay import inference_server as inf_mod

    class _FakeShmPool:
        def __init__(self, capacity=4, **kwargs):
            self.inputs = np.zeros((capacity, 119, 8, 8), dtype=np.float32)
            self.policy = np.zeros((capacity, 4672), dtype=np.float32)
            self.wdl = np.zeros((capacity, 3), dtype=np.float32)
            self.versions = np.zeros((capacity,), dtype=np.int32)
            self.req_ids = np.zeros((capacity,), dtype=np.int64)
            self.arrays = {}
            self.is_creator = False

        def close(self):
            pass

    created_pools = []

    def _make_pool(*args, **kwargs):
        p = _FakeShmPool(capacity=kwargs.get("capacity", 4))
        created_pools.append(p)
        return p

    call_count = {"n": 0}

    class _FakeServer:
        def __init__(self, **kwargs):
            pass

        def predict_batch(self, batch_inputs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            n = batch_inputs.shape[0]
            return (
                np.ones((n, 4672), dtype=np.float32),
                np.ones((n, 3), dtype=np.float32),
                7,
            )

    monkeypatch.setattr(inf_mod, "SharedMemoryPool", _make_pool)
    monkeypatch.setattr(inf_mod, "InferenceServer", _FakeServer)

    req_q = queue.Queue()
    req_q.put((0, [0, 1], 42))
    ev0 = threading.Event()
    stop_ev = threading.Event()

    def _stop_after_worker_or_timeout():
        ev0.wait(timeout=2.0)
        stop_ev.set()
        req_q.put("STOP")

    stopper = threading.Thread(target=_stop_after_worker_or_timeout, daemon=True)
    stopper.start()

    inf_mod.run_inference_server_process(
        shm_pool_prefix="test_s08_f03",
        capacity=4,
        in_channels=119,
        height=8,
        width=8,
        num_actions=4672,
        request_queue=req_q,
        worker_events={0: ev0},
        stop_event=stop_ev,
        min_batch_size=1,
        max_batch_size=4,
        max_wait_ms=1.0,
        device="cpu",
    )

    assert call_count["n"] == 2
    assert ev0.is_set()
    pool = created_pools[0]
    assert list(pool.versions[:2]) == [7, 7]


# ---------------------------------------------------------------------------
# S08-F04: MetricsTracker.compute_metrics must not hold self._lock while
# calling query_gpu_metrics().
# ---------------------------------------------------------------------------


def test_s08_f04_compute_metrics_does_not_hold_lock_during_gpu_query(monkeypatch, tmp_path: Path):
    import threading
    from python.selfplay import metrics as metrics_mod

    tracker = metrics_mod.MetricsTracker(log_dir=tmp_path)
    lock_acquired_from_other_thread = []

    def _fake_query_gpu():
        def _probe():
            got = tracker._lock.acquire(blocking=False)
            lock_acquired_from_other_thread.append(got)
            if got:
                tracker._lock.release()

        t = threading.Thread(target=_probe)
        t.start()
        t.join(timeout=2.0)
        return (50.0, 1024.0, 8192.0)

    monkeypatch.setattr(metrics_mod, "query_gpu_metrics", _fake_query_gpu)
    out = tracker.compute_metrics()
    assert out["gpu_utilization"] == 50.0
    assert lock_acquired_from_other_thread == [True], (
        "MetricsTracker._lock must not be held during query_gpu_metrics()"
    )


# ---------------------------------------------------------------------------
# S09-F01: RLTrainer must not treat an empty ReplayBuffer (len == 0) as None.
# ---------------------------------------------------------------------------


def test_s09_f01_empty_replay_buffer_still_binds_and_checks_dataset_receipt(tmp_path: Path, caplog):
    import logging
    from python.model.chess_net import ChessNet
    from python.train.train_rl import RLTrainer

    class _EmptyBuffer:
        def __init__(self, receipt):
            self.human_data_gate = SimpleNamespace(
                receipt=receipt,
                data_dir=tmp_path / "human_data",
                role=SimpleNamespace(name="games_wdl"),
                certified=True,
                masked_fraction=0.0,
                num_samples=0,
            )

        def __len__(self):
            return 0

        def get_rng_state(self):
            return {}

        def set_rng_state(self, state):
            pass

    model = ChessNet(num_blocks=1, num_filters=8)
    buf_a = _EmptyBuffer({"dataset_id": "human_a", "version": 1})
    assert not bool(buf_a), "Precondition: empty buffer must be falsy"

    trainer_a = RLTrainer(
        model=model,
        replay_buffer=buf_a,
        device="cpu",
        checkpoint_dir=str(tmp_path / "ckpts"),
    )
    ckpt_path = tmp_path / "ckpts" / "test_s09_f01.pt"
    trainer_a.save_checkpoint(ckpt_path)

    # Now load into a trainer with an empty buffer gated against a different receipt
    buf_b = _EmptyBuffer({"dataset_id": "human_b", "version": 2})
    trainer_b = RLTrainer(
        model=ChessNet(num_blocks=1, num_filters=8),
        replay_buffer=buf_b,
        device="cpu",
        checkpoint_dir=str(tmp_path / "ckpts"),
    )
    with caplog.at_level(logging.WARNING):
        trainer_b.load_checkpoint(ckpt_path)

    assert "DATASET-MISMATCH" in caplog.text
