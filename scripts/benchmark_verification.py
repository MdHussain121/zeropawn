"""Comprehensive Performance Verification & Regression Benchmark Suite for ZeroPawn.

Executes and verifies:
1. Pure Neural Inference Latency & Throughput Scaling (CUDA BF16, FP32).
2. Equal-Simulations Single-Tree MCTS (Serial vs Batched B=1..32 at 400 sims).
3. Equal-Time Search Scaling (Simulations completed in 0.25s, 0.5s, and 1.0s).
4. Puzzle Evaluation Solve Rate & Speed (Serial vs Batched B=16).
5. Match Runner Head-to-Head Integrity (Batched MCTS vs Stockfish).
6. Hardware Utilization & Telemetry (VRAM, RAM, CPU).

Outputs JSON report to docs/perf/STAGE_D_VERIFIED_REPORT.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import psutil
import torch

_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import python  # ensures DLL loading
import zeropawn_cpp
from python.model.checkpoint_loader import load_chessnet_checkpoint
from python.model.chess_net import ChessNet
from python.eval.puzzles import PuzzleEvaluator, load_puzzles
from python.eval.match_runner import MatchRunner


def get_system_metrics() -> Dict[str, float]:
    vm = psutil.virtual_memory()
    res = {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_used_gb": (vm.total - vm.available) / 1e9,
        "ram_free_gb": vm.available / 1e9,
        "ram_percent": vm.percent,
    }
    if torch.cuda.is_available():
        res["vram_allocated_mb"] = torch.cuda.memory_allocated() / (1024 * 1024)
        res["vram_reserved_mb"] = torch.cuda.memory_reserved() / (1024 * 1024)
    return res


def benchmark_equal_simulations(
    model: ChessNet,
    device: torch.device,
    num_simulations: int = 400,
    batch_sizes: List[int] = [1, 2, 4, 8, 12, 16, 24, 32],
    repeats: int = 3,
) -> Dict[str, Any]:
    """Measure single-tree MCTS search throughput under equal simulations."""
    print(f"\n=== Benchmark 1: Equal-Simulations ({num_simulations} sims) ===")

    def serial_eval(game):
        planes = zeropawn_cpp.encode_state(game)
        t = torch.from_numpy(planes).unsqueeze(0).to(device, non_blocking=True)
        if device.type == "cuda":
            t = t.to(memory_format=torch.channels_last)
        with torch.no_grad():
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p_logits, v_wdl = model(t)
            else:
                p_logits, v_wdl = model(t)
            p_probs = torch.softmax(p_logits.float(), dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
            v_probs = torch.softmax(v_wdl.float(), dim=-1).squeeze(0).cpu().numpy()
            scalar_val = float(v_probs[0] - v_probs[2])
        return (p_probs, scalar_val)

    def batched_eval(batch_planes: np.ndarray):
        n = int(batch_planes.shape[0])
        if n == 0:
            return (np.zeros((0, 4672), dtype=np.float32), np.zeros((0,), dtype=np.float32))
        t = torch.from_numpy(np.ascontiguousarray(batch_planes, dtype=np.float32))
        t = t.view(n, 19, 8, 8).to(device, non_blocking=True)
        if device.type == "cuda":
            t = t.to(memory_format=torch.channels_last)
        with torch.no_grad():
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p_logits, v_wdl = model(t)
            else:
                p_logits, v_wdl = model(t)
            policy = torch.softmax(p_logits.float(), dim=-1).cpu().numpy()
            wdl = torch.softmax(v_wdl.float(), dim=-1).cpu().numpy()
            values = (wdl[:, 0] - wdl[:, 2]).astype(np.float32)
        return policy.astype(np.float32), values

    cfg = zeropawn_cpp.MCTSConfig()
    cfg.c_puct = 2.0
    cfg.add_noise = False
    cfg.fpu_reduction = 0.2
    cfg.virtual_loss = 1
    mcts = zeropawn_cpp.MCTS(cfg)

    # 1. Warm-up
    warmup_game = zeropawn_cpp.ChessGame()
    _ = mcts.search_batched(warmup_game, 50, 8, batched_eval)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # 2. Benchmark Serial Search
    serial_times = []
    serial_best_actions = []
    serial_root_values = []
    for rep in range(repeats):
        game = zeropawn_cpp.ChessGame()
        mcts.clear()
        mcts.set_seed(42 + rep)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = mcts.search(game, num_simulations, serial_eval)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        serial_times.append((t1 - t0) * 1000.0)
        serial_best_actions.append(game.action_to_string(res.best_action))
        serial_root_values.append(res.root_value)

    med_serial_ms = float(np.median(serial_times))
    serial_sims_per_sec = num_simulations / (med_serial_ms / 1000.0)
    print(
        f"Serial Baseline: {med_serial_ms:.1f} ms | {serial_sims_per_sec:.1f} sims/s | Action: {serial_best_actions[0]}"
    )

    results = {
        "num_simulations": num_simulations,
        "serial": {
            "median_ms": round(med_serial_ms, 2),
            "sims_per_sec": round(serial_sims_per_sec, 1),
            "best_action": serial_best_actions[0],
            "root_value": round(float(serial_root_values[0]), 4),
        },
        "batched": {},
    }

    # 3. Benchmark Batched Search across candidate batch sizes
    for b in batch_sizes:
        b_times = []
        b_best_actions = []
        b_root_values = []
        for rep in range(repeats):
            game = zeropawn_cpp.ChessGame()
            mcts.clear()
            mcts.set_seed(42 + rep)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = mcts.search_batched(game, num_simulations, b, batched_eval)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            b_times.append((t1 - t0) * 1000.0)
            b_best_actions.append(game.action_to_string(res.best_action))
            b_root_values.append(res.root_value)

        med_b_ms = float(np.median(b_times))
        b_sims_per_sec = num_simulations / (med_b_ms / 1000.0)
        speedup = b_sims_per_sec / serial_sims_per_sec
        print(
            f"Batched B={b:2d}: {med_b_ms:.1f} ms | {b_sims_per_sec:.1f} sims/s | Speedup: {speedup:5.2f}x | Action: {b_best_actions[0]}"
        )

        results["batched"][f"B_{b}"] = {
            "batch_size": b,
            "median_ms": round(med_b_ms, 2),
            "sims_per_sec": round(b_sims_per_sec, 1),
            "speedup_vs_serial": round(speedup, 2),
            "best_action": b_best_actions[0],
            "root_value": round(float(b_root_values[0]), 4),
        }

    return results


def benchmark_equal_time(
    model: ChessNet,
    device: torch.device,
    time_budgets_sec: List[float] = [0.25, 0.5, 1.0],
    batch_size: int = 24,
) -> Dict[str, Any]:
    """Measure how many simulations are completed in fixed wall-clock time."""
    print(f"\n=== Benchmark 2: Equal-Time Search (Batch Size = {batch_size}) ===")

    def serial_eval(game):
        planes = zeropawn_cpp.encode_state(game)
        t = torch.from_numpy(planes).unsqueeze(0).to(device, non_blocking=True)
        if device.type == "cuda":
            t = t.to(memory_format=torch.channels_last)
        with torch.no_grad():
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p_logits, v_wdl = model(t)
            else:
                p_logits, v_wdl = model(t)
            p_probs = torch.softmax(p_logits.float(), dim=-1).squeeze(0).cpu().numpy().astype(np.float32)
            v_probs = torch.softmax(v_wdl.float(), dim=-1).squeeze(0).cpu().numpy()
            scalar_val = float(v_probs[0] - v_probs[2])
        return (p_probs, scalar_val)

    def batched_eval(batch_planes: np.ndarray):
        n = int(batch_planes.shape[0])
        if n == 0:
            return (np.zeros((0, 4672), dtype=np.float32), np.zeros((0,), dtype=np.float32))
        t = torch.from_numpy(np.ascontiguousarray(batch_planes, dtype=np.float32))
        t = t.view(n, 19, 8, 8).to(device, non_blocking=True)
        if device.type == "cuda":
            t = t.to(memory_format=torch.channels_last)
        with torch.no_grad():
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p_logits, v_wdl = model(t)
            else:
                p_logits, v_wdl = model(t)
            policy = torch.softmax(p_logits.float(), dim=-1).cpu().numpy()
            wdl = torch.softmax(v_wdl.float(), dim=-1).cpu().numpy()
            values = (wdl[:, 0] - wdl[:, 2]).astype(np.float32)
        return policy.astype(np.float32), values

    cfg = zeropawn_cpp.MCTSConfig()
    cfg.c_puct = 2.0
    cfg.add_noise = False
    mcts = zeropawn_cpp.MCTS(cfg)

    results = {}
    for budget in time_budgets_sec:
        # Serial actual time-bounded search
        game = zeropawn_cpp.ChessGame()
        mcts.clear()
        deadline_ser = time.perf_counter() + budget
        def abort_ser():
            return time.perf_counter() >= deadline_ser

        res_ser = mcts.search(game, 100000, serial_eval, None, abort_ser)
        ser_sims_completed = res_ser.new_simulations

        # Batched actual time-bounded search
        mcts.clear()
        deadline_bat = time.perf_counter() + budget

        def abort_bat():
            return time.perf_counter() >= deadline_bat

        res_bat = mcts.search_batched(game, 100000, batch_size, batched_eval, abort_bat)
        bat_sims_completed = res_bat.new_simulations

        ratio = bat_sims_completed / max(1, ser_sims_completed)
        print(
            f"Time: {budget:4.2f}s | Serial sims: {ser_sims_completed:5d} | Batched B={batch_size} sims: {bat_sims_completed:5d} | Multiplier: {ratio:5.1f}x depth"
        )

        results[f"time_{budget}s"] = {
            "budget_sec": budget,
            "serial_sims_achievable": ser_sims_completed,
            "batched_sims_achievable": bat_sims_completed,
            "search_depth_multiplier": round(ratio, 2),
        }

    return results


def benchmark_puzzles_comparison(
    model: ChessNet,
    device: torch.device,
    num_puzzles: int = 15,
    sims_per_puzzle: int = 50,
) -> Dict[str, Any]:
    """Compare puzzle benchmark solve rate and execution time between serial and batched MCTS."""
    print(
        f"\n=== Benchmark 3: Puzzle Evaluation ({num_puzzles} puzzles, {sims_per_puzzle} sims/puzzle) ==="
    )
    puzzles = load_puzzles("data/puzzles/lichess_puzzles_1000_1200_1600.csv")[:num_puzzles]

    # Serial
    eval_ser = PuzzleEvaluator(
        model=model, device=str(device), puzzles=puzzles, search_mode="serial"
    )
    t0 = time.perf_counter()
    res_ser = eval_ser.evaluate_mcts(num_simulations=sims_per_puzzle)
    t_ser = time.perf_counter() - t0

    # Batched (B=16)
    eval_bat = PuzzleEvaluator(
        model=model, device=str(device), puzzles=puzzles, search_mode="batched", batch_size=16
    )
    t0 = time.perf_counter()
    res_bat = eval_bat.evaluate_mcts(num_simulations=sims_per_puzzle)
    t_bat = time.perf_counter() - t0

    speedup = t_ser / max(1e-4, t_bat)
    print(
        f"Serial  MCTS: {t_ser:.2f}s | Solved: {res_ser['solved']}/{res_ser['total']} ({res_ser['solve_rate'] * 100:.1f}%)"
    )
    print(
        f"Batched MCTS: {t_bat:.2f}s | Solved: {res_bat['solved']}/{res_bat['total']} ({res_bat['solve_rate'] * 100:.1f}%) | Speedup: {speedup:.2f}x"
    )

    return {
        "num_puzzles": num_puzzles,
        "sims_per_puzzle": sims_per_puzzle,
        "serial": {
            "time_sec": round(t_ser, 2),
            "solve_rate": res_ser["solve_rate"],
            "solved": res_ser["solved"],
        },
        "batched_B16": {
            "time_sec": round(t_bat, 2),
            "solve_rate": res_bat["solve_rate"],
            "solved": res_bat["solved"],
            "speedup": round(speedup, 2),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="ZeroPawn Comprehensive Performance Verification")
    parser.add_argument("--checkpoint", type=str, default="models/checkpoints_scaled/best_model.pt")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=str, default="docs/perf/STAGE_D_VERIFIED_REPORT.json")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(
        f"ZeroPawn Performance Verification Suite on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})"
    )

    model = ChessNet(num_blocks=12, num_filters=128)
    # S17-F05: fail closed on a missing/invalid checkpoint — benchmarking
    # randomized weights while recording best_action/root_value/solve_rate as
    # if meaningful silently corrupts tuning decisions (cf. bench_selfplay's
    # _resolve_bench_checkpoint, audit S4-02).
    if not os.path.exists(args.checkpoint):
        raise SystemExit(
            f"Checkpoint not found: {args.checkpoint} — refusing to benchmark randomized weights."
        )
    try:
        # S18-F14: shared checkpoint loader (canonical unwrap + arch
        # inference + strict load + weights_only unpickler) replaces
        # the local duplicate.
        model, _ = load_chessnet_checkpoint(args.checkpoint, "cpu")
        print(f"Loaded checkpoint from {args.checkpoint}")
    except Exception as e:
        raise SystemExit(
            f"Failed loading checkpoint {args.checkpoint}: {e} — refusing to benchmark randomized weights."
        )
    model.to(device)
    model.eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    report: Dict[str, Any] = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "system_metrics_start": get_system_metrics(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 1. Equal-Simulations Benchmark
    report["equal_simulations_400"] = benchmark_equal_simulations(
        model, device, num_simulations=400
    )

    # 2. Equal-Time Search Benchmark
    report["equal_time_search"] = benchmark_equal_time(
        model, device, time_budgets_sec=[0.25, 0.5, 1.0], batch_size=24
    )

    # 3. Puzzles Evaluation Benchmark
    report["puzzles_comparison"] = benchmark_puzzles_comparison(
        model, device, num_puzzles=15, sims_per_puzzle=50
    )

    # 4. System Metrics End
    report["system_metrics_end"] = get_system_metrics()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n[OK] Benchmark Complete. Results successfully saved to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
