"""Follow-up 4: Measure Combined Mode Under Real Pacing (max_reuse_ratio=8)."""

import os
import sys
import time
from pathlib import Path
from typing import List
import numpy as np
import torch

_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))
_build_dir = _repo_root / "build" / "cpp"
if _build_dir.is_dir() and str(_build_dir) not in sys.path:
    sys.path.insert(0, str(_build_dir))
_winlibs_bin = os.path.join(
    os.environ.get("LOCALAPPDATA", ""),
    "Microsoft",
    "WinGet",
    "Packages",
    "BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe",
    "mingw64",
    "bin",
)
if os.path.isdir(_winlibs_bin) and hasattr(os, "add_dll_directory"):
    try:
        os.add_dll_directory(_winlibs_bin)
    except OSError:
        pass

from python.model.chess_net import ChessNet
from python.selfplay.client import DirectInferenceClient
from python.selfplay.inference_server import InferenceServer
from python.selfplay.replay_buffer import ReplayBuffer
from python.selfplay.worker import SavedPosition, SelfPlayWorker
from python.train.train_rl import RLTrainer

# Directories searched, in order, for a real human/tactical binary dataset to
# pre-seed the replay buffer with (same candidates as measure_model_lag).
SEED_CANDIDATE_DIRS = (
    Path("data/dataset_training/train"),
    Path("data/dataset_scaled/train"),
    Path("data/dataset_training/val"),
)


def _positions_from_binary_dir(data_dir: Path, num_positions: int) -> List[SavedPosition]:
    """Read real seed positions from a binary dataset directory.

    Mirrors the BinaryChessDataset on-disk contract (float32 planes at
    PLANES_SHAPE stride, int16 moves, uint8 mover-perspective outcomes with
    255=masked). Masked-outcome and invalid-move records are SKIPPED rather
    than relabeled — no fabricated labels.
    """
    from python.constants import NUM_ACTIONS, PLANES_SHAPE

    planes_file = data_dir / "planes.bin"
    stride = int(np.prod(PLANES_SHAPE)) * np.dtype(np.float32).itemsize
    fsize = planes_file.stat().st_size
    n_samples = fsize // stride
    if n_samples == 0 or fsize % stride != 0:
        print(f"WARNING: {planes_file} size {fsize} is not a multiple of the {stride}-byte "
              f"{PLANES_SHAPE} float32 record stride; refusing to seed from it.")
        return []

    planes_m = np.memmap(planes_file, dtype=np.float32, mode="r", shape=(n_samples, *PLANES_SHAPE))
    moves_file = data_dir / "moves.bin"
    moves_m = (
        np.memmap(moves_file, dtype=np.int16, mode="r", shape=(n_samples,))
        if moves_file.is_file() and moves_file.stat().st_size == n_samples * 2
        else None
    )
    outcomes_file = data_dir / "outcomes.bin"
    outcomes_m = (
        np.memmap(outcomes_file, dtype=np.uint8, mode="r", shape=(n_samples,))
        if outcomes_file.is_file() and outcomes_file.stat().st_size == n_samples
        else None
    )

    positions: List[SavedPosition] = []
    for i in range(min(num_positions, n_samples)):
        outcome = int(outcomes_m[i]) if outcomes_m is not None else 1
        if outcome not in (0, 1, 2):  # 255 = masked/unavailable: skip, do not relabel
            continue
        move = int(moves_m[i]) if moves_m is not None else -1
        if not 0 <= move < NUM_ACTIONS:  # no honest policy record -> skip
            continue
        visits = np.zeros(NUM_ACTIONS, dtype=np.float32)
        visits[move] = 1.0
        positions.append(
            SavedPosition(
                planes=np.array(planes_m[i], dtype=np.float32),
                visits=visits,
                outcome=outcome,
                is_full_search=True,
                model_version=0,
                game_id=len(positions) + 1,
            )
        )
        if len(positions) >= num_positions:
            break
    return positions


def _load_seed_positions(num_positions: int) -> "tuple[List[SavedPosition], str]":
    """Build real seed positions for the pacing benchmark.

    Prefers a real human/tactical binary dataset; when none is present, falls
    back to synthetic valid initial-position records (the same fallback
    measure_model_lag.seed_replay_buffer uses). Returns ([], "") when nothing
    at all can be produced, else (positions, source_label).
    """
    from python.constants import NUM_ACTIONS, PLANES_SHAPE

    for cand in SEED_CANDIDATE_DIRS:
        if cand.is_dir() and (cand / "planes.bin").is_file():
            positions = _positions_from_binary_dir(cand, num_positions)
            if positions:
                return positions, f"real human/tactical dataset records from {cand}"

    try:
        import zeropawn_cpp
    except ImportError:
        return [], ""
    game = zeropawn_cpp.ChessGame()
    planes0 = np.array(zeropawn_cpp.encode_state(game), dtype=np.float32)
    if tuple(np.shape(planes0)) != tuple(PLANES_SHAPE):
        print(f"WARNING: encode_state returned shape {np.shape(planes0)}, expected "
              f"{PLANES_SHAPE}; refusing to seed from it.")
        return [], ""
    positions: List[SavedPosition] = []
    for _ in range(num_positions):
        visits = np.zeros(NUM_ACTIONS, dtype=np.float32)
        visits[0] = 1.0
        positions.append(
            SavedPosition(
                planes=np.copy(planes0),
                visits=visits,
                outcome=1,
                is_full_search=True,
                model_version=0,
                game_id=len(positions) + 1,
            )
        )
    return positions, "synthetic valid initial-position records (no dataset found)"


def seed_replay_buffer(buffer: ReplayBuffer, num_positions: int = 50_000) -> None:
    """Pre-seed the replay buffer with REAL positions via add_positions().

    Audit 2026-11-28 w7 NEW-BUG-2: the previous code printed "Pre-seeding
    buffer with 50,000 human positions" and then merely assigned
    ``buffer.size = buffer.total_added = 50000`` without inserting anything —
    every pacing/throughput number below ran against fabricated state. The
    buffer's own accounting (size / total_added) is now populated exclusively
    by inserting validated records.
    """
    positions, source = _load_seed_positions(num_positions)
    if not positions:
        raise SystemExit(
            "profile_real_pacing: cannot seed the replay buffer with real positions "
            "(no human/tactical dataset under data/dataset_training|dataset_scaled and the "
            "zeropawn_cpp extension is unavailable). Refusing to fabricate buffer state; "
            "run measure_model_lag.py instead."
        )
    chunk = 5_000  # bound peak memory of the stacked flush
    for i in range(0, len(positions), chunk):
        buffer.add_positions(positions[i:i + chunk])
    print(
        f"Pre-seeded buffer with {len(positions)} {source}: "
        f"size={buffer.size} total_added={buffer.total_added}"
    )


def run_paced_combined(concurrency: int = 6, duration_sec: float = 60.0):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    server = InferenceServer(
        checkpoint_path=str(Path(__file__).resolve().parent.parent / "models" / "checkpoints_scaled" / "best_model.pt"),
        device=device,
        min_batch_size=min(48, concurrency * 2),
        max_batch_size=128,
        max_wait_ms=1.5,
        use_bfloat16=True,
    )
    client = DirectInferenceClient(server)

    buf_dir = Path("data/tmp_paced_buf")
    buf_dir.mkdir(parents=True, exist_ok=True)
    buffer = ReplayBuffer(
        buffer_dir=buf_dir,
        capacity=100_000,
        human_data_dir="data/dataset_scaled/train",
        gpu_device=device,
        create_new=True,
    )

    positions_added = [0]

    def sink(positions, summary):
        buffer.add_positions(positions)
        positions_added[0] += len(positions)

    worker = SelfPlayWorker(
        worker_id=0,
        client=client,
        num_concurrent_games=concurrency,
        full_search_sims=400,
        fast_search_sims=80,
        full_search_prob=0.35,
        allow_resignation=False,
        tablebase_path="data/syzygy",
        tablebase_max_pieces=5,
        position_sink=sink,
    )

    trainer_model = ChessNet(num_blocks=12, num_filters=128).to(device)
    trainer_model.load_state_dict(server.model.state_dict())
    trainer = RLTrainer(
        model=trainer_model,
        replay_buffer=buffer,
        device=device,
        batch_size=256,
        direct_server=server,
        use_bfloat16=True,
    )

    # Pre-seed the buffer with real positions (audit 2026-11-28 w7 NEW-BUG-2:
    # the buffer's size/total_added are now populated by actual insertions).
    seed_replay_buffer(buffer, num_positions=50_000)

    # Start self-play
    worker.start()

    # Track pacing
    max_reuse_ratio = 8
    batch_size = 256
    train_active_time = 0.0
    total_train_steps = 0
    t_start = time.time()

    try:
        print(f"Running paced combined benchmark for {duration_sec}s with max_reuse_ratio=8...")
        while (time.time() - t_start) < duration_sec:
            # Pacing condition from Phase4Orchestrator
            target_max_step = max(500, int((buffer.total_added * max_reuse_ratio) / batch_size))
            if trainer.step_num >= target_max_step:
                time.sleep(0.02)
                continue

            if torch.cuda.is_available() and device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            trainer.train_step()
            if torch.cuda.is_available() and device == "cuda":
                torch.cuda.synchronize()
            train_active_time += time.perf_counter() - t0
            total_train_steps += 1
    finally:
        worker.stop()
        elapsed = time.time() - t_start
        import shutil

        # Explicitly close buffer to release Windows file and memory-map handles before rmtree (ZC-245)
        if hasattr(buffer, "close"):
            buffer.close()
        shutil.rmtree(buf_dir, ignore_errors=True)

    sims_per_sec = worker.live_simulations / max(elapsed, 1e-6)
    train_steps_per_sec = total_train_steps / max(elapsed, 1e-6)
    train_samples_per_sec = train_steps_per_sec * batch_size
    train_time_fraction = (train_active_time / max(elapsed, 1e-6)) * 100.0

    avg_batch_sz, avg_latency_ms, fill_rate = server.get_window_stats()

    print("\n--- COMBINED MODE UNDER REAL PACING (REUSE RATIO 8, 50k BUFFER) ---")
    print(f"Self-play Sims/sec: {sims_per_sec:.1f}")
    print(f"Inference Latency: {avg_latency_ms:.2f} ms")
    print(f"Training Steps/sec: {train_steps_per_sec:.2f}")
    print(f"Training Samples/sec: {train_samples_per_sec:.1f}")
    print(f"Total Time Trainer Was Executing on GPU: {train_active_time:.2f}s / {elapsed:.1f}s")
    print(f"Fraction of Time Trainer Is Actually Running: {train_time_fraction:.2f}%")


if __name__ == "__main__":
    run_paced_combined(concurrency=6, duration_sec=40.0)
