#!/usr/bin/env python3
"""Self-play reinforcement learning training script for Connect 4."""

from __future__ import annotations

import logging
import os
import sys
import time
import random
from collections import deque
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

logger = logging.getLogger(__name__)

# Windows DLL directory fix
_winlibs_bin = os.path.join(
    os.environ.get("LOCALAPPDATA", ""),
    "Microsoft",
    "WinGet",
    "Packages",
    "BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe",
    "mingw64",
    "bin",
)
if os.path.isdir(_winlibs_bin):
    os.add_dll_directory(_winlibs_bin)

_build_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "build", "cpp"))
if os.path.isdir(_build_dir):
    sys.path.insert(0, _build_dir)

_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

import zeropawn_cpp
from python.model.connect4_net import Connect4Net

# Mirrors RLTrainer's default entropy regularizer for the shared pipeline (ZC-021).
ENTROPY_COEF = 0.01


def play_selfplay_game(
    model: Connect4Net,
    mcts_sims: int = 30,
    temp: float = 1.0,
    device: str | torch.device = "cpu",
    seed: int | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray, int]], int]:
    dev = torch.device(device)
    model.eval()
    game = zeropawn_cpp.Connect4()
    cfg = zeropawn_cpp.MCTSConfig()
    cfg.c_puct = 1.0
    cfg.add_noise = True
    cfg.dirichlet_alpha = 1.0  # Appropriate for Connect 4 (7 actions)
    cfg.dirichlet_weight = 0.25
    if seed is not None:
        cfg.seed = int(seed)
        rng = np.random.default_rng(seed)
        py_rng = random.Random(seed)
    else:
        cfg.seed = random.randint(1, 1000000)
        rng = np.random
        py_rng = random
    mcts = zeropawn_cpp.MCTS(cfg)

    def eval_fn(g: Any) -> tuple[list[float], float]:
        c4 = g
        state = c4.encode_state()
        state_t = torch.from_numpy(state).float()
        return model.predict_single(state_t, device=dev)

    trajectory: list[tuple[np.ndarray, np.ndarray, int]] = []
    step = 0

    while not game.is_terminal():
        current_p = game.current_player()
        state_arr = game.encode_state()

        res = mcts.search(game, mcts_sims, eval_fn)
        visits = np.array(res.action_visits, dtype=np.float32)

        trajectory.append((state_arr, visits, current_p))

        # Sample or pick best action (ZC-242: use seeded generators)
        legal = game.legal_actions()
        if step < 10 and temp > 0:
            probs = visits[legal]
            if temp != 1.0:
                # Sharpen/flatten visit counts by the requested temperature (ZC-102).
                probs = np.power(probs, 1.0 / temp)
            if probs.sum() > 1e-6:
                probs = probs / probs.sum()
                action = rng.choice(legal, p=probs)
            else:
                action = py_rng.choice(legal)
        else:
            action = res.best_action if res.best_action in legal else py_rng.choice(legal)

        game.apply_action(action)
        step += 1

    winner = game.winner()

    # Create training samples
    samples: list[tuple[np.ndarray, np.ndarray, int]] = []
    for state_arr, policy_target, p in trajectory:
        if winner == -1:
            wdl_target = 1  # Draw
        elif winner == p:
            wdl_target = 0  # Win
        else:
            wdl_target = 2  # Loss
        samples.append((state_arr, policy_target, wdl_target))

    return samples, winner


def train_connect4(
    num_games: int = 120,
    sims: int = 35,
    epochs: int = 3,
    batch_size: int = 32,
    save_path: str = "models/connect4_model.pt",
    seed: int | None = None,
) -> str:
    """Train Connect 4 model using self-play RL experience.

    Args:
        num_games: Number of self-play games to generate.
        sims: Number of MCTS simulations per move.
        epochs: Number of gradient steps / training passes over buffer batches per update interval.
        batch_size: Minimum buffer size before training and batch size baseline.
        save_path: Destination path for saved model checkpoint.
        seed: Random seed for deterministic reproducibility.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if num_games < 1:
        raise ValueError(f"num_games must be >= 1, got {num_games}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    # ZC-211: Handle bare filename save_path (Path.parent.mkdir handles "." cleanly)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Connect 4 on {device}...")

    # ZC-242: Propagate seed to random, numpy, and torch
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    model = Connect4Net().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    buffer: deque[tuple[np.ndarray, np.ndarray, int]] = deque(maxlen=5000)
    start_time = time.time()

    for g in range(1, num_games + 1):
        game_seed = (seed * 10000 + g) if seed is not None else None
        samples, winner = play_selfplay_game(
            model, mcts_sims=sims, device=device, seed=game_seed
        )
        buffer.extend(samples)

        if len(buffer) >= batch_size and g % 5 == 0:
            model.train()
            for _ in range(epochs):
                batch = random.sample(buffer, min(len(buffer), batch_size * 2))
                states = torch.tensor(np.array([s[0] for s in batch]), dtype=torch.float32).to(device)
                target_p = torch.tensor(np.array([s[1] for s in batch]), dtype=torch.float32).to(device)
                target_wdl = torch.tensor([s[2] for s in batch], dtype=torch.long).to(device)

                # Normalize raw visit counts into a target distribution.
                target_p = target_p / target_p.sum(dim=1, keepdim=True).clamp_min(1e-8)

                p_logits, wdl_logits = model(states)

                # Losses (ZC-176: execute in float32 for numerical stability)
                p_loss = F.cross_entropy(p_logits.float(), target_p)
                v_loss = F.cross_entropy(wdl_logits.float(), target_wdl)
                # Entropy bonus, matching RLTrainer's exploration regularizer (ZC-021).
                log_probs = F.log_softmax(p_logits.float(), dim=-1)
                probs = log_probs.exp()
                entropy = -(probs * log_probs).sum(dim=-1).mean()
                loss = p_loss + 0.5 * v_loss - ENTROPY_COEF * entropy

                if not torch.isfinite(loss.detach()):
                    logger.warning("Non-finite loss at game %d; skipping optimizer step", g)
                    optimizer.zero_grad(set_to_none=True)
                    continue

                optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(grad_norm):
                    logger.warning("Non-finite gradient norm at game %d; skipping optimizer step", g)
                    optimizer.zero_grad(set_to_none=True)
                    continue
                optimizer.step()

        if g % 20 == 0 or g == num_games:
            elapsed = time.time() - start_time
            print(f"Game {g:3d}/{num_games} | Buffer: {len(buffer):4d} | Elapsed: {elapsed:.1f}s")

    # Audit CKP-09: a bare state_dict has zero metadata (no architecture, no
    # type, no timestamp) and was written non-atomically. Stage 2 keeps the
    # ``state_dict`` payload readable for existing consumers while adding the
    # declaration and durability contract.
    from python.train.train_supervised import _atomic_torch_save

    _atomic_torch_save(
        {
            "checkpoint_type": "connect4",
            "model": model.state_dict(),
            "num_blocks": getattr(model, "num_blocks", None),
            "num_filters": getattr(model, "num_filters", None),
            "payload": "state_dict",
            "step": int(g),
            "timestamp": time.time(),
        },
        Path(save_path),
    )
    print(f"Model saved to {save_path}")
    return save_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train Connect 4 model")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs per update (default: 3)")
    parser.add_argument("--games", "--num-games", dest="num_games", type=int, default=120, help="Self-play games (default: 120)")
    parser.add_argument("--sims", type=int, default=35, help="MCTS simulations per move (default: 35)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--save-path", type=str, default="models/connect4_model.pt", help="Output model path")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    args = parser.parse_args()

    train_connect4(
        num_games=args.num_games,
        sims=args.sims,
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_path=args.save_path,
        seed=args.seed,
    )
