"""Adoption ADP-18: SPSA tuning driver for the search parameters.

SPSA (Simultaneous Perturbation Stochastic Approximation, Spall 1992) estimates a
gradient from only TWO objective evaluations per step (plus an optional post-update
evaluation for best-tracking) by perturbing every
parameter at once with a Rademacher vector. It is the standard way to tune PUCT
constants without a differentiable objective -- Totton et al. used it for the
AlphaZero-family search constants that ADP-11 exposes.

This module is deliberately objective-agnostic: the objective is any command that
prints a single number (e.g. an SPRT/logistic-Elo result). Nothing here claims a
tuning result; a run needs real games.

Usage::

    python scripts/spsa_tune.py --self-test
    python scripts/spsa_tune.py --output tuning.json --iterations 40 \
        --param cpuct=1.745:0.5:4.0 --param fpu=0.33:0.0:1.0 \
        --objective "python scripts/sprt_gate.py --json"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

ParamSpec = Tuple[str, float, float, float]  # name, start, low, high

# Spall's recommended defaults for a 2-evaluation SPSA.
DEFAULT_A = 0.30
DEFAULT_C = 0.15
DEFAULT_A_STAB = 10.0
DEFAULT_ALPHA = 0.602
DEFAULT_GAMMA = 0.101


def parse_param(text: str) -> ParamSpec:
    name, _, rest = text.partition("=")
    parts = rest.split(":")
    if not name or len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"--param must be name=start:low:high (got {text!r})"
        )
    start, low, high = (float(p) for p in parts)
    if not (low <= start <= high):
        raise argparse.ArgumentTypeError(
            f"param {name}: start {start} must lie in [{low}, {high}]"
        )
    return (name, start, low, high)


def gain(a: float, c: float, k: int, a_stab: float, alpha: float, gamma: float):
    """SPSA step sizes for iteration ``k`` (1-based counter starts at 0)."""
    a_k = a / ((k + 1 + a_stab) ** alpha)
    c_k = c / ((k + 1) ** gamma)
    return a_k, c_k


def spsa_step(
    theta: Sequence[float],
    grad_hat: Sequence[float],
    a_k: float,
    bounds: Optional[Sequence[Tuple[float, float]]] = None,
) -> List[float]:
    """One SPSA update, projected back into the box if bounds are given."""
    out = []
    for i, (value, grad) in enumerate(zip(theta, grad_hat)):
        new = float(value) - float(a_k) * float(grad)
        if bounds is not None:
            low, high = bounds[i]
            new = min(max(new, float(low)), float(high))
        out.append(new)
    return out


def rademacher(rng, n: int) -> List[float]:
    return [1.0 if rng.random() < 0.5 else -1.0 for _ in range(n)]


def minimise(
    objective: Callable[[Dict[str, float]], float],
    specs: Sequence[ParamSpec],
    *,
    iterations: int = 40,
    a: float = DEFAULT_A,
    c: float = DEFAULT_C,
    a_stab: float = DEFAULT_A_STAB,
    alpha: float = DEFAULT_ALPHA,
    gamma: float = DEFAULT_GAMMA,
    seed: int = 0,
    maximise: bool = False,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """Run SPSA; returns the best parameters seen and the per-step history."""
    import random

    rng = random.Random(seed)
    names = [s[0] for s in specs]
    theta = [float(s[1]) for s in specs]
    bounds = [(float(s[2]), float(s[3])) for s in specs]
    sign = -1.0 if maximise else 1.0

    def score(values: Sequence[float]) -> float:
        return sign * float(objective(dict(zip(names, map(float, values)))))

    best_theta = list(theta)
    best_score = score(theta)
    history: List[Dict[str, float]] = [
        {"iteration": 0, "score": sign * best_score, **dict(zip(names, theta))}
    ]

    for k in range(int(iterations)):
        a_k, c_k = gain(a, c, k, a_stab, alpha, gamma)
        delta = rademacher(rng, len(theta))
        plus = [max(lo, min(hi, t + c_k * d)) for t, d, (lo, hi) in zip(theta, delta, bounds)]
        minus = [max(lo, min(hi, t - c_k * d)) for t, d, (lo, hi) in zip(theta, delta, bounds)]
        f_plus, f_minus = score(plus), score(minus)
        grad_hat = [(f_plus - f_minus) / (2.0 * c_k) * d for d in delta]
        theta = spsa_step(theta, grad_hat, a_k, bounds)
        current = score(theta)
        if current < best_score:
            best_score, best_theta = current, list(theta)
        history.append(
            {"iteration": k + 1, "score": sign * current, **dict(zip(names, theta))}
        )

    return dict(zip(names, best_theta)), history


def _quadratic(params: Dict[str, float]) -> float:
    return (params["cpuct"] - 1.745) ** 2 + (params["fpu"] - 0.33) ** 2


def _self_test() -> int:
    best, history = minimise(
        _quadratic,
        [("cpuct", 0.5, 0.1, 4.0), ("fpu", 1.0, 0.0, 2.0)],
        iterations=60,
        seed=7,
    )
    assert abs(best["cpuct"] - 1.745) < 0.25, best
    assert abs(best["fpu"] - 0.33) < 0.25, best
    assert history[-1]["score"] < history[0]["score"], "SPSA must reduce the objective"
    for row in history:
        assert 0.1 <= row["cpuct"] <= 4.0 and 0.0 <= row["fpu"] <= 2.0, "bounds violated"
    print(
        json.dumps(
            {
                "self_test": "ok",
                "best": best,
                "iterations": len(history) - 1,
                "first_score": history[0]["score"],
                "last_score": history[-1]["score"],
            },
            indent=2,
        )
    )
    return 0


def _command_objective(command: str) -> Callable[[Dict[str, float]], float]:
    def run(params: Dict[str, float]) -> float:
        env_args = [f"--{name}={value}" for name, value in params.items()]
        completed = subprocess.run(  # noqa: S603 - operator-supplied command
            f"{command} {' '.join(env_args)}",
            shell=True,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"objective failed (exit {completed.returncode}): {completed.stderr.strip()[:400]}"
            )
        lines = completed.stdout.strip().splitlines()
        if not lines:
            raise RuntimeError("objective printed nothing to stdout")
        text = lines[-1]
        try:
            return float(text)
        except ValueError:
            try:
                payload = json.loads(completed.stdout)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"objective must print a number or JSON; got {text[:200]!r}"
                ) from exc
            for key in ("score", "elo", "logistic_elo", "value"):
                if key in payload:
                    return float(payload[key])
            raise RuntimeError(f"objective JSON has no score/elo/value key: {list(payload)}")

    return run


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SPSA tuning driver (ADP-18)")
    parser.add_argument("--param", action="append", type=parse_param, default=None)
    parser.add_argument("--objective", default=None, help="command printing one number")
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--a", type=float, default=DEFAULT_A)
    parser.add_argument("--c", type=float, default=DEFAULT_C)
    parser.add_argument("--a-stab", type=float, default=DEFAULT_A_STAB)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--maximise", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        return _self_test()
    if not args.param:
        parser.error("at least one --param name=start:low:high is required")
    if not args.objective:
        parser.error("--objective is required (a command that prints one number)")

    best, history = minimise(
        _command_objective(args.objective),
        args.param,
        iterations=args.iterations,
        a=args.a,
        c=args.c,
        a_stab=args.a_stab,
        alpha=args.alpha,
        gamma=args.gamma,
        seed=args.seed,
        maximise=args.maximise,
    )
    payload = {"best": best, "history": history}
    text = json.dumps(payload, indent=2)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
