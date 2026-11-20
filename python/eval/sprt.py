"""Sequential-probability-ratio testing (SPRT) and Elo confidence intervals.

Ported from the validated Stage 1 parameter-screen harness
(``scripts/run_sprt_screen.py`` on branch ``search-study``, 2026-10-16) and
backed by the authoritative ``python.eval.stats`` module (Audit F-03, F-13).

Conventions (verified against the harness and the vault study record):
- H0: candidate strength = ``elo0`` (default 0 Elo better than base)
- H1: candidate strength = ``elo1`` (default +30 Elo)
- Wald LLR bounds for ``alpha = beta = 0.05``: ``ln(beta/(1-alpha))`` and
  ``ln((1-beta)/alpha)`` — approximately ±2.944.
- Decisions: ``ACCEPT_H1`` (real gain proven), ``REJECT_H1`` (no gain
  proven), ``CONTINUE`` (keep playing), and an outer ``INCONCLUSIVE`` when
  the game budget is exhausted while still ``CONTINUE``.
"""

from __future__ import annotations

import json
import math
from typing import Any, Optional

from python.eval.stats import (
    agresti_caffo_elo_ci,
    elo_to_score as elo_to_score,
    score_to_elo as score_to_elo,
    wilson_score_interval,
)


def compute_sprt_llr(
    wins: int,
    draws: int,
    losses: int,
    elo0: float = 0.0,
    elo1: float = 30.0,
    alpha: float = 0.05,
    beta: float = 0.05,
    variance: str = "fixed",
) -> dict[str, Any]:
    """Sequential Probability Ratio Test (SPRT) log-likelihood ratio.

    Supports both fixed variance (sigma^2 = 0.25, S5-06 convention) and
    empirical score variance (sigma^2 = Var(x), ZC-030).
    When variance == 'empirical', uses the empirical game score variance
    floored at 1e-4, avoiding the 3.8x sample inflation under high draw rates.
    """
    n = wins + draws + losses
    lower_bound = math.log(beta / (1.0 - alpha))
    upper_bound = math.log((1.0 - beta) / alpha)

    if n == 0:
        return {
            "n": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "score": 0.0,
            "elo_diff": None,
            "elo_lo": None,
            "elo_hi": None,
            "llr": 0.0,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "decision": "CONTINUE",
            "unadjusted_early_stopping_estimate": False,
            "conservative_lower_bound": None,
        }

    s0 = elo_to_score(elo0)
    s1 = elo_to_score(elo1)
    delta_s = s1 - s0
    mu_bar = (s0 + s1) / 2.0

    score = (wins + 0.5 * draws) / n

    if variance == "empirical":
        var_empirical = (
            wins * (1.0 - score) ** 2 + draws * (0.5 - score) ** 2 + losses * (0.0 - score) ** 2
        ) / n
        sigma_sq = max(var_empirical, 1e-4)
    else:
        # Default fixed conservative variance (Audit S5-06)
        sigma_sq = 0.25

    sum_centered = wins * (1.0 - mu_bar) + draws * (0.5 - mu_bar) + losses * (0.0 - mu_bar)
    llr = (delta_s / sigma_sq) * sum_centered

    if llr >= upper_bound:
        decision = "ACCEPT_H1"
    elif llr <= lower_bound:
        decision = "REJECT_H1"
    else:
        decision = "CONTINUE"

    lo_elo, hi_elo = agresti_caffo_elo_ci(wins, draws, losses, confidence=1.0 - alpha)
    elo_diff = score_to_elo(score)
    is_early_stopped = decision in ("ACCEPT_H1", "REJECT_H1")

    return {
        "n": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": score,
        "elo_diff": elo_diff,
        "elo_lo": lo_elo,
        "elo_hi": hi_elo,
        "llr": llr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "decision": decision,
        "variance": variance,
        "sigma_sq": sigma_sq,
        "unadjusted_early_stopping_estimate": is_early_stopped,
        "conservative_lower_bound": lo_elo,
    }


def sprt_bounds(alpha: float = 0.05, beta: float = 0.05) -> tuple[float, float]:
    """Wald LLR stopping bounds for given alpha and beta error rates."""
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)
    return lower, upper


def elo_ci(
    wins: int,
    draws: int,
    losses: int,
    z: float = 1.959963984540054,
) -> tuple[Optional[float], Optional[float]]:
    """95% Elo interval for a W/D/L tally — finite for shutouts (EV-06, F-03).

    Delegates to canonical Agresti-Caffo implementation in python.eval.stats.
    """
    return agresti_caffo_elo_ci(wins, draws, losses)


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float, float]:
    """Wilson score interval for a proportion, returned as (pct, lo_pct, hi_pct)."""
    return wilson_score_interval(k, n, confidence=confidence)


def sprt_result_to_json(result: dict[str, Any]) -> str:
    """Canonical serialization of an SPRT result (all floats finite or None)."""
    return json.dumps(result, sort_keys=True, allow_nan=False)
