"""ZC-078: pentanomial (paired-opening) GSPRT validation.

The trinomial SPRT assumed every game was an independent observation, which
understates variance when color-reversed opening pairs are correlated. The
pentanomial test treats the pair as the independent unit. Without ground-truth
engine data these tests validate the statistics by Monte Carlo:

* under H0 the empirical ACCEPT_H1 rate must track the configured alpha,
* under H1 the test must stop with high power and a finite length,
* the run_sprt wiring must use the pentanomial decision when pairs exist.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from python.eval.stats import (
    compute_sprt_llr_pentanomial,
    elo_to_score,
    pentanomial_pair_counts,
)
from scripts.run_sprt import primary_sprt, sprt_paired_games

# Realistic pentanomial pair-score distributions (bins 0, .25, .5, .75, 1).
# Low-draw, decisive engine games: high pair variance (~0.23), which is the
# regime where the trinomial test's independence assumption fails.
H0_DIST = (0.45, 0.05, 0.0, 0.05, 0.45)  # mean pair score 0.500
H1_DIST = (0.34, 0.06, 0.06, 0.05, 0.49)  # mean pair score 0.5725 (~+50 Elo)


def _simulate(
    probs: tuple[float, ...],
    *,
    elo0: float = 0.0,
    elo1: float = 30.0,
    alpha: float = 0.05,
    beta: float = 0.05,
    n_sims: int = 2000,
    max_pairs: int = 4000,
    seed: int = 0,
    variance: str = "empirical",
) -> tuple[np.ndarray, np.ndarray, int]:
    """Vectorised sequential Monte Carlo of the pentanomial GSPRT.

    Returns ``(decisions, lengths, unresolved)`` where decisions are 1 for
    ACCEPT_H1, -1 for REJECT_H1 and 0 if the pair cap was reached.
    """
    rng = np.random.default_rng(seed)
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)
    s0 = elo_to_score(elo0)
    s1 = elo_to_score(elo1)
    delta = s1 - s0
    mu = (s0 + s1) / 2.0

    k = np.zeros(n_sims)
    sum_x = np.zeros(n_sims)
    sum_x2 = np.zeros(n_sims)
    active = np.ones(n_sims, dtype=bool)
    decision = np.zeros(n_sims, dtype=int)
    lengths = np.zeros(n_sims, dtype=int)

    for step in range(1, max_pairs + 1):
        if not active.any():
            break
        draws = rng.choice(5, size=n_sims, p=list(probs)).astype(np.float64)
        x = draws * 0.25
        idx = active
        k[idx] += 1.0
        sum_x[idx] += x[idx]
        sum_x2[idx] += x[idx] ** 2

        kk = np.maximum(k, 1.0)
        mean = sum_x / kk
        var = np.maximum(sum_x2 / kk - mean**2, 0.0)
        if variance == "empirical":
            sigma = np.maximum((k * var + 16.0 * 0.25) / (k + 16.0), 1e-4)
        else:
            sigma = np.full(n_sims, 0.25)
        llr = (delta / sigma) * (sum_x - k * mu)

        accept = idx & (llr >= upper)
        reject = idx & (llr <= lower)
        decision[accept] = 1
        decision[reject] = -1
        lengths[accept | reject] = step
        active &= ~(accept | reject)

    unresolved = int(active.sum())
    return decision, lengths, unresolved


def test_pentanomial_alpha_tracks_configured_alpha():
    """Under H0 the ACCEPT_H1 rate must be close to alpha, not 1.0 or 0.5."""
    decision, lengths, unresolved = _simulate(H0_DIST, alpha=0.05, n_sims=3000, seed=20261130)
    # A handful of paths can still be inside the bounds at the cap; that does
    # not affect the error-rate estimate but must stay negligible.
    assert unresolved <= 0.01 * decision.size
    alpha_hat = float((decision == 1).mean())
    # 3000 sims: sd(alpha_hat) ~= 0.004 at alpha=0.05.
    assert 0.02 <= alpha_hat <= 0.08, f"empirical false-positive rate {alpha_hat:.4f} != 0.05"
    reject_rate = float((decision == -1).mean())
    assert reject_rate > 0.85, "H0 must overwhelmingly reject H1"

    stopped = lengths[decision != 0]
    assert stopped.size >= 0.99 * decision.size
    assert float(np.median(stopped)) < 1500.0, "H0 stopping length must be finite and sensible"


def test_pentanomial_alpha_scale_down_for_stricter_alpha():
    """A stricter alpha must lower the empirical false-positive rate."""
    decision_05, _, _ = _simulate(H0_DIST, alpha=0.05, n_sims=2000, seed=7)
    decision_01, _, _ = _simulate(H0_DIST, alpha=0.01, n_sims=2000, seed=8)
    rate_05 = float((decision_05 == 1).mean())
    rate_01 = float((decision_01 == 1).mean())
    assert rate_01 <= 0.02, f"alpha=0.01 produced {rate_01:.4f} false positives"
    assert rate_01 <= rate_05 + 0.01, "stricter alpha did not reduce false positives"


def test_pentanomial_power_and_length_under_h1():
    """Under H1 the test must accept with high power and finite length."""
    decision, lengths, unresolved = _simulate(H1_DIST, n_sims=1000, seed=99)
    assert unresolved == 0, "H1 must terminate within the pair cap"
    power = float((decision == 1).mean())
    assert power >= 0.85, f"empirical power {power:.3f} under H1"
    h1_median = float(np.median(lengths[decision != 0]))
    assert 20.0 <= h1_median <= 3000.0, f"implausible expected length {h1_median}"

    h0_decision, h0_lengths, _ = _simulate(H0_DIST, n_sims=1000, seed=100)
    h0_median = float(np.median(h0_lengths[h0_decision != 0]))
    # Both hypotheses must stop in a sane number of pairs; H1 reaches its
    # acceptance bound faster than H0 wanders to the rejection bound, which is
    # expected for a directional test (H0 drift is negative but small).
    assert 20.0 <= h0_median <= 3000.0


def test_pentanomial_counts_and_llr_direction():
    assert pentanomial_pair_counts([0.0, 0.25, 0.5, 0.75, 1.0]) == [1, 1, 1, 1, 1]
    # All draws is a pair mean of 0.5: below the midpoint of H0/H1, so the LLR
    # drifts negative and enough pairs must reject H1.
    counts = [0, 0, 400, 0, 0]
    result = compute_sprt_llr_pentanomial(pair_counts=counts)
    assert result["test"] == "pentanomial"
    assert result["pairs"] == 400
    assert result["n"] == 800
    assert result["llr"] < 0.0
    assert result["decision"] == "REJECT_H1"
    assert result["upper_bound"] > 0.0 > result["lower_bound"]


def _record(result: str, cand_white: bool, outcome_class: str | None = None) -> dict:
    rec: dict = {"board_result": result, "cand_white": cand_white}
    if outcome_class is not None:
        rec["outcome_class"] = outcome_class
    return rec


def test_run_sprt_uses_pentanomial_pairs_and_excludes_capped_pairs():
    # Pair 1: candidate wins as White (1.0) then wins as Black (1.0) -> 1.0.
    # Pair 2: two draws -> 0.5.
    games = [
        _record("1-0", True),
        _record("0-1", False),
        _record("1/2-1/2", True),
        _record("1/2-1/2", False),
    ]
    paired, scores = sprt_paired_games(games)
    assert len(paired) == 4
    assert scores == [1.0, 0.5]

    sprt = primary_sprt(games, elo0=0.0, elo1=30.0, variance="empirical")
    assert sprt["test"] == "pentanomial"
    assert sprt["pairs"] == 2
    assert sprt["n"] == 4
    assert sprt["wins"] == 2 and sprt["draws"] == 2 and sprt["losses"] == 0

    # A capped game makes its whole pair incomplete; the pair is excluded and
    # n reflects only the scorable pair.
    games_with_cap = games + [_record("*", True), _record("1-0", False)]
    sprt_cap = primary_sprt(games_with_cap, elo0=0.0, elo1=30.0, variance="empirical")
    assert sprt_cap["test"] == "pentanomial"
    assert sprt_cap["pairs"] == 2, "a capped pair must be excluded from the pentanomial score"


def test_run_sprt_falls_back_to_trinomial_without_a_complete_pair():
    sprt = primary_sprt([_record("1-0", True)], elo0=0.0, elo1=30.0, variance="empirical")
    assert sprt["test"] == "trinomial"
    assert sprt["pairs"] == 0
    assert sprt["n"] == 1


@pytest.mark.parametrize("variance", ["empirical", "fixed"])
def test_pentanomial_variance_modes_are_accepted(variance):
    result = compute_sprt_llr_pentanomial(pair_counts=[10, 5, 20, 5, 10], variance=variance)
    assert result["sigma_sq"] is not None and result["sigma_sq"] > 0.0
    assert result["decision"] in ("ACCEPT_H1", "REJECT_H1", "CONTINUE")
