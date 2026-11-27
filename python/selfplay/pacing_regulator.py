"""Pacing regulator for Phase 4 reinforcement learning.

Prevents RL training from outpacing self-play data generation and starving game workers.
"""

from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)


def pacing_target_step(
    total_added: int,
    batch_size: int,
    max_reuse_ratio: int,
    floor: int = 500,
) -> int:
    """Maximum RL training steps the buffer's production supports (pacing gate).

    Each position may be reused at most ``max_reuse_ratio`` times,
    giving ``total_added * max_reuse_ratio / batch_size`` supported steps,
    with a configurable floor (default 500) so a fresh run can take its
    first steps before substantial data exists.
    """
    if batch_size <= 0:
        return floor
    return max(floor, int((total_added * max_reuse_ratio) / batch_size))


class PacingRegulator:
    """Regulates RL training pace relative to self-play position production."""

    def __init__(
        self,
        batch_size: int = 256,
        max_reuse_ratio: int = 16,
        initial_floor: int = 500,
        cooldown_positions: int = 0,
    ) -> None:
        self.batch_size = max(1, int(batch_size))
        self.max_reuse_ratio = max(1, int(max_reuse_ratio))
        self.initial_floor = max(0, int(initial_floor))
        self.cooldown_positions = max(0, int(cooldown_positions))
        self.throttled_count = 0
        self.stepped_count = 0
        self._is_throttled = False
        self._throttled_at_added = 0
        self._lock = threading.RLock()

    def target_max_step(self, total_added: int) -> int:
        """Compute the maximum allowed RL step for the given position production count."""
        with self._lock:
            return pacing_target_step(
                total_added=total_added,
                batch_size=self.batch_size,
                max_reuse_ratio=self.max_reuse_ratio,
                floor=self.initial_floor,
            )

    def should_step(self, current_step: int, total_added: int) -> bool:
        """Return True if RL trainer is allowed to take a step, False if throttled."""
        with self._lock:
            target = self.target_max_step(total_added)
            allowed = current_step < target
            if self.cooldown_positions > 0:
                if self._is_throttled:
                    if allowed and (total_added - self._throttled_at_added) >= self.cooldown_positions:
                        self._is_throttled = False
                    else:
                        allowed = False
                elif not allowed:
                    self._is_throttled = True
                    self._throttled_at_added = total_added
            if allowed:
                self.stepped_count += 1
            else:
                self.throttled_count += 1
            return allowed

    def reset_stats(self) -> None:
        """Reset step and throttle counters."""
        with self._lock:
            self.throttled_count = 0
            self.stepped_count = 0
            self._is_throttled = False
            self._throttled_at_added = 0
