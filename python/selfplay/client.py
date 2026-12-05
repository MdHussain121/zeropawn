"""Inference clients used by self-play workers to request neural evaluations.

Provides both SharedMemory-based IPC client and Direct (in-process) client.

Status (audit SR-17): ``DirectInferenceClient`` is the ACTIVE production
client (used by the orchestrator, UCI engine, match runner and self-play
worker). ``ShmInferenceClient`` is part of the retained-but-unexercised
multiprocessing path (see ``python/selfplay/ipc.py``); it is not constructed
anywhere in production code.
"""

from __future__ import annotations

import inspect
import logging
import queue
import threading
import time
from typing import Any, Optional, Tuple
import numpy as np

from python.selfplay.ipc import SharedMemoryPool

logger = logging.getLogger(__name__)


def _accepts_moves_left(predict_batch: Any) -> bool:
    """Whether a ``predict_batch`` peer accepts the ``return_moves_left`` kwarg.

    In-process peers (test doubles, third-party wrappers) predate the ADP-12
    moves-left channel; passing the kwarg blindly raises TypeError before the
    result can be unpacked. Same contract as the SHM serving loop.
    """
    try:
        return "return_moves_left" in inspect.signature(predict_batch).parameters
    except (TypeError, ValueError):
        return False


class ShmInferenceClient:
    """Client for worker processes communicating with InferenceServer via SharedMemory."""

    def __init__(
        self,
        worker_id: int,
        shm_pool: SharedMemoryPool,
        request_queue: Any,
        completion_event: Any,
        slot_range: range,
        default_timeout: float = 60.0,
    ) -> None:
        self.worker_id = worker_id
        self.shm_pool = shm_pool
        self.request_queue = request_queue
        self.completion_event = completion_event
        self.slot_range = slot_range
        self.slots = list(slot_range)
        self.req_counter = 0
        self.default_timeout = default_timeout
        self._lock = threading.Lock()
        # Ping-pong parity for the two slot halves (ZC-048).
        self._buf_parity = 0

    def evaluate_leaves(
        self,
        states: np.ndarray,
        timeout: Optional[float] = None,
        return_moves_left: bool = False,
    ) -> Tuple[np.ndarray, ...]:
        """Submit leaf states to inference server and return (policy, wdl, model_version).

        Args:
            states: (N, C, H, W) numpy array of states.
            timeout: Optional wait timeout in seconds (defaults to self.default_timeout).

        Returns:
            Tuple of:
                policy_logits: (N, num_actions)
                wdl_logits: (N, 3)
                model_version: int
        """
        if timeout is None:
            timeout = self.default_timeout

        num_states = states.shape[0]
        if num_states <= 0:
            # An empty batch used to reach the server and make it spin on an
            # empty slot list (ZC-131).
            raise ValueError("num_states must be >= 1")
        if num_states > len(self.slots):
            raise ValueError(
                f"Batch size {num_states} exceeds allocated worker slot capacity {len(self.slots)}"
            )

        capacity = int(self.shm_pool.capacity)
        for s in self.slots[:num_states]:
            if not 0 <= int(s) < capacity:
                raise ValueError(f"Slot index {s} out of bounds [0, {capacity})")

        with self._lock:
            # ZC-048: a timed-out request can still be queued or mid-chunk on the
            # server. Alternate between two disjoint halves of the worker's slot
            # range so the retry writes into the OTHER half and never overwrites
            # inputs the pending request still references.
            half = len(self.slots) // 2
            if half >= num_states:
                self._buf_parity ^= 1
                base = self._buf_parity * half
                assigned_slots = self.slots[base : base + num_states]
            else:
                # Batch larger than half the range: a single buffer is all that
                # fits. The caller's timeout is the only protection left.
                assigned_slots = self.slots[:num_states]

            # 1. Zero-copy write states into worker's shared memory input slice
            self.shm_pool.inputs[assigned_slots] = states

            # 2. Increment request counter, initialize slot req_ids, and put request to server
            self.req_counter += 1
            current_req_id = self.req_counter
            self.shm_pool.req_ids[assigned_slots] = 0

            self.completion_event.clear()
            put_timeout = min(5.0, timeout)
            try:
                self.request_queue.put(
                    (self.worker_id, assigned_slots, current_req_id), timeout=put_timeout
                )
            except queue.Full as e:
                raise TimeoutError(f"request_queue.put timed out after {put_timeout}s") from e

            # 3. Wait for inference server completion event with transaction alignment (ZC-080)
            deadline = time.monotonic() + timeout
            while True:
                remaining = max(0.0, deadline - time.monotonic())
                if not self.completion_event.wait(timeout=remaining):
                    raise TimeoutError(
                        f"Timed out waiting for inference completion after {timeout}s"
                    )

                self.completion_event.clear()

                resp_req_id = int(self.shm_pool.req_ids[assigned_slots[0]])
                if resp_req_id != current_req_id:
                    logger.warning(
                        "Worker %s discarding mismatched response req_id %d (expected %d)",
                        self.worker_id,
                        resp_req_id,
                        current_req_id,
                    )
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out waiting for inference completion for req_id {current_req_id} after {timeout}s"
                        )
                    continue

                break

            # 4. Check for server-side error sentinel (ZC-082)
            model_version = int(self.shm_pool.versions[assigned_slots[0]])
            if model_version < 0:
                raise RuntimeError(
                    f"Inference server encountered an error (model_version={model_version})"
                )

            # 5. Read outputs from shared memory
            policy_logits = np.copy(self.shm_pool.policy[assigned_slots])
            wdl_logits = np.copy(self.shm_pool.wdl[assigned_slots])
            # ADP-12: read the moves-left channel only when the caller wants it
            # and the pool carries one (a peer that predates it does not).
            ml_arr = self.shm_pool.arrays.get("moves_left")
            moves_left = (
                np.copy(ml_arr[assigned_slots]) if return_moves_left and ml_arr is not None else None
            )

        if moves_left is not None:
            return policy_logits, wdl_logits, model_version, moves_left
        return policy_logits, wdl_logits, model_version


class DirectInferenceClient:
    """In-process client directly wrapping an InferenceServer instance."""

    def __init__(self, server: Any) -> None:
        self.server = server

    def evaluate_leaves(
        self,
        states: np.ndarray,
        timeout: Optional[float] = None,
        return_moves_left: bool = False,
    ) -> Tuple[np.ndarray, ...]:
        """Directly call server predict_batch."""
        predict_batch = self.server.predict_batch
        if return_moves_left and _accepts_moves_left(predict_batch):
            result = predict_batch(states, return_moves_left=True)
        else:
            result = predict_batch(states)
        if len(result) == 4:
            policy, wdl, version, moves_left = result
        else:
            policy, wdl, version = result
            moves_left = None
        if version < 0:
            raise RuntimeError(
                f"Inference server encountered an error (model_version={version})"
            )
        if moves_left is not None:
            return policy, wdl, version, moves_left
        return policy, wdl, version
