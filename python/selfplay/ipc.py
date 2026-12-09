"""Inter-Process Communication (IPC) via Shared Memory for Self-Play.

This module provides high-performance zero-copy shared memory tensor buffers
between the GPU inference server and multiple self-play worker processes on Windows/Linux.

Status (audit SR-17): LEGACY, not production-reachable. Production self-play
runs a single process with thread-based workers and the in-process
``DirectInferenceClient``; nothing in ``scripts/`` or ``python/cli/``
constructs a ``SharedMemoryPool``. The multiprocessing worker path
(``worker.run_worker_process``) and this pool are retained deliberately (its
fail-closed semantics are correct and documented) but are unexercised; if the
path is ever revived it must first be covered by concurrency tests.
"""

from __future__ import annotations

import atexit
import functools
import logging
from multiprocessing import shared_memory
import threading
import weakref
import numpy as np

from python.constants import NUM_ACTIONS, NUM_PLANES

logger = logging.getLogger(__name__)

# Registry of active SharedMemoryPool instances via weak references (ZC-280)
# to avoid memory leaks caused by atexit holding strong references to bound methods.
_ACTIVE_POOLS: weakref.WeakSet[SharedMemoryPool] = weakref.WeakSet()
_POOL_LOCK = threading.Lock()
_ATEXIT_REGISTERED: bool = False


def _atexit_cleanup() -> None:
    """Atexit handler that closes and unlinks all surviving active pools."""
    with _POOL_LOCK:
        surviving = list(_ACTIVE_POOLS)
        _ACTIVE_POOLS.clear()
    for pool in surviving:
        try:
            if getattr(pool, "is_creator", False):
                pool.cleanup()
            else:
                pool.close()
        except Exception as e:
            logger.debug(
                "atexit cleanup failed for pool %s: %s",
                getattr(pool, "name_prefix", "unknown"),
                e,
            )


def _ensure_atexit_registered() -> None:
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(_atexit_cleanup)
        _ATEXIT_REGISTERED = True


class SharedMemoryPool:
    """Manages shared memory segments for leaf state inputs and network evaluation outputs."""

    def __init__(
        self,
        name_prefix: str,
        capacity: int = 4096,
        in_channels: int = NUM_PLANES,
        height: int = 8,
        width: int = 8,
        num_actions: int = NUM_ACTIONS,
        create: bool = False,
    ) -> None:
        self.name_prefix = name_prefix
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if in_channels <= 0 or height <= 0 or width <= 0:
            raise ValueError(f"input dims must be positive, got {(in_channels, height, width)}")
        if num_actions <= 0:
            raise ValueError(f"num_actions must be positive, got {num_actions}")
        self.capacity = capacity
        self.in_channels = in_channels
        self.height = height
        self.width = width
        self.num_actions = num_actions
        self.is_creator = create

        self.shm_names = {
            "inputs": f"{name_prefix}_inputs",
            "policy": f"{name_prefix}_policy",
            "wdl": f"{name_prefix}_wdl",
            "versions": f"{name_prefix}_versions",
            "req_ids": f"{name_prefix}_req_ids",
            "moves_left": f"{name_prefix}_moves_left",
        }

        self.shapes = {
            "inputs": (capacity, in_channels, height, width),
            "policy": (capacity, num_actions),
            "wdl": (capacity, 3),
            "versions": (capacity,),
            "req_ids": (capacity,),
            # Adoption ADP-12: per-slot moves-left, written by the inference
            # server when the search asks for it. One value per evaluated leaf.
            "moves_left": (capacity,),
        }

        self.dtypes = {
            "inputs": np.float32,
            "policy": np.float32,
            "wdl": np.float32,
            "versions": np.int32,
            "req_ids": np.int64,
            "moves_left": np.float32,
        }

        self.shm_blocks: dict[str, shared_memory.SharedMemory] = {}
        self.arrays: dict[str, np.ndarray] = {}

        try:
            for key, name in self.shm_names.items():
                shape = self.shapes[key]
                dtype = self.dtypes[key]
                size_bytes = int(np.prod(shape) * np.dtype(dtype).itemsize)

                if create:
                    # If existing segment with same name exists, unlink it first
                    try:
                        old_shm = shared_memory.SharedMemory(name=name)
                        old_shm.close()
                        try:
                            old_shm.unlink()
                        except (PermissionError, FileNotFoundError, OSError) as e:
                            logger.warning("Failed to unlink stale segment %s: %s", name, e)
                    except FileNotFoundError:
                        pass
                    shm = shared_memory.SharedMemory(name=name, create=True, size=size_bytes)
                else:
                    shm = shared_memory.SharedMemory(name=name, create=False)
                    if shm.size < size_bytes:
                        shm.close()
                        raise ValueError(
                            f"Shared segment {name} size {shm.size} < expected {size_bytes}"
                        )

                self.shm_blocks[key] = shm
                self.arrays[key] = np.ndarray(shape, dtype=dtype, buffer=shm.buf[:size_bytes])
                if create:
                    self.arrays[key].fill(0)

            if create:
                with _POOL_LOCK:
                    _ACTIVE_POOLS.add(self)
                    _ensure_atexit_registered()

        except (OSError, ValueError, TypeError) as e:
            logger.error("Failed to initialize shared memory pool: %s", e)
            self.cleanup()
            raise

    @property
    def inputs(self) -> np.ndarray:
        return self.arrays["inputs"]

    @property
    def policy(self) -> np.ndarray:
        return self.arrays["policy"]

    @property
    def wdl(self) -> np.ndarray:
        return self.arrays["wdl"]

    @property
    def versions(self) -> np.ndarray:
        return self.arrays["versions"]

    @property
    def req_ids(self) -> np.ndarray:
        return self.arrays["req_ids"]

    @property
    def moves_left(self):
        """Moves-left channel (ADP-12), or ``None`` on a pool built without one."""
        return self.arrays.get("moves_left")

    def close(self) -> None:
        """Close shared memory handles."""
        with _POOL_LOCK:
            _ACTIVE_POOLS.discard(self)
        for shm in self.shm_blocks.values():
            try:
                shm.close()
            except (OSError, ValueError) as e:
                logger.debug("shm close failed: %s", e)
        self.shm_blocks.clear()
        self.arrays.clear()

    def cleanup(self) -> None:
        """Close and unlink shared memory blocks if creator."""
        with _POOL_LOCK:
            _ACTIVE_POOLS.discard(self)
        for shm in list(self.shm_blocks.values()):
            try:
                shm.close()
            except (OSError, ValueError) as e:
                logger.debug("shm close failed: %s", e)
            if self.is_creator:
                try:
                    shm.unlink()
                except (OSError, ValueError) as e:
                    logger.debug("shm unlink failed: %s", e)
        self.shm_blocks.clear()
        self.arrays.clear()

    def __enter__(self) -> "SharedMemoryPool":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.is_creator:
            self.cleanup()
        else:
            self.close()

    def __del__(self) -> None:
        try:
            if getattr(self, "is_creator", False):
                self.cleanup()
            else:
                self.close()
        except Exception:
            pass


class WorkerSlotAllocator:
    """Partitions the SharedMemoryPool slots among worker processes.

    Note: ``slots_per_worker = capacity // num_workers``; when ``capacity`` is
    not divisible by ``num_workers``, the trailing ``capacity % num_workers``
    slots remain unallocated.
    """

    def __init__(self, num_workers: int, capacity: int = 4096) -> None:
        if num_workers <= 0:
            raise ValueError(f"num_workers must be > 0, got {num_workers}")
        if capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        self.num_workers = num_workers
        self.capacity = capacity
        self.slots_per_worker = capacity // num_workers

    def get_worker_slots(self, worker_id: int) -> range:
        if not 0 <= worker_id < self.num_workers:
            raise ValueError(f"worker_id {worker_id} out of range [0, {self.num_workers})")
        start = worker_id * self.slots_per_worker
        end = start + self.slots_per_worker
        return range(start, end)


@functools.lru_cache(maxsize=128)
def _func_accepts_return_moves_left(fn: Any) -> bool:
    import inspect

    try:
        return "return_moves_left" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def accepts_return_moves_left(callable_obj: Any) -> bool:
    """Whether a ``predict_batch``/client callable accepts ``return_moves_left`` (cached)."""
    target = getattr(callable_obj, "__func__", callable_obj)
    try:
        return _func_accepts_return_moves_left(target)
    except TypeError:
        import inspect

        try:
            return "return_moves_left" in inspect.signature(callable_obj).parameters
        except (TypeError, ValueError):
            return False
