"""High-Throughput GPU Inference Server for AlphaZero-style Self-Play.

Contract Specifications:
- Python, PyTorch, bfloat16 mixed precision.
- Channels-last memory format for Tensor Core optimization.
- Batches 256-512 leaves per GPU call with a short max-wait timeout.
- Dynamic checkpoint hot-reloading without server or worker restarts.
- Every response tagged with current monotonic model version.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import queue
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from python.model.chess_net import ChessNet
from python.selfplay.ipc import SharedMemoryPool

logger = logging.getLogger(__name__)


class InferenceServer:
    """GPU-accelerated batched inference server for MCTS self-play."""

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        min_batch_size: int = 256,
        max_batch_size: int = 512,
        max_wait_ms: float = 3.0,
        use_bfloat16: bool = True,
        channels_last: bool = True,
    ) -> None:
        """Construct the inference server.

        BATCH-TUNING PARAMETERS — ``min_batch_size``, ``max_batch_size`` and
        ``max_wait_ms`` (audit S4-08) — are consumed ONLY by the legacy SHM
        serving loop (``run_inference_server_process`` below; SR-17 legacy
        path with zero production callers). The production path is
        ``DirectInferenceClient`` → :meth:`predict_batch`, whose batch size is
        capped by the worker's ``WorkerBatchAggregator`` (max_batch_size =
        num_concurrent_games), NOT by these knobs: passing them does not tune
        production batching.

        One exception: ``max_batch_size`` additionally normalizes the live
        ``batch_fill_rate`` telemetry (:attr:`avg_batch_fill_rate`,
        :meth:`get_window_stats` — both driven by ``predict_batch``), so
        changing it re-scales that recorded metric even without the SHM loop.

        The parameters are retained (not deleted) because the SHM path is
        intentionally kept (SR-17).
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.min_batch_size = min_batch_size
        self.max_batch_size = max_batch_size
        self.max_wait_sec = max_wait_ms / 1000.0
        self.use_bfloat16 = use_bfloat16 and self.device.type == "cuda"
        self.channels_last = channels_last
        self.model_version = 0

        # High-priority CUDA stream to avoid stalling self-play during background training
        if self.device.type == "cuda":
            try:
                self.stream = torch.cuda.Stream(device=self.device, priority=-1)
            except Exception:
                self.stream = torch.cuda.Stream(device=self.device)
        else:
            self.stream = None

        # Hot-reload lock: load_checkpoint() swaps weights in place while
        # predict_batch() forwards may be running. Takers: predict grabs the
        # module reference under this lock and forwards outside it (lock-free
        # steady state); load holds it for the whole swap (predicts stall
        # only during a reload, ~1s for 8.6M params). No torn reads.
        # Created before any load_checkpoint() call in __init__ and it is the
        # ONLY lock instance (audit L-2: a second allocation used to replace
        # this one after construction; one lock, created before first use).
        self._weights_lock = threading.RLock()

        # Hot-reload outcome tracking (audit L-3): a failed candidate never
        # touches the active model, but the failure must be observable —
        # callers compare model_version and/or read these fields instead of
        # scraping logs.  ``active_checkpoint_path`` is the identity of the
        # weights currently being served (None = in-memory/unbacked).
        self.last_reload_error: Optional[str] = None
        self.reload_failure_count: int = 0
        self.active_checkpoint_path: Optional[str] = None

        # Load or create model
        if model is not None:
            self.model = model.to(self.device)
        elif checkpoint_path:
            # An empty-string path means "no checkpoint requested" (same as
            # None); a REAL path that fails to load raises — the fail-closed
            # contract below. The file is read exactly ONCE (audit S3-09): the
            # shapes for construction and the weights come from the same
            # in-memory mapping, so no second deserialization and no window
            # where construction and adoption could observe different file
            # contents.
            try:
                ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            except Exception as e:
                raise RuntimeError(
                    f"Checkpoint '{checkpoint_path}' is unreadable or invalid: {e}. "
                    "Refusing to construct a random-init model (fail-closed)."
                ) from e
            try:
                self._adopt_checkpoint(checkpoint_path, ckpt)
            except Exception as e:
                # Fail-closed at construction time: unlike a hot reload (which
                # keeps the active weights and records the failure), there are
                # no active weights yet — raising beats silently serving a
                # random-init model.
                raise RuntimeError(
                    f"Checkpoint '{checkpoint_path}' is invalid: {e}. "
                    "Refusing to serve a random-init model (fail-closed)."
                ) from e
        else:
            # Explicit no-weights construction: caller opted into an (untrained)
            # random-init ChessNet.
            self.model = ChessNet(num_blocks=12, num_filters=128).to(self.device)

        if self.channels_last and self.device.type == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)

        self.model.eval()

        # Telemetry metrics (synchronized by _window_lock; ZC-281)
        self.total_evaluations = 0
        self.total_batches = 0
        self.total_batch_size_sum = 0
        self.total_inference_time_sec = 0.0
        self._window_lock = threading.Lock()
        self._window_evaluations = 0
        self._window_batches = 0
        self._window_time_sec = 0.0

    def _create_model_from_checkpoint(self, path: str, ckpt: Optional[Any] = None) -> nn.Module:
        """Inspect checkpoint and construct appropriate network.

        When ``ckpt`` is given it is the ALREADY-LOADED checkpoint mapping for
        ``path`` (audit S3-09: the caller reads the file once and passes the
        mapping down instead of having this method re-read the same path);
        when ``ckpt`` is None the file is loaded here (kept for direct callers).

        Fails closed (Stage A §5): an unreadable or structurally invalid
        checkpoint raises instead of silently constructing a random-init
        ChessNet — a silent fallback here previously let runs proceed with
        random weights while logging only an exception.
        """
        if ckpt is None:
            try:
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
            except Exception as e:
                raise RuntimeError(
                    f"Checkpoint '{path}' is unreadable or invalid: {e}. "
                    "Refusing to construct a random-init model (fail-closed)."
                ) from e
        if isinstance(ckpt, dict) and str(ckpt.get("checkpoint_type", "")).lower() == "connect4":
            # The shared self-play pipeline serves Connect4 checkpoints too;
            # constructing ChessNet here broke every non-chess run (ZC-022).
            from python.model.connect4_net import Connect4Net

            return Connect4Net()
        state_dict = self._checkpoint_state_dict(ckpt)
        num_blocks = ckpt.get("num_blocks", 12) if isinstance(ckpt, dict) else 12
        num_filters = ckpt.get("num_filters", 128) if isinstance(ckpt, dict) else 128
        if isinstance(state_dict, dict):
            block_indices = [
                int(k.split(".")[1])
                for k in state_dict
                if k.startswith("blocks.") and len(k.split(".")) > 1 and k.split(".")[1].isdigit()
            ]
            if block_indices:
                num_blocks = max(block_indices) + 1
            # Infer filters from weight shapes when the header lacks them
            # (bare {"model": ...} checkpoints): stem conv out-channels.
            stem = state_dict.get("stem_conv.weight", None)
            if stem is not None and hasattr(stem, "shape") and len(stem.shape) == 4:
                num_filters = int(stem.shape[0])
        return ChessNet(num_blocks=num_blocks, num_filters=num_filters)

    @staticmethod
    def _checkpoint_state_dict(ckpt: Any) -> Any:
        """Extract the weights mapping from every supported checkpoint shape.

        ``_adopt_checkpoint`` accepted ``model_state_dict`` while
        ``_create_model_from_checkpoint`` did not, so the same file constructed
        an empty model on one path (ZC-132).
        """
        if not isinstance(ckpt, dict):
            return ckpt
        return ckpt.get(
            "model",
            ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)),
        )

    def _record_reload_failure(self, path: str, what: str, reason: str) -> int:
        """Record a rejected hot-reload candidate; return the unchanged version.

        The active model is untouched by construction (the candidate is only
        ever a fresh off-side module).  This helper makes the failure
        observable: an ERROR log naming the retained weights, a machine-
        readable ``last_reload_error``, and a failure counter.
        """
        # These fields are read by other threads to decide whether the served
        # weights advanced; mutate them under the same lock as model_version
        # (ZC-197).
        with self._weights_lock:
            self.last_reload_error = f"{path}: {what}: {reason}"
            self.reload_failure_count += 1
            version = self.model_version
            active = self.active_checkpoint_path or "<in-memory>"
        logger.error(
            "HOT-RELOAD FAILED (%s): %s — the checkpoint was NOT activated; keeping "
            "active weights %s (model version %d). Reason: %s",
            what,
            path,
            active,
            version,
            reason,
        )
        return version

    def load_checkpoint(self, path: str, sync_event: Optional[Any] = None) -> int:
        """Hot-reload model weights without restarting server.

        Double-buffered swap: the new weights are loaded into a FRESH module
        off to the side, then published under the hot-reload lock by swapping
        the reference. In-flight forwards keep the old module alive by
        refcount and are never torn. Increments model_version monotonically
        and tags all future responses. The file is deserialized exactly once
        (audit S3-09); shape inference and weight adoption share that mapping
        (see :meth:`_adopt_checkpoint`).

        Failure contract (audit L-3): a missing, unreadable, structurally
        invalid, or architecture-incompatible candidate never touches the
        active model.  The returned version then equals the pre-call version
        (success always increments) and ``last_reload_error`` /
        ``reload_failure_count`` record why.  ``_hot_reload_and_report`` is
        the loud wrapper used by the serving loop.
        """
        curr_stream = (
            torch.cuda.current_stream(self.device)
            if (self.device.type == "cuda" and torch.cuda.is_available())
            else None
        )
        if sync_event is not None:
            if curr_stream is not None:
                try:
                    curr_stream.wait_event(sync_event)
                except Exception as e:
                    logger.debug("wait_event failed on current stream: %s", e)
            if self.stream is not None:
                try:
                    self.stream.wait_event(sync_event)
                except Exception as e:
                    logger.debug("wait_event failed on stream: %s", e)

        logger.info(f"Loading checkpoint from {path}...")
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
        except Exception as e:
            logger.exception("Failed to load checkpoint %s; keeping old weights", path)
            return self._record_reload_failure(path, "unreadable checkpoint", str(e))
        return self._adopt_checkpoint(path, ckpt)

    def _adopt_checkpoint(self, path: str, ckpt: Any) -> int:
        """Publish an ALREADY-LOADED checkpoint mapping as the served weights.

        Single-read contract (audit S3-09): ``load_checkpoint`` reads the file
        once and hands the mapping here; shape inference
        (``_create_model_from_checkpoint``) and the weight copy both consume
        that same mapping, so the previous second ``torch.load`` of the same
        path is gone. An inter-load file change can no longer occur by
        construction — shapes and weights always come from one consistent
        deserialization, so the swap fails closed on exactly the same inputs
        as before (any file the old code would have accepted is accepted, any
        input it would have rejected is rejected).

        Failure contract: a structurally invalid candidate never touches the
        active model — the version is unchanged and the failure is recorded
        (same as :meth:`load_checkpoint`).
        """
        # Determine state dict key
        if isinstance(ckpt, dict):
            if "model" in ckpt:
                state_dict = ckpt["model"]
            elif "model_state_dict" in ckpt:
                state_dict = ckpt["model_state_dict"]
            elif "state_dict" in ckpt:
                state_dict = ckpt["state_dict"]
            else:
                state_dict = ckpt
        else:
            state_dict = ckpt

        # Build the replacement module off to the side (no lock needed).
        # Audit RL-39: the .to()/copy_ kernels below are enqueued on the
        # CALLER's current stream; record a completion event for them so the
        # serving stream can be ordered behind the copies before the new
        # weights are published (the pre-push sync_event only orders work
        # submitted before this method was entered).
        copy_done_event = None
        try:
            new_model = self._create_model_from_checkpoint(path, ckpt=ckpt).to(self.device)
            new_model.load_state_dict(state_dict)
            new_model.eval()
            if self.channels_last and self.device.type == "cuda":
                new_model = new_model.to(memory_format=torch.channels_last)
            if self.device.type == "cuda" and torch.cuda.is_available():
                copy_done_event = torch.cuda.Event()
                copy_done_event.record()
        except Exception as e:
            logger.exception("Invalid checkpoint %s; keeping old weights", path)
            return self._record_reload_failure(path, "invalid checkpoint", str(e))
        if copy_done_event is not None and self.stream is not None:
            try:
                self.stream.wait_event(copy_done_event)
            except Exception as e:
                logger.debug("wait_event failed on stream: %s", e)
        # On --resume the checkpoint records the run's model_version; restarting
        # at 1 made every fresh position look stale against it (ZC-074).
        saved_version = 0
        if isinstance(ckpt, dict):
            try:
                saved_version = int(ckpt.get("model_version", 0) or 0)
            except (TypeError, ValueError):
                saved_version = 0
        with self._weights_lock:
            self.model = new_model
            self.model_version = max(self.model_version, saved_version) + 1
            new_version = self.model_version
            self.active_checkpoint_path = str(path)
            self.last_reload_error = None
        logger.info("Successfully reloaded checkpoint %s. New model version: %d", path, new_version)
        return new_version

    def load_state_dict_weights(
        self,
        state_dict: Dict[str, Any],
        sync_event: Optional[Any] = None,
    ) -> int:
        """Hot-reload model weights directly from state_dict without hitting disk.

        Safe across streams and devices: waits on sync_event if provided,
        constructs new model instance off to the side, transfers tensors to
        self.device, and publishes under the hot-reload lock.

        Same failure contract as :meth:`load_checkpoint` (audit L-3): on
        rejection the version is unchanged and ``last_reload_error`` records
        the reason; the caller (RLTrainer.push_weights) fail-closes on the
        version delta so trainer and server weights never diverge.
        """
        if not state_dict:
            raise ValueError("Cannot load empty state_dict")
        curr_stream = (
            torch.cuda.current_stream(self.device)
            if (self.device.type == "cuda" and torch.cuda.is_available())
            else None
        )
        if sync_event is not None:
            if curr_stream is not None:
                try:
                    curr_stream.wait_event(sync_event)
                except Exception as e:
                    logger.debug("wait_event failed on current stream: %s", e)
            if self.stream is not None:
                try:
                    self.stream.wait_event(sync_event)
                except Exception as e:
                    logger.debug("wait_event failed on stream: %s", e)

        # Audit RL-39 / ZC-019: the dev_state transfer, load_state_dict copy_
        # kernels and the channels_last conversion run on the caller's current
        # stream (e.g. stream 0 during a weight push). We must ensure the
        # current stream waits on sync_event before extracting parameters, and
        # record a completion event for the copies so the serving stream
        # waits on it BEFORE the swap publishes new_model — preventing any
        # concurrent forward pass or copy kernel from racing.
        copy_done_event = None
        try:
            with self._weights_lock:
                cur_blocks = getattr(self.model, "num_blocks", 12)
                cur_filters = getattr(self.model, "num_filters", 128)
                is_connect4 = type(self.model).__name__ == "Connect4Net"
            if is_connect4:
                # Dispatch on the served model type instead of hardcoding
                # ChessNet (ZC-022).
                new_model = type(self.model)().to(self.device)
            else:
                new_model = ChessNet(num_blocks=cur_blocks, num_filters=cur_filters).to(
                    self.device
                )
            dev_state = {
                k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                for k, v in state_dict.items()
            }
            new_model.load_state_dict(dev_state)
            new_model.eval()
            if self.channels_last and self.device.type == "cuda":
                new_model = new_model.to(memory_format=torch.channels_last)
            if self.device.type == "cuda" and torch.cuda.is_available():
                copy_done_event = torch.cuda.Event()
                copy_done_event.record(curr_stream)
        except Exception as e:
            logger.exception("Failed to load state_dict weights; keeping old weights")
            return self._record_reload_failure("<state_dict push>", "invalid state dict", str(e))

        if copy_done_event is not None and self.stream is not None:
            try:
                self.stream.wait_event(copy_done_event)
            except Exception as e:
                logger.debug("wait_event failed on stream: %s", e)

        with self._weights_lock:
            self.model = new_model
            self.model_version += 1
            new_version = self.model_version
            self.active_checkpoint_path = "<state_dict push>"
            self.last_reload_error = None
        if self.stream is not None:
            # Do not retire the old module until the serving stream finished any
            # forward that still references it (ZC-161).
            try:
                self.stream.synchronize()
            except Exception as e:
                logger.debug("stream synchronize after weight push failed: %s", e)
            if torch.cuda.is_available():
                logger.info(
                    "CUDA memory after weight push: allocated=%.1f MiB reserved=%.1f MiB",
                    torch.cuda.memory_allocated(self.device) / (1024**2),
                    torch.cuda.memory_reserved(self.device) / (1024**2),
                )
        logger.info(f"Successfully reloaded weights from state_dict. New version: {new_version}")
        return new_version

    @property
    def reload_ok(self) -> bool:
        """True when the most recent reload attempt (if any) succeeded."""
        return self.last_reload_error is None

    @torch.no_grad()
    def _predict_impl(
        self,
        states: Union[torch.Tensor, np.ndarray],
        return_probs: bool = False,
        return_moves_left: bool = False,
    ) -> Tuple[np.ndarray, ...]:
        """Shared batched forward inference helper.

        When ``return_probs`` is False, returns ``(policy_logits, wdl_logits, version)``.
        When ``return_probs`` is True, computes ``softmax(policy_logits)`` and
        ``P(win) - P(loss)`` on the inference device in ``float32`` before
        transferring to host NumPy arrays.
        """
        stream_ctx = (
            torch.cuda.stream(self.stream) if self.stream is not None else contextlib.nullcontext()
        )
        with stream_ctx:
            if isinstance(states, np.ndarray):
                states_t = torch.from_numpy(states).to(self.device, non_blocking=True)
            else:
                states_t = states.to(self.device, non_blocking=True)

            if self.channels_last and self.device.type == "cuda":
                states_t = states_t.to(memory_format=torch.channels_last)

            start_time = time.perf_counter()
            # Grab the module reference under the hot-reload lock; the forward
            # below then runs lock-free on a module no reload can mutate.
            with self._weights_lock:
                model = self.model
                current_version = self.model_version

            with torch.inference_mode():
                # Forward pass with bfloat16 mixed precision on CUDA
                # ADP-12: the aux (moves-left) head is computed only when the
                # caller asked for it, so the default path is unchanged.
                ml_t = None
                forward = (
                    model.forward_with_aux
                    if return_moves_left and hasattr(model, "forward_with_aux")
                    else model
                )
                if self.use_bfloat16:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        fwd_out = forward(states_t)
                else:
                    fwd_out = forward(states_t)
                if len(fwd_out) == 3:
                    p_logits, w_logits, ml_t = fwd_out
                else:
                    p_logits, w_logits = fwd_out

                if return_probs:
                    p_probs = torch.softmax(p_logits.float(), dim=-1)
                    w_probs = torch.softmax(w_logits.float(), dim=-1)
                    scalar_vals = w_probs[:, 0] - w_probs[:, 2]
                    out_a_np = p_probs.cpu().numpy()
                    out_b_np = scalar_vals.cpu().numpy()
                else:
                    out_a_np = p_logits.float().cpu().numpy()
                    out_b_np = w_logits.float().cpu().numpy()

            elapsed = time.perf_counter() - start_time
            batch_size = states_t.shape[0]

            # Update telemetry under lock (ZC-281)
            with self._window_lock:
                self.total_evaluations += batch_size
                self.total_batches += 1
                self.total_batch_size_sum += batch_size
                self.total_inference_time_sec += elapsed
                self._window_evaluations += batch_size
                self._window_batches += 1
                self._window_time_sec += elapsed

        if return_moves_left:
            ml_np = None if ml_t is None else ml_t.reshape(-1).float().cpu().numpy()
            return out_a_np, out_b_np, current_version, ml_np
        return out_a_np, out_b_np, current_version

    @torch.no_grad()
    def predict_batch(
        self,
        states: Union[torch.Tensor, np.ndarray],
        return_moves_left: bool = False,
    ) -> Tuple[np.ndarray, ...]:
        """Perform batched forward inference on input states.

        Args:
            states: Input tensor/array of shape (B, C, H, W).

        Returns:
            Tuple of (policy_logits (B, num_actions), wdl_logits (B, 3), model_version).
        """
        return self._predict_impl(
            states, return_probs=False, return_moves_left=return_moves_left
        )

    @torch.no_grad()
    def predict_probs_batch(
        self,
        states: Union[torch.Tensor, np.ndarray],
        return_moves_left: bool = False,
    ) -> Tuple[np.ndarray, ...]:
        """Perform batched forward inference and compute softmax/value on-device.

        Avoids 4672-way NumPy softmax under the Python GIL on worker threads.

        Returns:
            Tuple of (policy_probs (B, num_actions) float32, scalar_values (B,) float32, model_version).
        """
        return self._predict_impl(
            states, return_probs=True, return_moves_left=return_moves_left
        )

    @property
    def avg_batch_fill_rate(self) -> float:
        """Average batch fill relative to max_batch_size."""
        with self._window_lock:
            if self.total_batches == 0:
                return 0.0
            return (self.total_batch_size_sum / self.total_batches) / self.max_batch_size

    @property
    def current_fill_rate(self) -> float:
        """Non-destructive current batch fill rate from accumulated totals."""
        if self.total_batches == 0:
            return 0.0
        return self.avg_batch_fill_rate

    def get_window_stats(self) -> Tuple[float, float, float]:
        """Returns and resets (avg_batch_size, avg_latency_ms, batch_fill_rate) since last call."""
        with self._window_lock:
            batches = self._window_batches
            evals = self._window_evaluations
            time_sec = self._window_time_sec
            self._window_batches = 0
            self._window_evaluations = 0
            self._window_time_sec = 0.0
        if batches == 0:
            return 0.0, 0.0, 0.0
        avg_batch_size = evals / batches
        avg_latency_ms = (time_sec / batches) * 1000.0
        fill_rate = avg_batch_size / max(1, self.max_batch_size)
        return avg_batch_size, avg_latency_ms, fill_rate


def _hot_reload_and_report(server: InferenceServer, checkpoint_path: str) -> int:
    """Apply one hot-reload request and make non-activation loud (audit L-3).

    ``load_checkpoint`` keeps the active weights on failure; this wrapper
    turns the silent-stale outcome into an explicit, orchestrator-visible
    ERROR naming the retained weights and the recorded failure reason.
    Success is exactly "the returned version increased".
    """
    version_before = server.model_version
    new_version = server.load_checkpoint(checkpoint_path)
    if new_version == version_before:
        logger.error(
            "HOT-RELOAD REQUEST DID NOT ACTIVATE: %s (still model version %d, active "
            "weights %s). Continuing with the existing weights. Reason: %s",
            checkpoint_path,
            version_before,
            getattr(server, "active_checkpoint_path", None) or "<in-memory>",
            getattr(server, "last_reload_error", None) or "unknown",
        )
    return new_version


def _accepts_moves_left(predict_batch: Any) -> bool:
    """Whether a ``predict_batch`` peer accepts the ``return_moves_left`` kwarg.

    The legacy SHM serving loop must tolerate a monkeypatched or wrapped
    ``predict_batch`` that predates the ADP-12 moves-left channel: passing the
    kwarg blindly kills the server thread with a TypeError and every worker
    waiting on its completion event.
    """
    try:
        return "return_moves_left" in inspect.signature(predict_batch).parameters
    except (TypeError, ValueError):
        return False


def run_inference_server_process(
    shm_pool_prefix: str,
    capacity: int,
    in_channels: int,
    height: int,
    width: int,
    num_actions: int,
    request_queue: Any,
    worker_events: Dict[int, Any],
    stop_event: Any,
    reload_queue: Optional[Any] = None,
    checkpoint_path: Optional[str] = None,
    min_batch_size: int = 256,
    max_batch_size: int = 512,
    max_wait_ms: float = 3.0,
    device: Optional[str] = None,
) -> None:
    """LEGACY multiprocessing entry point for the Shared-Memory Inference Server.

    Status (audit SR-17): not production-reachable. The active runtime uses the
    in-process ``InferenceServer`` + ``DirectInferenceClient`` pair; nothing in
    ``scripts/`` or ``python/cli/`` starts this process, and its worker-side
    counterpart (``worker.run_worker_process``) is equally unused. Retained
    deliberately together with ``python/selfplay/ipc.py``; reviving the path
    requires the concurrency tests in
    ``tests/test_selfplay_replay_remediation.py`` to cover it first.
    """
    logger.info("Initializing SharedMemoryPool inside inference server process...")
    shm_pool = SharedMemoryPool(
        name_prefix=shm_pool_prefix,
        capacity=capacity,
        in_channels=in_channels,
        height=height,
        width=width,
        num_actions=num_actions,
        create=False,
    )

    server = InferenceServer(
        checkpoint_path=checkpoint_path,
        device=device,
        min_batch_size=min_batch_size,
        max_batch_size=max_batch_size,
        max_wait_ms=max_wait_ms,
    )

    max_wait_sec = max_wait_ms / 1000.0

    try:
        pending_requests: List[Dict[str, Any]] = []
        first_arrival_time: Optional[float] = None

        while not stop_event.is_set():
            # Check for hot-reload requests (coalesce to latest path only)
            if reload_queue is not None:
                try:
                    latest_ckpt = None
                    while True:
                        new_ckpt = reload_queue.get_nowait()
                        if new_ckpt == "STOP":
                            return
                        latest_ckpt = new_ckpt
                except queue.Empty:
                    pass
                if latest_ckpt is not None:
                    try:
                        _hot_reload_and_report(server, latest_ckpt)
                    except (RuntimeError, OSError, KeyError, ValueError) as e:
                        logger.error("Failed to hot-reload checkpoint %s: %s", latest_ckpt, e)

            # Compute remaining wait timeout
            timeout = None
            if pending_requests and first_arrival_time is not None:
                elapsed = time.monotonic() - first_arrival_time
                timeout = max(0.0, max_wait_sec - elapsed)
            else:
                timeout = 0.005  # Sleep briefly if nothing pending

            try:
                msg = request_queue.get(timeout=timeout)
                while True:
                    if msg is None or msg == "STOP":
                        return
                    worker_id, slot_indices, req_id = msg
                    if worker_id not in worker_events:
                        logger.warning("Unknown worker_id %s; ignoring request", worker_id)
                    else:
                        slot_list = list(slot_indices)
                        if not slot_list:
                            # An empty slot list made the loop spin at 100% CPU while
                            # the client waited forever (ZC-131).
                            logger.warning(
                                "Empty slot list from worker %s; ignoring request", worker_id
                            )
                        elif any(not 0 <= int(s) < capacity for s in slot_list):
                            logger.warning(
                                "Slot indices out of bounds [0, %s); ignoring", capacity
                            )
                        else:
                            arr_time = time.monotonic()
                            if not pending_requests:
                                first_arrival_time = arr_time
                            pending_requests.append(
                                {
                                    "worker_id": worker_id,
                                    "slot_indices": slot_list,
                                    "req_id": req_id,
                                    "unprocessed_slots": list(slot_list),
                                    "arrival_time": arr_time,
                                }
                            )
                    # Drain already-queued items without blocking so batches fill (ZC-196).
                    if sum(len(r["unprocessed_slots"]) for r in pending_requests) >= max_batch_size:
                        break
                    msg = request_queue.get_nowait()
            except queue.Empty:
                pass

            # Determine whether to execute batch
            total_pending_slots = sum(len(r["unprocessed_slots"]) for r in pending_requests)
            should_run = False
            if pending_requests:
                elapsed = (
                    time.monotonic() - first_arrival_time
                    if first_arrival_time is not None
                    else 0.0
                )
                if total_pending_slots >= min_batch_size:
                    should_run = True
                elif elapsed >= max_wait_sec:
                    should_run = True

            if should_run and pending_requests:
                current_batch_slots: List[int] = []
                requests_in_batch: List[Tuple[Dict[str, Any], int]] = []
                remaining_capacity = max_batch_size

                for req in pending_requests:
                    unprocessed = req["unprocessed_slots"]
                    if not unprocessed:
                        continue

                    if len(unprocessed) <= remaining_capacity:
                        current_batch_slots.extend(unprocessed)
                        requests_in_batch.append((req, len(unprocessed)))
                        remaining_capacity -= len(unprocessed)
                    else:
                        # Request exceeds remaining capacity.
                        # Chunk requests larger than max_batch_size (ZC-083) or when batch is empty:
                        if len(unprocessed) > max_batch_size or not current_batch_slots:
                            chunk_size = min(len(unprocessed), remaining_capacity)
                            chunk = unprocessed[:chunk_size]
                            current_batch_slots.extend(chunk)
                            requests_in_batch.append((req, chunk_size))
                            remaining_capacity -= chunk_size
                        break

                    if remaining_capacity <= 0:
                        break

                if not current_batch_slots:
                    continue

                # Extract input tensor slice from shared memory
                try:
                    batch_inputs = np.copy(shm_pool.inputs[current_batch_slots])
                    # ADP-12: carry moves-left over the shared-memory channel
                    # when both the pool and the caller provide for it. A peer
                    # that predates the channel (a monkeypatched or wrapped
                    # predict_batch without the kwarg) is called without it and
                    # its 3-tuple is handled below, as in SelfPlayWorker.
                    want_mlh = shm_pool.arrays.get("moves_left") is not None
                    predict_batch = server.predict_batch
                    pass_mlh = want_mlh and _accepts_moves_left(predict_batch)
                    if pass_mlh:
                        prediction = predict_batch(batch_inputs, return_moves_left=True)
                    else:
                        prediction = predict_batch(batch_inputs)
                    if len(prediction) == 4:
                        p_np, w_np, version, ml_np = prediction
                    else:
                        p_np, w_np, version = prediction
                        ml_np = None
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower():
                        raise
                    logger.warning("CUDA OOM in predict_batch; emptying cache and retrying batch once")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    try:
                        if pass_mlh:
                            prediction = predict_batch(batch_inputs, return_moves_left=True)
                        else:
                            prediction = predict_batch(batch_inputs)
                        if len(prediction) == 4:
                            p_np, w_np, version, ml_np = prediction
                        else:
                            p_np, w_np, version = prediction
                            ml_np = None
                    except RuntimeError as retry_err:
                        if "out of memory" not in str(retry_err).lower():
                            raise
                        logger.exception("CUDA OOM persisted on retry; failing pending requests")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                        # ZC-081: Drain the entire pending queue and signal error sentinels to all queued requests
                        drained_from_queue: List[Tuple[int, Any, int]] = []
                        stop_received = False
                        while True:
                            try:
                                msg = request_queue.get_nowait()
                                if msg is None or msg == "STOP":
                                    stop_received = True
                                    break
                                drained_from_queue.append(msg)
                            except queue.Empty:
                                break

                        shm_pool.versions[current_batch_slots] = -1

                        for req in pending_requests:
                            w_id = req["worker_id"]
                            r_id = req["req_id"]
                            s_idx = [int(s) for s in req["slot_indices"] if 0 <= int(s) < capacity]
                            if not s_idx:
                                continue
                            shm_pool.versions[s_idx] = -1
                            shm_pool.req_ids[s_idx] = r_id
                            if w_id in worker_events:
                                worker_events[w_id].set()

                        for w_id, s_indices, r_id in drained_from_queue:
                            # Bound-check queued slot indices before touching the
                            # shared pool (ZC-194).
                            s_list = [int(s) for s in list(s_indices) if 0 <= int(s) < capacity]
                            if not s_list:
                                continue
                            shm_pool.versions[s_list] = -1
                            shm_pool.req_ids[s_list] = r_id
                            if w_id in worker_events:
                                worker_events[w_id].set()

                        pending_requests = []
                        first_arrival_time = None
                        if stop_received:
                            break
                        continue

                # Write results back to shared memory
                shm_pool.policy[current_batch_slots] = p_np
                shm_pool.wdl[current_batch_slots] = w_np
                shm_pool.versions[current_batch_slots] = version
                if ml_np is not None:
                    ml_arr = shm_pool.arrays.get("moves_left")
                    if ml_arr is not None:
                        ml_arr[current_batch_slots] = ml_np

                # Advance unprocessed slots and signal completed workers (ZC-080, ZC-083)
                for req, slots_count in requests_in_batch:
                    req["unprocessed_slots"] = req["unprocessed_slots"][slots_count:]
                    if not req["unprocessed_slots"]:
                        # All slots for this request have been evaluated
                        shm_pool.req_ids[req["slot_indices"]] = req["req_id"]
                        w_id = req["worker_id"]
                        if w_id in worker_events:
                            worker_events[w_id].set()

                pending_requests = [r for r in pending_requests if r["unprocessed_slots"]]
                if not pending_requests:
                    first_arrival_time = None
                else:
                    first_arrival_time = pending_requests[0].get("arrival_time", time.monotonic())

    finally:
        for req in pending_requests:
            try:
                w_id = req["worker_id"]
                s_idx = [int(s) for s in req["slot_indices"] if 0 <= int(s) < capacity]
                r_id = req["req_id"]
                if s_idx:
                    shm_pool.versions[s_idx] = -1
                    shm_pool.req_ids[s_idx] = r_id
                if w_id in worker_events:
                    worker_events[w_id].set()
            except Exception:
                pass
        # Requests still sitting in the queue would otherwise wait for a
        # process that has already exited; answer them with the error sentinel
        # (ZC-195).
        while True:
            try:
                queued = request_queue.get_nowait()
            except queue.Empty:
                break
            except Exception:
                break
            if queued is None or queued == "STOP":
                continue
            try:
                w_id, s_indices, r_id = queued
                s_list = [int(s) for s in list(s_indices) if 0 <= int(s) < capacity]
                if s_list:
                    shm_pool.versions[s_list] = -1
                    shm_pool.req_ids[s_list] = r_id
                if w_id in worker_events:
                    worker_events[w_id].set()
            except Exception:
                pass
        if shm_pool.is_creator:
            shm_pool.cleanup()
        else:
            shm_pool.close()
        logger.info("Inference server process terminated cleanly.")
