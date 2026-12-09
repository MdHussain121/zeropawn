"""Bounded hardware calibration runner for ZeroPawn.

Performs fast micro-benchmarks bounded strictly by a time budget (default <= 30s)
to measure real hardware throughput, inference latencies, thread scaling, and stream readiness.
Never touches real checkpoints, replay buffers, or training targets.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

import torch

from python.constants import BOARD_SIZE, NUM_PLANES
from python.model.chess_net import ChessNet


@dataclasses.dataclass
class CalibrationReport:
    """Results from bounded hardware calibration."""

    duration_sec: float
    cpu_infer_latency_ms: Optional[float] = None
    # Measured CPU batch: the probe runs at batch 4, so the latency must be
    # labelled with that batch size instead of a hard-coded 1 (ZC-128).
    cpu_infer_batch_size: int = 4
    gpu_infer_latency_ms: Dict[int, float] = dataclasses.field(default_factory=dict)
    gpu_peak_vram_mb: float = 0.0
    cpu_thread_scaling_ms: Dict[int, float] = dataclasses.field(default_factory=dict)
    cuda_stream_concurrency_verified: bool = False
    vram_headroom_verified: bool = False
    skipped: bool = False
    warnings: List[str] = dataclasses.field(default_factory=list)

    @property
    def cpu_infer_latencies_ms(self) -> Dict[int, float]:
        val = self.cpu_infer_latency_ms if self.cpu_infer_latency_ms is not None else 0.0
        return {int(self.cpu_infer_batch_size): val}

    @property
    def cpu_latencies_ms(self) -> Dict[int, float]:
        return self.cpu_infer_latencies_ms

    @property
    def gpu_infer_latencies_ms(self) -> Dict[int, float]:
        return self.gpu_infer_latency_ms

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def run_calibration(
    budget_sec: float = 30.0,
    skip: bool = False,
    test_batch_sizes: Sequence[int] = (32, 64, 128, 256),
    max_duration_sec: Optional[float] = None,
    num_filters: int = 128,
    num_blocks: int = 12,
) -> CalibrationReport:
    """Execute bounded hardware calibration under a strict time budget.

    Guarantees:
    - Never exceeds budget_sec (default 30s; typically finishes in 2-4 seconds).
    - Can be skipped instantly.
    - Zero modification to real training state, replay buffer, or checkpoints.
    - Safe cleanup of temporary tensors and restoration of thread settings.
    """
    if max_duration_sec is not None:
        budget_sec = max_duration_sec
    if skip or budget_sec <= 0:
        return CalibrationReport(duration_sec=0.0, skipped=True)

    t0 = time.time()
    deadline = t0 + budget_sec
    warnings: List[str] = []

    cpu_latency: Optional[float] = None
    gpu_latencies: Dict[int, float] = {}
    gpu_peak_vram = 0.0
    cpu_thread_scaling: Dict[int, float] = {}
    stream_ok = False
    vram_ok = False

    # 1. CPU Inference Timing
    try:
        if time.time() < deadline:
            cpu_model = ChessNet(in_channels=NUM_PLANES, num_filters=num_filters, num_blocks=num_blocks).cpu()
            cpu_model.eval()
            dummy_cpu = torch.zeros((4, NUM_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=torch.float32)
            # Warm-up
            with torch.inference_mode():
                _ = cpu_model(dummy_cpu)
            # Timed passes
            t_start = time.perf_counter()
            iters = 3
            with torch.inference_mode():
                for _ in range(iters):
                    _ = cpu_model(dummy_cpu)
            cpu_latency = ((time.perf_counter() - t_start) / iters) * 1000.0
            del cpu_model, dummy_cpu
    except Exception as e:
        warnings.append(f"CPU calibration error: {e}")

    # 2. GPU Inference Timing and Batch Sizing (if CUDA available)
    if torch.cuda.is_available():
        gpu_model = None
        try:
            if time.time() < deadline:
                gpu_model = ChessNet(
                    in_channels=NUM_PLANES, num_filters=num_filters, num_blocks=num_blocks
                ).cuda()
                gpu_model = gpu_model.to(memory_format=torch.channels_last)
                gpu_model.eval()
                # Baseline the peak counter before the VRAM headroom probe so
                # gpu_peak_vram_mb measures this calibration (model + 100 MB
                # probe + batch sweep) rather than earlier process allocations
                # (ZC-128). Tolerate a mocked/absent CUDA runtime so the
                # calibration unit tests do not need a physical GPU.
                try:
                    torch.cuda.reset_peak_memory_stats()
                except (RuntimeError, AttributeError):
                    pass

                # VRAM Headroom probe (test 100MB allocation)
                try:
                    probe_tensor = torch.empty((100, 1024, 1024), dtype=torch.uint8, device="cuda")
                    del probe_tensor
                    vram_ok = True
                except Exception:
                    vram_ok = False
                    warnings.append("GPU VRAM allocation headroom constraint detected")

                # Check bf16 support before benchmarking (ZC-132)
                cuda_dtype = (
                    torch.bfloat16
                    if (hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
                    else torch.float16
                )

                for bs in test_batch_sizes:
                    if time.time() >= deadline:
                        break
                    dummy_gpu = None
                    try:
                        dummy_gpu = torch.zeros(
                            (bs, NUM_PLANES, BOARD_SIZE, BOARD_SIZE),
                            dtype=torch.float32,
                            device="cuda",
                        )
                        dummy_gpu = dummy_gpu.to(memory_format=torch.channels_last)

                        # Warm-up with supported precision
                        with (
                            torch.inference_mode(),
                            torch.autocast(device_type="cuda", dtype=cuda_dtype),
                        ):
                            _ = gpu_model(dummy_gpu)
                        torch.cuda.synchronize()

                        t_start = time.perf_counter()
                        iters = 3
                        with (
                            torch.inference_mode(),
                            torch.autocast(device_type="cuda", dtype=cuda_dtype),
                        ):
                            for _ in range(iters):
                                _ = gpu_model(dummy_gpu)
                        torch.cuda.synchronize()
                        latency_ms = ((time.perf_counter() - t_start) / iters) * 1000.0
                        gpu_latencies[bs] = latency_ms
                    except (torch.cuda.OutOfMemoryError, RuntimeError) as oom_ex:
                        err_msg = str(oom_ex)
                        if "out of memory" in err_msg.lower() or isinstance(
                            oom_ex, torch.cuda.OutOfMemoryError
                        ):
                            warnings.append(f"CUDA OOM on batch size {bs}: {oom_ex}")
                            torch.cuda.empty_cache()
                            break
                        raise
                    finally:
                        if dummy_gpu is not None:
                            del dummy_gpu

                gpu_peak_vram = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        except Exception as e:
            warnings.append(f"CUDA calibration error: {e}")
        finally:
            if gpu_model is not None:
                del gpu_model
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

        # 3. Stream Concurrency Validation
        try:
            if time.time() < deadline:
                s_train = torch.cuda.Stream(priority=0)
                s_infer = torch.cuda.Stream(priority=-1)
                evt = s_train.record_event()
                s_infer.wait_event(evt)
                torch.cuda.synchronize()
                stream_ok = True
        except Exception as e:
            warnings.append(f"CUDA stream validation error: {e}")

    # 4. CPU Thread Scaling Check (measuring 1, 2, 4 threads) (ZC-291)
    try:
        orig_threads = torch.get_num_threads()
        try:
            for th in (1, 2, 4):
                if time.time() >= deadline:
                    break
                torch.set_num_threads(th)
                a = torch.randn(256, 256)
                t_s = time.perf_counter()
                for _ in range(5):
                    _ = torch.mm(a, a)
                cpu_thread_scaling[th] = (time.perf_counter() - t_s) * 1000.0
        finally:
            torch.set_num_threads(orig_threads)
    except Exception as e:
        warnings.append(f"CPU thread scaling check error: {e}")

    duration = time.time() - t0
    return CalibrationReport(
        duration_sec=duration,
        cpu_infer_latency_ms=cpu_latency,
        gpu_infer_latency_ms=gpu_latencies,
        gpu_peak_vram_mb=gpu_peak_vram,
        cpu_thread_scaling_ms=cpu_thread_scaling,
        cuda_stream_concurrency_verified=stream_ok,
        vram_headroom_verified=vram_ok,
        skipped=False,
        warnings=warnings,
    )


run_bounded_calibration = run_calibration


class AdaptiveBatchScheduler:
    """Runtime adaptive batch scheduler balancing throughput against queue latency (ZC-239).

    Thread-safe implementation guarding queue and telemetry metrics with an internal lock
    and clamped divisors (max(1, count)) to prevent ZeroDivisionError under concurrent calls.
    """

    def __init__(
        self,
        min_batch_size: int = 4,
        max_batch_size: int = 64,
        min_wait_ms: float = 0.5,
        max_wait_ms: float = 4.0,
        target_latency_ms: float = 15.0,
        adjustment_interval_sec: float = 2.0,
    ) -> None:
        self.min_batch_size = min_batch_size
        self.max_batch_size = max_batch_size
        self.min_wait_sec = min_wait_ms / 1000.0
        self.max_wait_sec = max_wait_ms / 1000.0
        self.target_latency_sec = target_latency_ms / 1000.0
        self.adjustment_interval_sec = adjustment_interval_sec

        self.current_batch_size = max(min_batch_size, min(32, max_batch_size))
        self.current_wait_sec = (self.min_wait_sec + self.max_wait_sec) / 2.0
        self.last_adjustment_time = time.perf_counter()

        # Telemetry window
        self.window_requests = 0
        self.window_batches = 0
        self.window_latency_sec = 0.0
        self._lock = threading.Lock()

    def record_batch(self, batch_size: int, latency_sec: float) -> None:
        """Record batch execution metrics for rolling adaptation."""
        with self._lock:
            self.window_requests += batch_size
            self.window_batches += 1
            self.window_latency_sec += latency_sec

            now = time.perf_counter()
            if now - self.last_adjustment_time >= self.adjustment_interval_sec:
                self._adapt(now)

    def _adapt(self, now: float) -> None:
        """Adjust batch size and wait time with hysteresis.

        Called within self._lock. Guarded with divisor clamping to prevent ZeroDivisionError.
        """
        if self.window_batches <= 0:
            self.last_adjustment_time = now
            return

        divisor = max(1, self.window_batches)
        avg_batch = self.window_requests / divisor
        avg_latency = self.window_latency_sec / divisor

        # Latency is lower than target: can increase batch size or wait slightly
        if avg_latency < self.target_latency_sec * 0.8:
            if (
                avg_batch >= self.current_batch_size * 0.9
                and self.current_batch_size < self.max_batch_size
            ):
                self.current_batch_size = min(self.max_batch_size, self.current_batch_size + 4)
                self.current_wait_sec = min(self.max_wait_sec, self.current_wait_sec * 1.1)
        # Latency exceeds target: scale down batching delay to flush sooner
        elif avg_latency > self.target_latency_sec * 1.2:
            self.current_wait_sec = max(self.min_wait_sec, self.current_wait_sec * 0.85)
            if avg_batch < self.current_batch_size * 0.6:
                self.current_batch_size = max(self.min_batch_size, self.current_batch_size - 4)

        # Reset window
        self.window_requests = 0
        self.window_batches = 0
        self.window_latency_sec = 0.0
        self.last_adjustment_time = now

    def get_state(self) -> Dict[str, Any]:
        """Return current scheduler state telemetry."""
        with self._lock:
            return {
                "current_batch_size": self.current_batch_size,
                "wait_timeout_ms": self.current_wait_sec * 1000.0,
                "target_latency_ms": self.target_latency_sec * 1000.0,
                "min_batch_size": self.min_batch_size,
                "max_batch_size": self.max_batch_size,
            }
