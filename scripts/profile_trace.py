"""Profile full combined selfplay + training under cProfile to get exact wall-clock breakdown."""

import time
from pathlib import Path
import sys
import os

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

from scripts.bench_selfplay import BenchmarkRunner


import threading


class ThreadAwareProfiler:
    """Thread-aware profiler instrumenting worker, trainer, and main threads (ZC-151)."""

    def __init__(self):
        self.stats: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        self._tls = threading.local()
        self._active = False

    def _profile_func(self, frame, event, arg):
        if not self._active:
            return
        if event in ("call", "c_call"):
            t0 = time.perf_counter()
            if event == "c_call":
                fn = getattr(arg, "__name__", str(arg))
                filename = "<built-in>"
                lineno = 0
            else:
                code = frame.f_code
                fn = code.co_name
                filename = code.co_filename
                lineno = code.co_firstlineno
            stack = getattr(self._tls, "stack", None)
            if stack is None:
                stack = self._tls.stack = []
            stack.append((filename, lineno, fn, t0, 0.0))
        elif event in ("return", "c_return", "c_exception"):
            stack = getattr(self._tls, "stack", None)
            if stack:
                filename, lineno, fn, t0, sub_time = stack.pop()
                t1 = time.perf_counter()
                total = max(0.0, t1 - t0)
                self_time = max(0.0, total - sub_time)
                if stack:
                    pf, pl, pn, pt, ps = stack[-1]
                    stack[-1] = (pf, pl, pn, pt, ps + total)
                key = f"{filename}:{lineno}({fn})"
                with self._lock:
                    if key not in self.stats:
                        self.stats[key] = [0, 0.0, 0.0]
                    s = self.stats[key]
                    s[0] += 1
                    s[1] += self_time
                    s[2] += total

    def start(self):
        self._active = True
        threading.setprofile(self._profile_func)
        sys.setprofile(self._profile_func)

    def stop(self):
        self._active = False
        threading.setprofile(None)
        sys.setprofile(None)

    def format_report(self, top_n: int = 50) -> str:
        lines = [
            f"{'ncalls':>10}  {'tottime':>10}  {'percall':>10}  {'cumtime':>10}  {'percall':>10}  filename:lineno(function)",
            "-" * 80,
        ]
        with self._lock:
            sorted_items = sorted(
                self.stats.items(), key=lambda item: item[1][2], reverse=True
            )[:top_n]
        for key, (ncalls, tottime, cumtime) in sorted_items:
            percall_tot = tottime / ncalls if ncalls > 0 else 0.0
            percall_cum = cumtime / ncalls if ncalls > 0 else 0.0
            lines.append(
                f"{ncalls:>10d}  {tottime:>10.4f}  {percall_tot:>10.4f}  {cumtime:>10.4f}  {percall_cum:>10.4f}  {key}"
            )
        return "\n".join(lines) + "\n"


def main():
    runner = BenchmarkRunner(
        mode="combined",
        warmup_sec=5.0,
        counted_sec=25.0,
        sample_interval=5.0,
        trials=1,
        concurrency=6,
        full_sims=400,
        fast_sims=80,
        output_dir="docs/perf/profile_temp",
    )

    prof = ThreadAwareProfiler()
    prof.start()
    try:
        runner.run_trial(1)
    finally:
        prof.stop()

    out_text = prof.format_report(50)
    out_dir = Path("docs/perf")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "cprofile_combined.txt", "w", encoding="utf-8") as f:
        f.write(out_text)
    top_n = 25
    print(f"\n--- TOP {top_n} CUMULATIVE TIME IN COMBINED RUN ---")
    lines = out_text.splitlines()[: top_n + 2]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
