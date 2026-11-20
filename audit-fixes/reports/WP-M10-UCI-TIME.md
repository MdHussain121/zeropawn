# WP-M10-UCI-TIME Remediation Report

## IDs Remediated
- **ZC-221**: Broken stdout pipe on GUI disconnect crashes with unhandled exception.
- **ZC-222**: `go ponder` exits and moves before `ponderhit`.
- **ZC-223**: `score cp` raises on non-finite root value, discarding best move.
- **ZC-224**: `max(10, ...)` simulation cap clamp forces late abort on slow CPU.
- **ZC-225**: EWMA throughput inflated by transposition cache hits to 20,000 sims/s.

---

## Changes

### ZC-221
- **Locus**: `python/uci/uci_engine.py` (lines 213-225, 768-778, 1133-1160)
- Implemented `_write_stdout(self, text: str, flush: bool = True) -> bool`: catches `BrokenPipeError` on stdout writes/flushes, sets `self._broken_pipe = True` and triggers clean termination via `self._stop_event.set()`.
- Routed all protocol output writes across `UCIEngine` (`uci`, `isready`, `setoption`, `position`, `search_and_respond`, `_search_worker`) through `_write_stdout`.
- Wrapped `handle_line()` and `run_stdio_loop()` to catch `BrokenPipeError` cleanly and exit without unhandled tracebacks when a chess GUI disconnects abruptly.
- Wrapped `main()` entry point to exit with return code `0` on `BrokenPipeError`.

### ZC-222
- **Locus**: `python/uci/uci_engine.py` (lines 182-184, 226-231, 574, 588, 616, 679, 712, 1070-1090, 1114-1126)
- Added `self._is_pondering: bool` and `self._ponder_event = threading.Event()` for ponder synchronization.
- Fixed `go` argument parsing to treat `ponder` as a value-less flag (preventing it from swallowing subsequent parameters such as `wtime` or `movetime`).
- Implemented `_wait_for_ponder(self)`: when in ponder mode (`self._is_pondering is True`), the engine pauses emission of `bestmove` until `ponderhit` (or `stop`/`quit`) is received.
- Added UCI protocol handler for `cmd == "ponderhit"`, which clears `_is_pondering` and signals `_ponder_event` to unblock `bestmove` emission.
- Updated `stop`, `quit`, and `_wait_for_running_search` to clear `_is_pondering` and release any waiting ponder threads promptly.

### ZC-223
- **Locus**: `python/uci/uci_engine.py` (lines 666-676)
- Fixed centipawn score calculation in `search_and_respond()` when `res.root_value` is non-finite (`NaN`, `+inf`, `-inf`).
- Clamped non-finite scores safely:
  - `NaN` clamps to `0` centipawns (standard neutral evaluation for undefined/missing evaluation).
  - `+inf` clamps to `+10000` centipawns.
  - `-inf` clamps to `-10000` centipawns.
  - Extreme finite values are bounded to $[-10000, 10000]$ cp.
- Prevents `int(root_val * 400)` from throwing `ValueError: cannot convert float NaN to integer` or `OverflowError: cannot convert float infinity to integer`, which previously triggered fallback degradation and discarded the calculated `best_action`.

### ZC-224
- **Locus**: `python/uci/uci_engine.py` (lines 255-258, 290, 305, 309, 313)
- Replaced rigid `max(10, ...)` clamps in `allocate_time()` with `max(1, ...)`.
- Allows `go nodes <n>` to scale down to 1 simulation (e.g. `go nodes 1`).
- Allows `movetime` and clocked time allocations on slow CPUs or tight time controls to allocate 1–9 simulations instead of forcing at least 10 simulations, preventing late search aborts and time forfeits.

### ZC-225
- **Locus**: `python/uci/time_management.py` (lines 141-169), `python/uci/uci_engine.py` (lines 185-186, 370-382, 513, 532, 638-641, 663-664, 746-747)
- Added tracking of genuine neural network evaluations (`self._search_eval_count` and `self._last_eval_count`) in `UCIEngine._eval_callback` (+1 per leaf eval) and `UCIEngine._eval_batch_callback` (+len(games) per batch eval).
- Updated `SearchTimeManager.record(self, key, sims, elapsed_sec, evals=None)` to compute throughput using `evals` when provided.
- Searches served entirely from the transposition/NN cache (`evals == 0` or `evals <= 0`) are ignored and do not update the rolling EWMA, preventing throughput inflation up to 20,000 sims/s.
- Searches with mixed cache hits count only genuine non-cached evaluations (`count / elapsed_sec`), ensuring subsequent clocked moves receive realistic simulation budgets.

---

## Verification Evidence
- Linting: `ruff check python/uci/ tests/test_wp_m10_remediation.py` passed with 0 errors.
- Pytest test suite `tests/test_wp_m10_remediation.py`: 15 passed in 3.15s:
  - `test_zc221_broken_stdout_pipe_handle_line`: Catches `BrokenPipeError` in `handle_line`, returns False cleanly.
  - `test_zc221_broken_stdout_pipe_search_and_respond`: Catches `BrokenPipeError` in `search_and_respond`.
  - `test_zc221_broken_stdout_pipe_search_worker`: Catches `BrokenPipeError` in `_search_worker`.
  - `test_zc221_broken_stdout_pipe_run_stdio_loop`: Clean exit on broken pipe in stdio loop.
  - `test_zc221_broken_pipe_main_clean_exit`: `main()` exits with 0 on `BrokenPipeError`.
  - `test_zc222_go_ponder_waits_for_ponderhit`: Holds `bestmove` until `ponderhit`.
  - `test_zc222_go_ponder_waits_for_stop`: Holds `bestmove` until `stop`.
  - `test_zc222_go_ponder_argument_parsing`: `go ponder wtime ...` correctly parses arguments.
  - `test_zc223_score_cp_nan_clamped_and_bestmove_preserved`: Clamps NaN to 0 cp and preserves calculated `best_action`.
  - `test_zc223_score_cp_inf_clamped`: Clamps $\pm\inf$ to $\pm 10000$ cp.
  - `test_zc223_score_cp_huge_finite_clamped`: Clamps extreme scores to 10000 cp.
  - `test_zc224_simulation_cap_scales_down_to_1`: Simulation cap scales down to 1 on slow CPU / tight clock.
  - `test_zc225_ewma_throughput_ignores_cache_hit_searches`: Cache hit searches (evals=0) do not poison EWMA.
  - `test_zc225_ewma_throughput_counts_only_genuine_evals`: EWMA throughput counts only genuine leaf evaluations.
  - `test_zc225_uci_engine_tracks_eval_callback_counts`: Tracks evaluation counts across search.
- Full regression suite across all UCI and time management tests:
  `python -m pytest tests/test_uci.py tests/test_uci_cold_start_readiness.py tests/test_uci_stall_safety.py tests/test_time_management.py tests/test_wp_m10_remediation.py`: 55 passed in 20.56s.

---

## Risks
None. All changes preserve the official UCI protocol specification, improve robustness against broken pipes and non-finite evaluations, and maintain strict backward compatibility.
