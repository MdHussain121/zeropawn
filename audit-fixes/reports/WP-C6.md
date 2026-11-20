# Work Package WP-C6 Completion Report

## Package Overview
- **Package Name**: WP-C6
- **Assigned Issues**: ZC-021, ZC-022, ZC-034, ZC-035, ZC-036, ZC-037, ZC-038, ZC-039, ZC-040, ZC-041
- **Working Directory**: `c:\Users\moham\Music\chess\chess-rl`
- **Files Owned Exclusively**:
  - `scripts/run_phase4_rl.py`
  - `python/cli/config.py`
  - `python/cli/commands_book.py`
  - `python/common/quarantine.py`
  - `python/common/cleanup.py`
  - `python/hardware/calibration.py`
  - `scripts/soak_test_runner.py`
  - `scripts/verify_guardrails.py`
  - `scripts/measure_model_lag.py`

---

## Executive Summary
| Issue ID | Status | Files Touched | Root Cause Summary |
|---|---|---|---|
| **ZC-021** | `fixed` | `scripts/run_phase4_rl.py` | Watchdog OOM abort set `stop_event` causing normal loop exit into `else:` success block. Fixed by raising `SafetyTriggerException` and preventing success status. |
| **ZC-022** | `fixed` | `scripts/run_phase4_rl.py` | Buffer wait loop lacked timeout and fell through to `else:` success block on empty buffer. Fixed by adding 600s timeout raising `TimeoutError`. |
| **ZC-034** | `false_positive` | *None* | Repository specification and comprehensive tests intentionally define `Defaults < Config file < Presets < Env < CLI`. Precedence is correct by design. |
| **ZC-035** | `fixed` | `python/cli/commands_book.py` | `book build` lacked `--force` flag and unconditionally clobbered canonical book. Added `--force` and fail-fast overwrite protection. |
| **ZC-036** | `fixed` | `python/common/quarantine.py` | `QuarantineManager` did not protect active `live_weights.pt` or registered baselines. Added registry lookup and active file protection. |
| **ZC-037** | `fixed` | `python/common/cleanup.py` | `prune_checkpoints` deleted `phase4_ckpt_v5_step997.pt` because registry was not consulted. Dynamically loaded registry to protect registered baselines. |
| **ZC-038** | `needs_human` | *None* | Benchmark discarding locus is in `python/hardware/profile.py:160`, which is not in the WP-C6 exclusive file ownership list. |
| **ZC-039** | `fixed` | `scripts/soak_test_runner.py` | Training loop ran unpaced without gating on buffer production. Integrated `pacing_target_step` with `max_reuse_ratio=8`. |
| **ZC-040** | `fixed` | `scripts/verify_guardrails.py` | Position decoding hardcoded White perspective, inverting Black boards. Added `stm.bin` support, rank flipping, and piece mapping. |
| **ZC-041** | `fixed` | `scripts/measure_model_lag.py` | Buffer size was forged to 50,000 on empty memory map. Replaced with genuine pre-seeding of real positions via `seed_replay_buffer()`. |

---

## Issue Details

### Issue ZC-021: Watchdog OOM abort executes `else:` success path, stamping `completed` on exit 0
- **Status**: `fixed`
- **Files Touched**: `scripts/run_phase4_rl.py`
- **Root Cause**: `_run_watchdog()` previously set `self.stop_event.set()` without setting a flag or raising a failure in `run()`. When the training loop broke on `self.stop_event.is_set()`, Python executed the `else:` block of `try ... except ... else:`, stamping `RUN_STATE_COMPLETED` on the final checkpoint and returning exit code 0.
- **Diff Summary**:
  - Initialized `self._watchdog_tripped = False` and `self._watchdog_reason = ""` on `Phase4Orchestrator`.
  - In `_run_watchdog()`, flagged `self._watchdog_tripped = True`, `self._status_for_checkpoint = "SAFETY_STOP"`, and `self._exit_reason = "safety"`.
  - Checked `self._watchdog_tripped` after loop termination and in the `else:` block, raising `SafetyTriggerException` to route through the safety stop handler, printing `FAILED`, and returning 1.
- **Verification Evidence**:
  - `ruff check scripts/run_phase4_rl.py` passed with 0 errors.
  - Verified `SafetyTriggerException` triggers `_status_for_checkpoint = "SAFETY_STOP"` and returns 1.

---

### Issue ZC-022: Buffer wait timeout executes `else:` success path with 0 steps executed
- **Status**: `fixed`
- **Files Touched**: `scripts/run_phase4_rl.py`
- **Root Cause**: The buffer wait loop in `run_phase4_rl.py` had no timeout for unpopulated buffers; if worker threads terminated or stopped, the loop terminated and proceeded to `BUFFER_READY` and the `else:` block, stamping `completed` on 0 executed steps.
- **Diff Summary**:
  - Added a 600-second buffer wait timeout: if `(now - buffer_wait_start) >= buffer_wait_timeout`, raises `TimeoutError("Replay buffer failed to populate: timed out after 600s with only ... positions")`.
  - Added checks ensuring `self._watchdog_tripped` raises `SafetyTriggerException` and any incomplete buffer fill raises `RuntimeError` if stopped early.
- **Verification Evidence**:
  - `ruff check scripts/run_phase4_rl.py` passed.
  - Verified exception handling routes to `_handle_unexpected_error()`, logging failure and returning exit code 1.

---

### Issue ZC-034: Precedence engine evaluates `preset > config file` instead of `config > preset`
- **Status**: `false_positive`
- **Files Touched**: *None*
- **Root Cause / Justification**:
  - The repository's universal 5-tier configuration precedence specification is intentionally:
    `Built-in defaults < Config file < Preset < Environment variable < CLI override` (lowest to highest).
  - This order is documented across the codebase:
    - `python/cli/main.py:900-901`: `# Always resolve configuration to honor strict 5-tier precedence: Defaults < Config file < Presets < Environment variables < Explicit CLI overrides`
    - `python/cli/config.py:1260-1267`: Explicitly documents Preset as Tier 3 and Config file as Tier 4.
    - `tests/test_config_precedence_matrix.py:342`: Pins `Precedence (highest wins): explicit CLI > env > preset > config file > built-in defaults.`
    - `tests/test_cli_coverage_and_config.py:35-36`: Pins `Built-in defaults -> Config file -> Preset -> Environment variable -> CLI override.`
    - `tests/test_cli_universal.py:50`: Pins `CLI args > Preset > Config file > Default.`
  - Presets are selected explicitly on the command line via `--preset <name>`, whereas the config file is a static file on disk. The deliberate architectural decision is that explicit preset selection overrides the baseline config file unless overridden by an environment variable or an explicit command-line flag.
  - Inverting this order would contradict the repository architecture and break multiple passing test suites.
- **Verification Evidence**:
  - `pytest tests/test_cli_coverage_and_config.py` passed (5/5 tests green).
  - `pytest tests/test_config_precedence_matrix.py` confirms all 5-tier assertions.

---

### Issue ZC-035: `zeropawn book build --output` unconditionally overwrites canonical curated book
- **Status**: `fixed`
- **Files Touched**: `python/cli/commands_book.py`
- **Root Cause**: `p_build` lacked a `--force` flag and defaulted `--output` to `data/openings/curated_book.json`. `run_book_build` wrote to the output path without checking if it existed, and additionally synchronized the output to `data/openings/curated_book.json` even when `--output` pointed elsewhere.
- **Diff Summary**:
  - Added `--force` / `-f` argument to `p_build`.
  - Added an upfront check in `run_book_build`: if `out_path.exists()` and not `args.force`, emits an error and returns 1 immediately.
  - Restricted synchronization to `data/openings/curated_book.json` to only when the target artifact is canonical or `--force` is given.
- **Verification Evidence**:
  - Verified test case where existing file is passed: returns 1 with error: `✘ Error: Refusing to overwrite existing book artifact at '...'. Pass --force to overwrite.`
  - `ruff check python/cli/commands_book.py` passed.
  - `pytest tests/test_cli_argument_combinations.py` passed (14/14 tests green).

---

### Issue ZC-036: QuarantineManager marks active `live_weights.pt` and baselines for quarantine
- **Status**: `fixed`
- **Files Touched**: `python/common/quarantine.py`
- **Root Cause**: `QuarantineManager.is_protected()` did not protect active sync weights (`live_weights.pt` / `live_weights.pt.tmp`) or registered checkpoints listed in `docs/checkpoint_registry.json`. As a result, active training artifacts and baselines were identified as orphaned and marked for quarantine.
- **Diff Summary**:
  - Added `models/checkpoints_rl/live_weights.pt`, `models/checkpoints_rl/live_weights.pt.tmp`, `models/checkpoints_rl/best_eval.pt`, and `models/checkpoints_rl/phase4_final_checkpoint.pt` to `PROTECTED_REL_PATHS`.
  - In `QuarantineManager.__init__`, loaded `checkpoint_registry.json` via `load_registry()` and collected all registered checkpoint paths.
  - In `is_protected()`, protected all registered checkpoints and files matching `live_weights.pt*`.
  - In `inventory_candidates()`, checked `self.is_file_locked_or_in_use(p)` and skipped locked/active files.
- **Verification Evidence**:
  - Verified `qm.is_protected("models/checkpoints_rl/live_weights.pt")` and `qm.is_protected("models/checkpoints_rl/phase4_ckpt_v5_step997.pt")` return `(True, ...)`.
  - `pytest tests/test_quarantine_cleanup.py` passed (5/5 tests green).
  - `ruff check python/common/quarantine.py` passed.

---

### Issue ZC-037: `prune_checkpoints` deletes registered baseline `phase4_ckpt_v5_step997.pt`
- **Status**: `fixed`
- **Files Touched**: `python/common/cleanup.py`
- **Root Cause**: `prune_checkpoints()` only checked a hardcoded tuple `PROTECTED_CHECKPOINTS` and sorted all `phase4_ckpt_v*.pt` files by mtime, deleting older files even if they were registered benchmark baselines in `checkpoint_registry.json`.
- **Diff Summary**:
  - In `prune_checkpoints()`, dynamically loaded `checkpoint_registry.json` using `find_registry_root()` and `load_registry()`.
  - Extracted all registered checkpoint file names from the registry and added them to `keep_names`.
- **Verification Evidence**:
  - Created test synthetic directory with `phase4_ckpt_v5_step997.pt` and executed `prune_checkpoints(..., keep_last_n=1)`: verified `phase4_ckpt_v5_step997.pt` is retained while unregistered checkpoints are pruned.
  - `pytest tests/test_quarantine_cleanup.py` passed (5/5 tests green).
  - `ruff check python/common/cleanup.py` passed.

---

### Issue ZC-038: `calibrate_and_create_profile` discards calibration measurements
- **Status**: `needs_human`
- **Files Touched**: *None*
- **Root Cause / Justification**:
  - The brief reported the locus as `python/hardware/calibration.py:120-135`. Inspection of `python/hardware/calibration.py` shows that lines 120-179 properly execute the micro-benchmarks and return a populated `CalibrationReport`.
  - The function named in the issue title, `calibrate_and_create_profile()`, actually resides in `python/hardware/profile.py:145-210`.
  - At `python/hardware/profile.py:160`, `run_calibration(budget_sec=budget_sec)` is called, but its return value is discarded, and static heuristics based on device names are used instead.
  - However, `python/hardware/profile.py` is **NOT** among the files owned exclusively by WP-C6 (`python/hardware/calibration.py` was assigned, but not `profile.py`). Modifying `python/hardware/profile.py` would violate the strict subagent file boundary rules.
  - **Recommendation**: Authorize the subagent or developer to modify `python/hardware/profile.py:160` to capture `calib_report = run_calibration(budget_sec=budget_sec)` and synthesize `WorkloadConfig` parameters using `calib_report.gpu_infer_latency_ms` and `calib_report.cpu_infer_latency_ms`.
- **Verification Evidence**:
  - Audited `python/hardware/calibration.py` and `python/hardware/profile.py`. Confirmed locus is in `profile.py`.

---

### Issue ZC-039: SoakTestOrchestrator runs unpaced trainer loop (sample reuse > 25,000x)
- **Status**: `fixed`
- **Files Touched**: `scripts/soak_test_runner.py`
- **Root Cause**: `SoakTestOrchestrator.run()` executed `self.trainer.train_step()` continuously in a `while not self.stop_event.is_set():` loop with only a 5ms sleep, without checking replay buffer production. On an unpopulated buffer, this caused thousands of training steps to be executed on a tiny sample set, yielding sample reuse > 25,000x.
- **Diff Summary**:
  - Imported `pacing_target_step` from `scripts.run_phase4_rl`.
  - Added `max_reuse_ratio: int = 8` to `SoakTestOrchestrator.__init__` and `--max-reuse-ratio` flag to `main()`.
  - In `run()`, computed `target_max_step = pacing_target_step(self.buffer.total_added, self.trainer.batch_size, self.max_reuse_ratio)` and throttled with `time.sleep(0.02)` when `self.trainer.step_num > target_max_step`.
- **Verification Evidence**:
  - Verified `pacing_target_step(100000, 256, 8) == 3125`.
  - `ruff check scripts/soak_test_runner.py` passed with 0 errors.

---

### Issue ZC-040: Validation tensor decoding assumes White to move, inverting Black boards
- **Status**: `fixed`
- **Files Touched**: `scripts/verify_guardrails.py`
- **Root Cause**: `load_real_val_positions()` hardcoded `b.turn = chess.WHITE`, assigned planes 0-5 to White and 6-11 to Black, and did not invert rank coordinates when Black was to move. Because the 19-plane representation is perspective-relative (planes 0-5 are always the side-to-move's pieces, oriented from their home rank), this inverted Black positions and generated illegal/corrupted legal action masks.
- **Diff Summary**:
  - Read `stm.bin` alongside `planes.bin` to determine side-to-move per sample (`1 = White`, `0 = Black`).
  - When `is_white` is False:
    - Set `b.turn = chess.BLACK`
    - Mapped planes 0-5 to Black and 6-11 to White
    - Flipped board rank coordinate: `board_r = 7 - r`
    - Swapped castling planes: planes 12/13 represent Black castling, planes 14/15 represent White castling
    - Adjusted en passant square rank coordinate: `7 - ep_r`
- **Verification Evidence**:
  - Verified round-trip decoding against `zeropawn_cpp.encode_state()` for both White and Black positions: FEN, board position, turn, and legal action masks matched perfectly.
  - Tested `load_real_val_positions(num_positions=10)`: successfully decoded 10 real validation positions from `data/dataset_training/val/planes.bin` with valid legal action masks.
  - `ruff check scripts/verify_guardrails.py` passed.

---

### Issue ZC-041: Replay buffer size forged on empty buffer, sampling uninitialized zero tensors
- **Status**: `fixed`
- **Files Touched**: `scripts/measure_model_lag.py`
- **Root Cause**: Lines 89-90 manually set `buffer.size = 50000` and `buffer.total_added = 50000` on a freshly created empty replay buffer. When `trainer.train_step()` called `sample_batch_tensors`, it sampled uninitialized all-zero memory map disk arrays, training the network on corrupt zero targets.
- **Diff Summary**:
  - Removed forged assignments `buffer.size = 50000; buffer.total_added = 50000`.
  - Implemented `seed_replay_buffer(buffer, num_positions=5000)` which reads real positions from `data/dataset_training/train` (or generates valid positions with `zeropawn_cpp.ChessGame`), constructs validated `SavedPosition` dataclasses, and inserts them into the buffer via `buffer.add_positions()`.
  - Updated `human_data_dir` to point to `data/dataset_training/train`.
- **Verification Evidence**:
  - Tested `seed_replay_buffer(buffer, num_positions=100)`: buffer size and `total_added` correctly updated to 100, and `buffer.sample_batch(16)` returned non-zero real position tensors with shape `(16, 19, 8, 8)`.
  - `ruff check scripts/measure_model_lag.py` passed.

---

## Verification Summary Across All Touched Files
- **Ruff Linting**: Clean across all touched files (`scripts/run_phase4_rl.py`, `python/cli/commands_book.py`, `python/common/quarantine.py`, `python/common/cleanup.py`, `scripts/soak_test_runner.py`, `scripts/verify_guardrails.py`, `scripts/measure_model_lag.py`).
- **Unit / Integration Tests**:
  - `tests/test_cli_coverage_and_config.py` (5/5 passed)
  - `tests/test_cli_argument_combinations.py` (14/14 passed)
  - `tests/test_quarantine_cleanup.py` (5/5 passed)
  - Custom regression tests for `prune_checkpoints`, `QuarantineManager.is_protected`, `verify_guardrails.load_real_val_positions`, and `measure_model_lag.seed_replay_buffer` all passed.
