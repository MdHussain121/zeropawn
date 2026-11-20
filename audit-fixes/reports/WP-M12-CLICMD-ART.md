# WP-M12-CLICMD-ART Audit Remediation Report

## Package Summary
- **Work Package**: WP-M12-CLICMD-ART
- **Subsystems**: CLICMD (CLI Commands), ART (Artifact & Quarantine Lifecycle)
- **Issues Remediated**:
  - **ZC-232**: `zeropawn eval reliability` falls back to hardcoded legacy paths
  - **ZC-233**: KeyboardInterrupt in `commands_train.py` returns exit code 0 instead of 130
  - **ZC-234**: `zeropawn cleanup dry-run` creates `reports/` and writes report files
  - **ZC-235**: `QuarantineManager` verifies missing legacy baseline instead of current
  - **ZC-237**: `cleanup_buffer` deletes `meta.json` from active in-use buffers
- **Files Touched**:
  - `python/cli/commands_eval.py`
  - `python/cli/commands_train.py`
  - `python/cli/commands_cleanup.py`
  - `python/common/quarantine.py`
  - `python/common/cleanup.py`
  - `tests/test_wp_m12_remediation.py`

---

## Detailed Issue Analysis & Remediation

### ZC-232: `zeropawn eval reliability` falls back to hardcoded legacy paths
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: CLICMD
- **Locus**: `python/cli/commands_eval.py:66-74, 150-165`
- **Root Cause**: `run_reliability` did not resolve a default model checkpoint when `--checkpoint` was omitted from CLI arguments. Consequently, `cmd_args` did not include `--checkpoint`, causing downstream `scripts/eval_val_reliability.py` to fall back to hardcoded legacy paths (`models/checkpoints_scaled/best_model.pt` or `phase4_final_checkpoint.pt`), which were either missing or disqualified.
- **Fix**:
  - In `run_reliability()`: resolved default checkpoint path via `get_default_model_path()` (fail-closed through `checkpoint_registry.json`) when `args.checkpoint` is not supplied.
  - Handled `DefaultCheckpointError` cleanly by emitting error block via `print_error()` and returning exit code 1.
  - Passed resolved `--checkpoint <path>` and `model_path=ckpt` to `execute_script_with_monitoring()`.
  - Updated argument parser help message to indicate `(default: auto-detected)` consistent with other eval subcommands.
- **Verification Evidence**:
  - `tests/test_wp_m12_remediation.py::test_zc232_eval_reliability_parser_help`
  - `tests/test_wp_m12_remediation.py::test_zc232_eval_reliability_uses_explicit_checkpoint`
  - `tests/test_wp_m12_remediation.py::test_zc232_eval_reliability_resolves_default_from_registry`
  - `tests/test_wp_m12_remediation.py::test_zc232_eval_reliability_fails_closed_when_default_missing`
- **Risks**: None.

---

### ZC-233: KeyboardInterrupt in `commands_train.py` returns exit code 0 instead of 130
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: CLICMD
- **Locus**: `python/cli/commands_train.py:1255-1257, 1332-1334, 1770-1772`
- **Root Cause**: When a user interrupted training using Ctrl+C (`KeyboardInterrupt`), exception handlers in `run_supervised_training()`, `run_train_connect4()`, and `run_training()` emitted an `INTERRUPTED` summary block with exit code 0 and returned exit code 0. Standard POSIX and CLI conventions require interrupted processes to exit with status code 130 (128 + SIGINT).
- **Fix**:
  - In `run_supervised_training()`: updated `KeyboardInterrupt` handler to pass exit code 130 to `summary_block("INTERRUPTED", ..., 130)` and return 130.
  - In `run_train_connect4()`: updated `KeyboardInterrupt` handler to pass exit code 130 to `summary_block("INTERRUPTED", ..., 130)` and return 130.
  - In `run_training()`: updated `KeyboardInterrupt` handler to pass exit code 130 to `summary_block("INTERRUPTED", ..., 130)` and return 130.
- **Verification Evidence**:
  - `tests/test_wp_m12_remediation.py::test_zc233_keyboard_interrupt_supervised`
  - `tests/test_wp_m12_remediation.py::test_zc233_keyboard_interrupt_connect4`
  - `tests/test_wp_m12_remediation.py::test_zc233_keyboard_interrupt_rl_run`
- **Risks**: None.

---

### ZC-234: `zeropawn cleanup dry-run` creates `reports/` and writes report files
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: CLICMD
- **Locus**: `python/cli/commands_cleanup.py:38-46, 120-130, 143-150, 185-194`
- **Root Cause**: `run_dry_run()` unconditionally invoked `mgr.write_dry_run_reports(manifest)` upon every execution. `write_dry_run_reports()` created `reports/` directory and wrote timestamped markdown and JSON files. A dry run is required to be non-destructive and idempotent, modifying no disk state.
- **Fix**:
  - In `python/cli/commands_cleanup.py`: added `--write-report` flag (default `False`) to both `dry-run` subcommand parser and top-level `cleanup` parser.
  - In `run_dry_run()`: bypassed `mgr.write_dry_run_reports()` unless `getattr(args, "write_report", False)` is explicitly `True`.
  - In summary panel output: indicated that file reporting was skipped during dry-run unless `--write-report` was supplied.
- **Verification Evidence**:
  - `tests/test_wp_m12_remediation.py::test_zc234_cleanup_dry_run_flags_and_parser`
  - `tests/test_wp_m12_remediation.py::test_zc234_run_dry_run_does_not_create_reports`
  - `tests/test_wp_m12_remediation.py::test_zc234_run_dry_run_writes_reports_only_when_requested`
- **Risks**: None.

---

### ZC-235: `QuarantineManager` verifies missing legacy baseline instead of current
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: ART
- **Locus**: `python/common/quarantine.py:30-40, 108-115, 173-195, 273-310, 645-655`
- **Root Cause**: `QuarantineManager` hardcoded `models/checkpoints_scaled/best_model.pt` with hash prefix `79a72ef7` as the required baseline model. That checkpoint was disqualified and superseded by `models/checkpoints_baseline_20261031/best_model.pt` (`ckpt-10-supervised_baseline_20261031`, hash prefix `01cead16`). As a result, `verify_baseline_checkpoint()` failed on clean deployments where the legacy model was absent.
- **Fix**:
  - Updated `EXPECTED_BASELINE_HASH_PREFIX = "01cead16"` and `FULL_BASELINE_SHA256 = "01cead16a445f5a228e78ec85da6f1e68bcf1e6de15c1f3219edda3b544b74ef"`, preserving legacy constants as `LEGACY_BASELINE_*`.
  - In `QuarantineManager.__init__`: initialized `self.baseline_checkpoint` to the designated baseline `models/checkpoints_baseline_20261031/best_model.pt`. When `load_registry()` finds a designated entry with `designated_warm_start: true`, resolved baseline path and expected hash prefix dynamically.
  - In `PROTECTED_REL_PATHS`: retained `"models/checkpoints_scaled/best_model.pt"` to ensure backward compatibility and added `"models/checkpoints_baseline_20261031/best_model.pt"`.
  - In `verify_baseline_checkpoint()`: formats the relative path of the active baseline in error reporting and validates against `self.expected_baseline_prefix`.
  - In `is_protected()`: verifies identity against `self.baseline_checkpoint`.
- **Verification Evidence**:
  - `tests/test_wp_m12_remediation.py::test_zc235_quarantine_manager_active_baseline_defaults`
  - `tests/test_wp_m12_remediation.py::test_zc235_quarantine_manager_verify_success`
  - `tests/test_wp_m12_remediation.py::test_zc235_quarantine_manager_verify_missing`
  - `tests/test_wp_m12_remediation.py::test_zc235_quarantine_manager_protects_both_baselines`
- **Risks**: None.

---

### ZC-237: `cleanup_buffer` deletes `meta.json` from active in-use buffers
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: ART
- **Locus**: `python/common/cleanup.py:70-130`
- **Root Cause**: `cleanup_buffer()` iterated over `BUFFER_FILES` and called `_rm_file(p)` on each file. While `.bin` array files might fail deletion when memory-mapped, `meta.json` is a standard JSON file. In between momentary writes, `meta.json` has no continuously held OS open handle, allowing `_rm_file()` to delete it even while the buffer was actively in use by training processes.
- **Fix**:
  - Implemented `is_file_locked_or_in_use(path: Path) -> bool` to check both companion `.lock` sentinels (e.g. `meta.json.lock`) and direct OS file lock acquisition status.
  - Implemented `is_buffer_in_use(buf: Path) -> bool` to check all buffer lockfiles (`*.lock`, e.g. `flush.lock`, `meta.json.lock`) as well as in-use/locked state of any buffer files in `buf`.
  - In `cleanup_buffer()`: prior to deleting buffer metadata (`meta.json` or `meta.tmp`), checked whether the buffer is active (`is_buffer_in_use()`) or if the metadata file is held (`is_file_locked_or_in_use()`). If active locks or in-use indicators exist, `cleanup_buffer()` skips metadata deletion, increments `stats["failed"]`, and preserves the active buffer state.
- **Verification Evidence**:
  - `tests/test_wp_m12_remediation.py::test_zc237_cleanup_buffer_deletes_inactive_buffer`
  - `tests/test_wp_m12_remediation.py::test_zc237_cleanup_buffer_preserves_meta_when_meta_locked`
  - `tests/test_wp_m12_remediation.py::test_zc237_cleanup_buffer_preserves_meta_when_flush_lock_held`
- **Risks**: None.

---

## Verification & Test Results
- **Test Suite**: `tests/test_wp_m12_remediation.py`
  - Result: 17 passed in 3.32s
- **Linter**: `ruff check python/cli/ python/common/ tests/test_wp_m12_remediation.py`
  - Result: All checks passed (0 errors, 0 warnings)
- **Regression Suite**:
  - `tests/test_quarantine_cleanup.py` (5 passed)
  - `tests/test_cli_clean_standardization.py` (3 passed)
  - `tests/test_wp_h09_sl_ckpt.py` (6 passed)
  - `tests/test_wp_h13_remediation.py` (15 passed)
  - `tests/test_wp_m12_remediation.py` (17 passed)
  - Total: 46 passed in 15.82s
