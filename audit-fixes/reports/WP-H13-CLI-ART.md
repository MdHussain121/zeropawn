# WP-H13-CLI-ART Remediation Report

## Work Package Overview
- **Package**: `WP-H13-CLI-ART`
- **Scope**: CLI framework precedence, argument handling, command options, and artifact/locking/progress governance.
- **Owned Issues**: ZC-118, ZC-119, ZC-120, ZC-121, ZC-122, ZC-123, ZC-124, ZC-125, ZC-126, ZC-127, ZC-128, ZC-129 (12 issues).
- **Test Suite**: `tests/test_wp_h13_remediation.py` (15 passing tests), plus regressions in `tests/test_artifact_path_policy.py`, `tests/test_config_precedence_matrix.py`, and `tests/test_quarantine_cleanup.py`.

---

## Remediated Issues

### ZC-118: Interactive Menu, Wizard, and Quick Run Bypass 5-Tier Precedence
- **Locus**: `python/cli/main.py`, `python/cli/wizard.py`, `python/cli/config.py`
- **Root Cause**: `execute_operation_from_interactive()` and `launch_preset_quick()` directly invoked `parser.parse_args(tokens)` followed by `sub_args.func(sub_args)` without calling `resolve_configuration()` and `propagate_resolved_to_args()`. Furthermore, the interactive wizard initialized arguments from raw `arg.default` rather than checking resolved configuration overrides, and `load_config_file()` did not fall back to `zeropawn.json` when `configs/config.json` was absent.
- **Fix**:
  1. Updated `load_config_file()` in `python/cli/config.py` to check `zeropawn.json` (and `REPO_ROOT / "zeropawn.json"`) as a fallback when `config_path` is None and default file is absent.
  2. Implemented `get_initial_params_for_op()` in `python/cli/main.py` and applied it to `wizard.py` and `main.py` Quick Run / Custom args to pre-populate parameters from resolved non-default configuration overrides (env vars, config file, presets).
  3. In `execute_operation_from_interactive()` and `launch_preset_quick()`, called `resolve_configuration(cli_args=sub_args, raw_argv=tokens)` and `propagate_resolved_to_args(resolved, sub_args, parser=parser)` before invoking `sub_args.func(sub_args)`.
- **Verification**: `test_zc118_load_config_file_zeropawn_json` and `test_zc118_interactive_runner_precedence` in `tests/test_wp_h13_remediation.py`.

### ZC-119: `--resume` on Supervised Parser Not in `CONFIG_REGISTRY.cli_flags`
- **Locus**: `python/cli/config.py`
- **Root Cause**: The `--resume` flag accepted by supervised training was registered neither under `training.resume` nor in `CONFIG_REGISTRY["model.checkpoint"].cli_flags`. Consequently, passing `--resume ckpt.pt` left `model.checkpoint` flagged as unset by CLI, allowing lower-tier defaults or config settings to take precedence.
- **Fix**: Added `--resume` to `CONFIG_REGISTRY["model.checkpoint"].cli_flags` and registered canonical field `training.resume` with alias `resume` and CLI flag `--resume`.
- **Verification**: `test_zc119_resume_registered_in_config_registry` in `tests/test_wp_h13_remediation.py`.

### ZC-120: `-n` on Search Command Not Recognized by `CONFIG_REGISTRY`, Clobbered by Env
- **Locus**: `python/cli/config.py`
- **Root Cause**: `search` exposed `-n` and `--sims`, while `CONFIG_REGISTRY["eval.mcts_sims"]` did not register `--simulations` / `-n` as explicit CLI flags, and `resolve_configuration()` checked only `cf.key` and `cf.alias` for environment variables, missing `ZEROPAWN_SIMULATIONS` and `SIMULATIONS`. As a result, setting `ZEROPAWN_SIMULATIONS=1600` clobbered `zeropawn search -n 100`.
- **Fix**:
  1. Updated `eval.mcts_sims` CLI flags to `["--mcts-sims", "--sims", "--simulations", "-n"]`.
  2. Added `simulations` and `sims` to `ALIAS_MAP`.
  3. Extended `resolve_configuration()` to check `SIMULATIONS`, `SIMS`, `EVAL_SIMULATIONS`, and `EVAL_SIMS` in environment variables and config files for `eval.mcts_sims`.
- **Verification**: `test_zc120_search_n_flag_overrides_simulations_env` and `test_zc120_search_uses_env_when_no_cli_flag` in `tests/test_wp_h13_remediation.py`.

### ZC-121: `--preset` Parameters Not in `CONFIG_REGISTRY` Dropped
- **Locus**: `python/cli/config.py`, `python/cli/commands_train.py`
- **Root Cause**: Preset parameters like `gradient_accumulation_steps`, `verify`, `limit`, `mcts_puzzles`, `suite`, `trials`, `counted_sec`, `batch_sizes`, `concurrencies`, and `delays` were not registered in `CONFIG_REGISTRY`. The configuration resolver dropped them during tier-3 resolution, and `commands_train.py` recomputed `gradient_accumulation_steps = batch_size // 64` unconditionally.
- **Fix**:
  1. Registered all missing preset-tunable parameters in `CONFIG_REGISTRY`: `training.gradient_accumulation_steps`, `training.verify`, `training.max_games`, `eval.limit`, `eval.mcts_puzzles`, `test.suite`, `bench.trials`, `bench.counted_sec`, `bench.batch_sizes`, `bench.concurrencies`, `bench.delays`.
  2. In `commands_train.py`, checked if `gradient_accumulation_steps` was explicitly passed or resolved before falling back to default heuristic `batch_size // 64`.
- **Verification**: `test_zc121_preset_parameters_registered_and_preserved` in `tests/test_wp_h13_remediation.py`.

### ZC-122: `zeropawn bench` Ignores User `--checkpoint`, `--sims`, `--output`
- **Locus**: `python/cli/commands_bench.py`
- **Root Cause**: `run_bench_default()` previously routed to `run_selfplay_bench()` without checking whether the user passed `--checkpoint`, `--sims`, `--output`, or `--batch-sizes`, discarding user-supplied arguments.
- **Fix**: Updated `run_bench_default()` in `commands_bench.py` to inspect `args.checkpoint`, `args.sims`, `args.output`, and `args.batch_sizes`. If any are specified, it routes to `run_batch_sweep(args)`, which passes `--checkpoint`, `--sims`, and `--output` forward to `scripts/benchmark_batch_sweep.py`.
- **Verification**: `test_zc122_bench_forwards_kwargs` in `tests/test_wp_h13_remediation.py`.

### ZC-123: `zeropawn finetune` Multi-Dataset Merge Uncertified and Leaks `_mix_tmp`
- **Locus**: `python/cli/commands_finetune.py`
- **Root Cause**: Multi-dataset merging created a temporary directory directly in `data/` without guaranteed cleanup if training threw an exception or was cancelled, and the merged directory lacked certification verification via `verify_receipt()`.
- **Fix**: Wrapped multi-dataset temporary merging in `tempfile.TemporaryDirectory(dir=str(REPO_ROOT / "data"), prefix="_mix_tmp_")` with guaranteed `cleanup()` in a `finally` block. Added validation receipt certification in `merge_datasets()` and verified the receipt via `verify_receipt()` before training begins.
- **Verification**: `test_zc123_finetune_cleanup_and_receipt` in `tests/test_wp_h13_remediation.py`.

### ZC-124: Train / Validation Dataset Splitting Independent and Uncoupled
- **Locus**: `python/cli/commands_train.py`
- **Root Cause**: When `--train-dir` was supplied without `--val-dir`, the runner fell back to global auto-detection (`data/dataset_training/val`), potentially pairing a custom training dataset with an unrelated validation set.
- **Fix**: Enforced strict validation coupling in `run_supervised_training()`: when `--train-dir` is provided without `--val-dir`, `val_dir` is auto-detected strictly within `train_dir.parent / "val"`. If missing or invalid, training fails immediately with a clear diagnostic instead of silently substituting a mismatched validation split.
- **Verification**: `test_zc124_strict_val_dir_coupling` in `tests/test_wp_h13_remediation.py`.

### ZC-125: `zeropawn puzzles add / import` Corruption on Interrupt
- **Locus**: `python/cli/commands_add_puzzles.py`
- **Root Cause**: When appending or importing puzzles, user interrupts (`Ctrl+C` / `KeyboardInterrupt`) left partially written files or uncleaned `.tmp` files behind, corrupting CSV dataset integrity.
- **Fix**: Added explicit `except KeyboardInterrupt:` blocks in `run_import_puzzles()` and `run_manual_add()`. Cleans up `.tmp` files (`tmp_dst.unlink()`), preserves the original target file, emits a `CANCELLED` summary block, and exits cleanly with standard code 130.
- **Verification**: `test_zc125_puzzle_keyboard_interrupt_tmp_cleanup` in `tests/test_wp_h13_remediation.py`.

### ZC-126: Absolute Host Paths Leaked into `run_manifest.json` Break Portability
- **Locus**: `python/common/artifacts.py`, `python/train/opening_run_manifest.py`, `python/train/train_opening_policy.py`, `python/train/train_supervised.py`
- **Root Cause**: `run_manifest.json` and `dataset_identity` recorded absolute filesystem paths. Moving or cloning the repository checkout invalidated the manifest's dataset provenance checks, falsely triggering `OpeningRunProvenanceError`.
- **Fix**:
  1. Added `to_repo_relative()` and `resolve_repo_relative()` in `python/common/artifacts.py`.
  2. Updated `ResumeProvenance.to_dict()`, `build_run_manifest()`, and `validate_manifest_for_resume()` in `python/train/opening_run_manifest.py` to serialize paths as repo-relative strings.
  3. In `validate_manifest_for_resume()`, normalized dataset identities using `to_repo_relative()` before comparing, ensuring compatibility across different host roots.
  4. Updated `train_opening_policy.py` and `train_supervised.py` to use `to_repo_relative()` when recording paths into metadata and manifests.
- **Verification**: `test_zc126_repo_relative_paths` and `test_zc126_manifest_validation_across_moved_roots` in `tests/test_wp_h13_remediation.py`.

### ZC-127: Broken Console Pipes Crash Progress Reporter and Abort Training Run
- **Locus**: `python/common/progress.py`
- **Root Cause**: When CLI output was piped to tools like `head` or `less` that closed the pipe early, writing progress lines or diagnostics threw an unhandled `BrokenPipeError`, crashing hours-long training runs.
- **Fix**: Wrapped stream writes and flushes in `_flush_print()`, `_flush_print_stderr()`, `emit_report()`, `emit_error()`, and `ProgressReporter.maybe_report()` to catch `BrokenPipeError` and `IOError` (errno `EPIPE`), redirecting subsequent output to `os.devnull` without aborting execution.
- **Verification**: `test_zc127_progress_broken_pipe` in `tests/test_wp_h13_remediation.py`.

### ZC-128: `is_file_locked_or_in_use` Checks `<path>` Instead of `<path>.lock`
- **Locus**: `python/common/quarantine.py`
- **Root Cause**: `QuarantineManager.is_file_locked_or_in_use(path)` only attempted to open `path` directly in read-write mode. Under POSIX advisory locking, opening an advisory-locked file succeeds, falsely reporting `is_file_locked_or_in_use() == False` and risking quarantining or deleting live checkpoints.
- **Fix**: In `is_file_locked_or_in_use()`, added inspection of the companion `.lock` file (`path.with_name(path.name + ".lock")`). Uses non-blocking `_lock_file_handle()` on the lock file, returning `True` immediately if the lock handle cannot be acquired, in addition to checking exclusive access on the file itself.
- **Verification**: `test_zc128_quarantine_checks_companion_lock` in `tests/test_wp_h13_remediation.py`.

### ZC-129: `sweep_stale_lock_files` Unlinks Locks After Releasing, Breaking Exclusion
- **Locus**: `python/common/cleanup.py`
- **Root Cause**: `sweep_stale_lock_files()` attempted to unlink `.lock` files once released. Unlinking a lock file creates an inode race condition where a concurrent process acquires a new descriptor while another holds the old one, breaking mutual exclusion.
- **Fix**: Removed unlinking of `.lock` files in `sweep_stale_lock_files()`. Locks remain permanently in place and mutual exclusion relies exclusively on OS-level flock/locking semantics. Only provably unheld diagnostic sidecars (`.lock.owner`) are unlinked.
- **Verification**: `test_zc129_sweep_stale_lock_files_preserves_locks` in `tests/test_wp_h13_remediation.py` and `test_cleanup_sweeps_only_released_lock_sentinels` in `tests/test_artifact_path_policy.py`.

---

## Verification Summary
- `pytest tests/test_wp_h13_remediation.py -v`: 15 passed in 4.81s.
- `pytest tests/test_artifact_path_policy.py -v`: 23 passed in 7.86s.
- `pytest tests/test_config_precedence_matrix.py tests/test_quarantine_cleanup.py -q`: 67 passed in 7.23s.
- Total passing tests directly validating WP-H13 invariants: 105 passed, 0 failed.
