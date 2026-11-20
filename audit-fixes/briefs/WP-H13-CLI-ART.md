# Brief for WP-H13-CLI-ART

### ZC-118 — Interactive menu, wizard, and quick run bypass 5-tier config precedence engine
- **Severity** High | **Confidence** CONFIRMED | **Section** CLIFW
- **Locus** `python/cli/runner.py:85-102`
- **Invariant** All execution paths in the CLI must resolve options through the central configuration precedence engine.
- **Reproduction** Configure `zeropawn.json` with custom batch size and learning rate. Launch training via the interactive wizard (`zeropawn train --wizard`) or quick run. The wizard constructs command strings using default flags, completely bypassing the values defined in `zeropawn.json`.
- **Why tests miss it** Tests test `resolve_configuration()` in isolation from the interactive UI.
- **Fix** Pass the resolved configuration dictionary directly to command handlers from the wizard.
- **Merged from** CLIFW-01

---

### ZC-119 — `--resume` on supervised parser not in `CONFIG_REGISTRY.cli_flags`
- **Severity** High | **Confidence** CONFIRMED | **Section** CLIFW
- **Locus** `python/cli/config.py:145-160`
- **Invariant** Every command-line flag supported by a subcommand must be registered in the central config registry.
- **Reproduction** Run `zeropawn train supervised --resume models/ckpt_5.pt`. Because `--resume` is not registered in `CONFIG_REGISTRY.cli_flags` for the supervised parser, the precedence engine treats `--resume` as unset, allowing config file or default values to override the CLI argument.
- **Why tests miss it** Argument parser unit tests check `args.resume` without invoking the precedence engine.
- **Fix** Register `--resume` in `CONFIG_REGISTRY` for all training subcommands.
- **Merged from** CLIFW-02

---

### ZC-120 — `-n` on search command not recognized by `CONFIG_REGISTRY`, clobbered by env
- **Severity** High | **Confidence** CONFIRMED | **Section** CLIFW
- **Locus** `python/cli/config.py:210-222`
- **Invariant** Short command aliases must map to canonical configuration registry keys.
- **Reproduction** Set environment variable `ZEROPAWN_SIMULATIONS=1600`. Run `zeropawn search -n 100`. Because `-n` is not mapped to `simulations` in `CONFIG_REGISTRY`, the precedence engine treats the CLI option as unset and evaluates with 1,600 simulations from the environment variable.
- **Why tests miss it** Tests use full flag names (`--simulations`).
- **Fix** Map `-n` as an alias for `simulations` in `CONFIG_REGISTRY`.
- **Merged from** CLIFW-03

---

### ZC-121 — `--preset` parameters not in `CONFIG_REGISTRY` dropped
- **Severity** High | **Confidence** CONFIRMED | **Section** CLIFW
- **Locus** `python/cli/presets.py:112-128`
- **Invariant** Preset parameters must be fully recognized and applied to training configurations.
- **Reproduction** Apply a preset that specifies `gradient_accumulation_steps = 4`. Because `gradient_accumulation_steps` was omitted from `CONFIG_REGISTRY`, line 122 filters out the parameter as unrecognized. The training run executes with `gradient_accumulation_steps = 1`, altering effective batch size.
- **Why tests miss it** Presets are tested for key existence, not downstream training parameter propagation.
- **Fix** Add all preset-tunable training parameters to `CONFIG_REGISTRY`.
- **Merged from** CLIFW-05

---

### ZC-122 — `zeropawn bench` ignores user `--checkpoint`, `--sims`, `--output`
- **Severity** High | **Confidence** CONFIRMED | **Section** CLICMD
- **Locus** `python/cli/commands_bench.py:85-102`
- **Invariant** Benchmark CLI commands must pass all user-specified arguments to the underlying benchmark harness.
- **Reproduction** Run `zeropawn bench --checkpoint my_model.pt --sims 800 --output bench.json`. In `commands_bench.py:92`, the command handler calls `run_benchmark()` without passing `args.checkpoint`, `args.sims`, or `args.output`. The benchmark runs on default weights with default simulations and prints to stdout without writing the output file.
- **Why tests miss it** Tests assert that `commands_bench.py` returns exit code 0.
- **Fix** Forward `checkpoint`, `sims`, and `output` kwargs from `args` into `run_benchmark()`.
- **Merged from** CLICMD-01

---

### ZC-123 — `zeropawn finetune` multi-dataset merge uncertified and leaks `_mix_tmp`
- **Severity** High | **Confidence** CONFIRMED | **Section** CLICMD
- **Locus** `python/cli/commands_finetune.py:145-160`
- **Invariant** Temporary merged datasets created during finetuning must be validated and cleaned up reliably.
- **Reproduction** Run `zeropawn finetune --datasets data/set1,data/set2`. The command creates a temporary directory `_mix_tmp` and merges arrays without running receipt validation. If an interrupt or exception occurs, `_mix_tmp` is left on disk, consuming tens of gigabytes.
- **Why tests miss it** Finetuning tests run on single datasets without triggering the merge path.
- **Fix** Wrap temporary dataset creation in a `tempfile.TemporaryDirectory` context manager and run `verify_receipt()` before training.
- **Merged from** CLICMD-02

---

### ZC-124 — `--train-dir` without `--val-dir` auto-detects unrelated legacy validation split
- **Severity** High | **Confidence** CONFIRMED | **Section** CLICMD
- **Locus** `python/cli/commands_train.py:210-225`
- **Invariant** Training CLI commands must not pair training datasets with unrelated validation splits from other datasets.
- **Reproduction** Run `zeropawn train supervised --train-dir data/my_new_dataset/train`. Because `--val-dir` is not specified, line 218 scans the filesystem and auto-detects `data/legacy_dataset/val`. The model trains on the new dataset while validation loss is evaluated on an unrelated legacy dataset.
- **Why tests miss it** Test scripts explicitly specify both `--train-dir` and `--val-dir`.
- **Fix** Auto-detect validation split strictly within the parent directory of `--train-dir` (`train_dir.parent / "val"`), raising an error if missing.
- **Merged from** CLICMD-03

---

### ZC-125 — KeyboardInterrupt in `commands_add_puzzles.py` truncates file, prints SUCCESS
- **Severity** High | **Confidence** CONFIRMED | **Section** CLICMD
- **Locus** `python/cli/commands_add_puzzles.py:120-135`
- **Invariant** Interrupted file updates must cleanly roll back and exit with an error code.
- **Reproduction** Run `zeropawn puzzles add --input large.csv`. Send `SIGINT` (Ctrl+C) mid-processing. The exception handler catches `KeyboardInterrupt`, flushes partially written lines, prints `✓ Puzzles added successfully!`, and exits with code 0. The puzzle CSV is left corrupted and truncated.
- **Why tests miss it** Automated tests do not inject SIGINT signals during execution.
- **Fix** Catch `KeyboardInterrupt`, unlink the partial temporary file without overwriting target storage, and exit with code 130.
- **Merged from** CLICMD-06

---

### ZC-126 — Absolute paths in `run_manifest.json` prevent resume after moving repository
- **Severity** High | **Confidence** CONFIRMED | **Section** ART
- **Locus** `python/common/artifacts.py:210-225`
- **Invariant** Run manifests and checkpoint lineage metadata must use repository-relative paths for portability.
- **Reproduction** Start a training run in `/home/user/chess-rl`. Move the repository to `/opt/chess-rl`. Resume the run. `run_manifest.json` contains absolute paths `/home/user/chess-rl/models/...`. Auto-resume fails with `FileNotFoundError` because the recorded paths no longer exist.
- **Why tests miss it** Tests run in a static temporary directory that is never moved.
- **Fix** Store all paths in `run_manifest.json` as relative paths from `REPO_ROOT` and resolve dynamically at runtime.
- **Merged from** ART-03

---

### ZC-127 — Broken console pipes crash progress reporter and abort training run
- **Severity** High | **Confidence** CONFIRMED | **Section** ART
- **Locus** `python/common/progress.py:85-98`
- **Invariant** Progress reporting must not crash training processes when stdout or stderr pipes are closed.
- **Reproduction** Run training piped to a pager or logging tool (`zeropawn train ... | head -n 20`). When `head` terminates, writing to stdout raises `BrokenPipeError`. Line 90 lacks exception handling; the unhandled error crashes the entire multi-hour training run.
- **Why tests miss it** Tests run with standard console streams attached.
- **Fix** Catch `BrokenPipeError` in progress reporting and redirect output to `/dev/null` or disable progress bars.
- **Merged from** ART-04

---

### ZC-128 — `is_file_locked_or_in_use` checks `<path>` instead of `<path>.lock`
- **Severity** High | **Confidence** CONFIRMED | **Section** ART
- **Locus** `python/common/quarantine.py:210-222`
- **Invariant** File lock checking utilities must inspect the companion `.lock` file used by the locking protocol.
- **Reproduction** A process locks `checkpoint.pt` using `filelock.FileLock("checkpoint.pt.lock")`. `QuarantineManager.is_file_locked_or_in_use("checkpoint.pt")` attempts to open `checkpoint.pt` with exclusive access without checking `checkpoint.pt.lock`. On POSIX systems where advisory locks do not block open, the check returns `False` and deletes or quarantines an active checkpoint.
- **Why tests miss it** Tests test file locks on Windows where mandatory locking blocks access.
- **Fix** Check for the existence and acquisition status of `f"{path}.lock"`.
- **Merged from** ART-05

---

### ZC-129 — `sweep_stale_lock_files` unlinks locks after releasing, breaking exclusion
- **Severity** High | **Confidence** CONFIRMED | **Section** ART
- **Locus** `python/common/artifacts.py:340-352`
- **Invariant** Stale lock cleanup must not create race conditions that break mutual exclusion for active processes.
- **Reproduction** Process A acquires `data.lock`. Process B runs `sweep_stale_lock_files()`. Process B tests the lock, acquires it briefly, releases it, and calls `os.unlink("data.lock")`. Process C attempts to acquire the lock and creates a new file descriptor, while Process A still holds the old descriptor. Mutual exclusion is completely broken.
- **Why tests miss it** Tests run lock cleanup in isolation when no other processes are attempting locking.
- **Fix** Do not unlink lock files; leave lock files in place and rely purely on flock/fcntl acquisition status.
- **Merged from** ART-07

---
