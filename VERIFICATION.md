# Independent Verification Report — ZeroPawn Refactoring Remediation Branch

**Branch:** `fix/refactoring-remediation-20261128` (worktree `C:\Users\moham\Music\chess-rl-refactor-20261128`)
**Base:** `c8f47ee` — commits verified: `16eb489` (WP1), `32cc24d` (WP2), `98c38c3` (WP3), `8a960c4` (WP4), `5c3cdfb` (WP5)
**Verifier:** independent agent, 2026-11-28. Method: full per-commit diff review against the audit evidence
(`audit-reports/ZEROPAWN_REFACTORING_AUDIT_20261128.md` + `refactoring-audit-20261128/ledgers/`, read from the
read-only main tree), complete pytest inventory, real C++ rebuild, mutation testing, and independent re-derivation
of six spot claims from the audit (not from the WP reports).

## Overall verdict: YES — safe to merge (with the verifier fixes below committed on the branch)

All five work packages were implemented as claimed and match the audit evidence. Two defects introduced by the
remediation were found by verification and are fixed on this branch (one production regression, one stale test):
after those fixes the full suite has **zero caused-by-remediation failures** and **zero unexplained failures**.

---

## 1. Per-WP verdicts

### WP1 — dead code (`16eb489`): **PASS**
- Spot-checked 10+ deletions across different files; every one confirmed dead at `c8f47ee` and correctly
  retargeted: `python/eval/batched.py` retirement (module docstring itself documented SR-17 dead status, zero
  importers; SR-17 pin test converted to a retirement probe), `chess_net._validate_arch` (tests retargeted to the
  live `train_supervised._validate_arch`; production imports now resolve only there), `checkpoint_schema.is_completed_checkpoint`
  (sole caller at `c8f47ee` was `tests/test_run_status_ledger.py`), `artifacts.resolve_repo_relative` and the
  `_atomic_torch_save` alias (no remaining references), `progress.color_enabled`/`last_report_time` (write-only),
  `download.open_text_file`/`_hash_file` (internal call retargeted to `sha256_file`), the 4× always-true
  `pending[0]` guards in `worker.py`, the dead CUDA re-check in `metrics.query_gpu_metrics` (function returns early
  when CUDA is unavailable), `syzygy probe_dtm` stub, `discovery.format_help`/`total_arguments_count`,
  `combinations.get_command_combination_space_size`, `runner.execute_subcommand`, `recommender.workload` (single
  caller updated), the `_promotion_gate` duplicate `interrupted` check (the earlier branch returns first),
  `train_rl`'s dead first `run_metadata` assignment (initialized at line 484 via `build_run_metadata`),
  `train_step` vestigial `v_total`/`grad_scale` params (no caller passed them), the `learn_from_mistakes` WDL dead
  branches (targets were always `ignore_index`; knob retained and documented inert).
- **Both audit-claim rejections verified correct:** `MatchRunner.close` was kept (live caller at
  `match_runner.py:488` `self.close()` plus SPRT context usage); `commands_runs` initial status was kept (live
  fallback branch at `commands_runs.py:92–96`).
- Cosmetic nit (not fixed, behavior-identical): after removing the unreachable `modern.exe` re-check in
  `stockfish_eval.get_default_stockfish_path`, the fall-through returns `avx2.exe` while the comment says "the
  preferred candidate" and the candidates list tries `modern.exe` first. The path does not exist in either case
  (the loop already checked it) and callers fail closed with `FileNotFoundError`, so only the error-message path
  differs.

### WP2 — 24 NEW-BUG fixes (`32cc24d`): **PASS** (1 stale test found & retargeted by verifier)
Each fix was read against its audit evidence; the significant ones:
- **NB-3 NaN validation (C++)**: shared `validate_finite_policy`/`validate_finite_value` hoisted to all three
  evaluator adapter paths in `bindings.cpp` — exactly the audit's prescription ("the L-1 remediation gap").
  The RawBatchEvaluator value-error message wording changed (`values contain` → `value contains`); grep confirmed
  no test pins the old text. **Side effect found:** the SA-401 parity test pinned the superseded NaN-policy
  uniform-fallback contract (see §4).
- **NB-2 zero-sim guard (C++)**: `search_batched` binding raises `invalid_argument` for `num_simulations <= 0`;
  `MCTS::aggregate` reports the `-1` no-action sentinel at zero visits. Native test
  `test_aggregate_zero_visits_reports_no_action` proves both; my runtime probe confirmed the binding guard.
- **NB-1 promo sentinel (C++)**: `move_to_index` rejects a 5th char outside `[qrbn]` (case-insensitive) with `-1`;
  native test `test_move_to_index_promo_sentinel` pins the mapping table.
- **R-1 allow_unverified**: the operator override was nested inside `if registry:` at `c8f47ee` (confirmed by
  reading the pristine source) — verified by runtime probe that it now works with no registry file and still
  fails closed without the override (§5 item 2).
- **merge_corpus**: dropped the read of the never-defined `stockfish_depth` (latent AttributeError) — matches the
  audit's "drop or declare".
- **profile_real_pacing**: no longer fabricates `buffer.size`/`total_added`; inserts real records via
  `buffer.add_positions` (real dataset dirs preferred, honest synthetic-initial-position fallback labeled as
  such, hard `SystemExit` when neither is possible). It really loads data now.
- **runs interrupted**: per-run detection via each run's own `run_summary.json` status with an honest fallback
  heuristic; the global `phase4_final_checkpoint.pt` keyed logic is gone.
- **presets run**: config resolution + `propagate_resolved_to_args` now run (signatures verified against
  `python/cli/config.py`), and `parse_args` `SystemExit` is caught and reported.
- **quarantine artifact_lock migration**: OS-enforced exclusive lock replaces the mtime-then-write TOCTOU lock.
  The stale-lock semantics loss (a dead process's lock no longer blocks for an hour) is documented in-code and is
  acceptable — the OS releases the lock on process death, which is strictly safer than the heuristic takeover.
- **soak sink guard + SUCCESS**: `SelfPlayWorker.accepts_for_sink` admission guard ported (method exists,
  `worker.py:1352`); `finally` now emits the real status (INTERRUPTED/FAILED propagate after logging).
- **allow_unverified, max_bytes clamp, finetune main, clean-tmp accounting, config list bounds, git_commit
  TimeoutExpired, mode tables, guardrails counter, validate_tb_offline semantics, ab_bench flag, hash_mb**: all
  verified against evidence. Note on `--hash-mb`: the audit's file:line referred to the concurrent session's
  uncommitted edits; the committed tree (`c8f47ee`) has no `data relabel --hash-mb` flag at all (verified with
  `git show c8f47ee:python/cli/commands_data.py`). WP2's fix at the real surface (`generate_value_targets_for_dataset`
  + its module `main()`) is the coherent equivalent for the committed tree.

### WP3 — test rewrites (`98c38c3`): **PASS**
- **F-01** now drives the real `MatchRunner.run_match` scoring path (stubbed `_play_game_worker`, real
  `classify_game_records`, real `engine_wins/draws/losses/primary_score/sensitivity_analysis` assertions).
  Mutation test: misclassifying caps as genuine draws in `classify_game_record` makes the test FAIL (§5 item 4).
  (A first mutation attempt on `score_board_results` was NOT detected — that helper is not `run_match`'s tally
  path; the test pins the path production actually uses.)
- **F-11** drives the real `Phase4Orchestrator._promotion_gate` with 6 negative controls (interrupted,
  insufficient sample, low score, incomplete record, non-significant Elo CI, baseline-strength loss) + 1 positive
  control — inversion of any gate branch now fails a named assertion.
- **F-12** drives real paired-openings assignment through `run_match` (per-FEN exact color inversion, engine-White
  first, pair ordering of returned records).
- `test_master_chess_logic.py::test_outcome_labels_align_with_side_to_move` now drives production
  `outcomes_from_result` + `outcome_to_one_hot`; `test_phase4_triggers.py` passive-resign test now plays real
  games through `play_game` with a stubbed inference client and asserts production-produced summary flags
  (including the ply-gate negative control).

### WP4 — consolidations (`8a960c4`): **PASS with 1 defect found & fixed by verifier**
- All `atomic_torch_save` call sites (supervised `save_checkpoint`, `train_rl` step checkpoint + weight sync,
  `train_connect4`) point at the hardened `artifacts.atomic_torch_save`; the arch guard is conditional (`arch is
  not None`) and ticket enforcement applies only to protected production names — verified by reading
  `assert_safe_artifact_destination`. **Defect found:** the bare alias swapped in `artifacts.atomic_torch_save`
  verbatim, whose contract resolves relative paths against the repo root ("without ever consulting the process
  CWD"), silently changing the trainer-family path contract (ZC-211: bare-filename save_path is CWD-relative).
  The ZC-211 test caught it. **Fixed** (see §4).
- `checkpoint_schema.compute_file_sha256` is a re-export of `checkpoint_registry.compute_sha256`; code bodies of
  the two pristine twins were identical (docstrings differed — the audit's "character-identical" was docstring-
  imprecise; behavior identical, re-export output verified equal at runtime).
- `match_runner.elo_interval` re-export verified live and output-identical to `stats.elo_interval`.
- `AdaptiveBatchScheduler`: the unlocked `profile.py` copy is gone; the historical import path resolves to the
  safe (ZC-239) calibration class (verified present at `calibration.py:230`).
- `emit_report`/`emit_error` merged into `_emit_message` with byte-identical structure (same sanitize, same
  context render, same broken-pipe fd-recovery dance on the same streams).
- Quarantine `is_file_locked_or_in_use` delegates to the identical `cleanup` implementation; `save_user_presets`
  now uses `os.replace` (atomic); `_RunTelemetry._write_manifest` gained the fsync dance; the two script git
  helpers gained `timeout=5` + `SubprocessError` handling.

### WP5 — repo declutter + ruff (`5c3cdfb`): **PASS**
- All 12 files (`repro_zc001/024/028/028_mockfish/029/050/051/052.py`, `dummy_split/` ×2,
  `repro_zc024_dir/docs/checkpoint_registry.json`, `scripts/update_ledger.py`) deleted from git; archived copies
  under `audit-fixes/repro-20261128/` verified **byte-identical** to `c8f47ee` (sampled 5 incl. the receipt);
  `.gitignore` covers `audit-fixes/repro-20261128/`; `git ls-files` shows zero remaining repro/dummy paths.

---

## 2. C++ rebuild outcome (WP2 rebuild-pending loop closed): **SUCCESS**

- Toolchain: CMake 4.3.2 + Ninja + WinLibs MinGW-w64 UCRT g++ 16.2.0 (same family as the Nov 27 build:
  `MinGW Makefiles`, Release; pybind11 pinned `a2e59f0e` v2.13.6).
- Built into a **new** directory `build_verify/` (gitignored); `build_zeropawn_dev/` untouched during build;
  pybind11 sourced from a local copy of the repo-cached FetchContent tree (`FETCHCONTENT_SOURCE_DIR_PYBIND11`),
  no network, no writes outside the worktree.
- **Native tests: 23/23 PASS**, including the two new WP2 tests `test_move_to_index_promo_sentinel` and
  `test_aggregate_zero_visits_reports_no_action` (perft, terminal, encoder, MCTS, batching, parity-remediation
  and all prior suites green).
- Fresh `zeropawn_cpp.cp312-win_amd64.pyd` copied into `build_zeropawn_dev/cpp/`:
  - new pyd sha256: `1b6fe30f6f586dd06ad0f096a37ac9f4571cc865648837a315378f99ab72b456`
  - replaced pyd sha256: `66a78bdafd7c44b7ead777ec2ae04be5404b35506394564789ea716456107b08` (Nov 27 build)
- Fresh `zeropawn_tests.exe` additionally provisioned at the gitignored `build/cpp/` location the `zeropawn
  build test` CLI searches, making that command (and its CLI test) exercise the new binary.
- Python contract tests against the new pyd:
  - `-k "batched_evaluator or encoder or string_to_action or search"`: **165 passed, 2 skipped**
  - `-k "uci or match and not slow"`: **222 passed, 4 skipped**, 3 failures = pre-existing `eval_openings_50.epd`
    env family (worktree has no `data/openings/eval_openings_50.epd`; the file is gitignored data).

## 3. Full-suite inventory (V3): 1995 collected — final: **1919 passed / 21 failed (all pre-existing env) / 55 skipped**

Run in 11 chunked invocations (10 fast chunks of ~200 via pytest args-files + the heavy `test_correctness`
pair separately: **2 passed in 134s**). Every failure classified:

### (a) CAUSED-BY-REMEDIATION — 2 found, both FIXED by verifier (§4), now passing
| Test | Root cause | Fix |
|---|---|---|
| `tests/test_connect4.py::test_connect4_bare_filename_save_path` (ZC-211) | WP4's `_atomic_torch_save` alias redirect relative save paths from CWD to repo root (hardened writer contract) — the exact regression the ZC-211 test exists to catch; also wrote a stray `connect4_bare_model.pt` into the repo root | `fix(train)` commit: trainer-family wrapper anchors relative paths to CWD before delegating (pre-consolidation behavior); stray file removed |
| `tests/test_mcts_internal_batched_parity.py::test_sa401_nan_policy_falls_back_to_uniform_parity` | WP2's NB-3 fix deliberately replaced the NaN-policy uniform-fallback contract with fail-closed rejection (audit prescription), but left this SA-401 test pinning the old contract | `test(mcts)` commit: retargeted to the new contract — rejection asserted on both the scalar- and batch-evaluator paths (RawBatchEvaluator path already pinned elsewhere) |

### (b) PRE-EXISTING-ENV — 21, proven by identical code at `c8f47ee` and the worktree's missing gitignored data
| Family | Count | Tests |
|---|---|---|
| `data/openings/eval_openings_50.epd` missing | 6 | F04 `test_value_adjudication_disabled_by_default`, F05 `test_missing_book_logs_warning_and_disables`, F09 `test_suite_has_50_unique_positions`, zc204 match-summary, zc215 book-lookup-config, zc215 plays-book-move |
| `data/puzzles/eval_certified_1200_1800.csv` missing | 8 | cold-start construction, warm-start-info property, pipelined-flag forwarding, zc202 non-finite skip, zc204 from-config, zc205 stall counter, zc233 supervised+rl interrupt (orchestrator exits 1 on missing puzzle CSV before the interrupt mock matters) |
| syzygy tablebases missing (SY05/SY07) | 4 | SY05 singleton lifecycle ×2, SY07 relative-path resolution ×2 |
| `data/*.pgn` missing → SA2 PGN auto-discovery falls closed | 1 | `test_sa2_data_build_force_overrides_guard_and_plumbs_flag` |
| `data/` missing → `data\_mix_tmp_*` tempdir creation fails | 1 | zc123 finetune cleanup/receipt |
| `audit-reports/ZERO_PAWN_COMPLETE_ML_TRAINING_PIPELINE_AUDIT_REPORT.md` missing | 1 | zc161 report probe |
Proof method: for each involved test file and production guard the code is byte-identical to `c8f47ee` on the
failing path (verified by `git diff`/`git show` reads), and the missing files are gitignored artifacts that never
existed in this worktree (`ls data` shows only `data/openings/eco_openings.json`).

### (c) KNOWN-FLAKE — 0 failing
Both known flaky tests **passed** in this verification run: `test_batched_selfplay.py::test_batched_results_order_correctness`
and `test_wp_h13_remediation.py::test_zc129_sweep_stale_lock_files_preserves_locks` (re-run explicitly: 2 passed).

One additional env shortfall was **resolved during verification**: `test_cli_universal.py::test_build_subcommands`
failed because no `zeropawn_tests.exe` existed in the searched build dirs; the fresh build's exe was provisioned
at `build/cpp/` (gitignored) and the test now passes against the new binary.

## 4. Fixes made by the verifier (both committed on this branch)

1. **`fix(train): restore CWD-relative save-path resolution in the consolidated _atomic_torch_save (ZC-211)`**
   `python/train/train_supervised.py` — replaces the WP4 bare alias with a thin wrapper that anchors relative
   paths to `Path.cwd()` before delegating to the hardened `artifacts.atomic_torch_save` (ticket/arch kwargs
   forwarded unchanged; absolute paths untouched). Justification: WP4 claimed behavior preservation; the alias
   changed the path contract for the whole trainer family (`save_checkpoint`, `train_rl` step/sync writes,
   `train_connect4`). The pre-consolidation behavior resolved relative paths against CWD, which is what the
   repo's own ZC-211 test pins. All pre-existing writer/fsync tests (absolute tmp paths) pass unchanged
   (`test_wp_h09_sl_ckpt.py`, `test_sampler_seed_propagation.py`, `test_connect4.py` — 24 passed).
2. **`test(mcts): retarget SA-401 NaN-policy test to the NB-3 fail-closed contract`**
   `tests/test_mcts_internal_batched_parity.py` — the NB-3 remediation (audit prescription) made non-finite
   policy rejection the single contract on every evaluator path; the old test pinned the superseded
   uniform-fallback parity behavior and contradicted the file's own NaN-value test. New version asserts
   `RuntimeError` rejection on the scalar- and batch-evaluator paths through the real pybind adapters.
   Suite result: 25/25 passed. Ruff clean on both changed files.

## 5. V5 — independent spot re-verification (6 claims re-derived from audit evidence): **6/6 PASS**

1. **WP1 dead-code deletion** — `checkpoint_schema.is_completed_checkpoint`: sole reference at `c8f47ee` outside
   the definition was `tests/test_run_status_ledger.py` → correctly test-only, deletion valid; no dangling
   references remain. PASS
2. **WP2 bug fix (R-1)** — pristine source confirms the `allow_unverified` override was nested under
   `if registry:` (unreachable without a registry file); runtime probe on the fixed tree: override returns
   `unverified-override` with no registry present and still fails closed without the override. PASS
3. **WP2 bug fix (NB-2)** — pristine `bindings.cpp` had no zero-sim guard on `search_batched`; runtime probe on
   the fresh pyd: `sims=0` and `sims=-3` both raise `ValueError("simulations must be positive")`; positive
   control returns a legal action. PASS
4. **WP3 test rewrite (F-01)** — mutation test: flipping the production cap classification
   (`classify_game_record` cap → `genuine_draw`) makes the rewritten test FAIL (it detects the exact disease);
   reverted, suite green. PASS
5. **WP4 consolidation (elo_interval)** — pristine twins had identical code bodies (docstrings differed; the
   audit's "character-identical" claim was docstring-imprecise); re-export verified live with identical output.
   PASS
6. **WP5 declutter** — archived copies byte-identical to `c8f47ee` (5 sampled incl. `validation_receipt.json`),
   zero tracked repro/dummy paths remain, `.gitignore` covers the archive path. PASS

## 6. Static gates (V4)

- `python -m ruff check .` → **All checks passed!** (including the verifier's two changed files).
- AST function inventory (python/ + tests/ + scripts/, all named defs incl. nested, excluding build dirs):
  `c8f47ee` = 3,862 → HEAD = 3,884 (**+22**), attributed per commit: WP1 −27, WP2 +42, WP3 +12, WP4 −5,
  WP5 −1, verifier fix +1. Fully consistent with the work packages.
  Note: the audit's 3,837 baseline was measured on the live tree *including* the concurrent session's uncommitted
  edits, some of which never landed in `c8f47ee` (e.g. `run_data_relabel` is absent from the committed
  `commands_data.py`). The 25-function gap is an audit-scope artifact, not a remediation defect.
- Main tree contamination: **none**. `git -C C:/Users/moham/Music/chess/chess-rl status --short` shows exactly the
  5 pre-existing modified files; HEAD still `c8f47ee`. No git write commands were run against it; the pristine
  tree used for comparisons was extracted with `git archive` into the worktree's gitignored `build_verify/`.

## 7. Verifier working notes

- Uncommitted docs artifacts left by the WP test runs (`docs/perf/sweep_concurrency.csv` appended row,
  `docs/rename/after/uci_transcript.txt` CRLF churn) were restored to HEAD before committing — runtime residue,
  not remediation content. Note: `docs/rename/after/uci_transcript.txt` is written by the tracked
  `scripts/verify_parity.py` with CRLF while the committed blob is LF-normalized; with `core.autocrlf=true` the
  file re-appears "modified" after any checkout/parity run even with identical content (verified: the diff is a
  19/19 whole-file EOL swap). Pre-existing repo hygiene quirk, out of remediation scope.
- `build_verify/` (build tree, pristine extraction, pytest chunk files) is gitignored and left in place for
  reproducibility; it contains the full build recipe outputs referenced above.
