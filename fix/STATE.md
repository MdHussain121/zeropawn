# Remediation State — fix/audit-20261206

- Branch: `fix/audit-20261206`
- Worktree: `C:/Users/moham/Music/chess/fix-worktree`
- Base: `a8c7236` (audit/full-codebase-20261206 tip == main tip)
- Findings source: `C:/Users/moham/Music/chess/audit-worktree/audit/` (REPORT.md, findings/, compile/, PLAN.md) — READ-ONLY
- Baseline tests: `fix/baseline_tests.txt`
- Status values: todo | in-progress | fixed | deferred | failed
- Severity: critical | high | medium | low

| Finding ID | Severity | WP | Owner agent | Status | Commit SHA | Verified | Notes |
|---|---|---|---|---|---|---|---|
| S05-F01 | high | WP1 | WP1-agent | fixed | 6b68012 | n | Severity-ordered exit code (FAIL>SKIPPED>BOUNDED); --allow-bounded only accepts pure-bounded scans. tests/test_wp1_data_leakage_exit.py 11/11 |
| S16-F01 | critical | WP1 | WP1-agent | fixed | 597effe | n | Ctor tolerates stockfish_path=None (MatchRunner resolves default); --stockfish-path flag added+wired. tests/test_wp1_phase4_stockfish_path.py 4/4 |
| S16-F15 | medium | WP1 | WP1-agent | fixed | 2484f5d | n | Four path flags plumbed through main(); training CSV dropped from eval fallback; --eval-sims help corrected. tests/test_wp1_phase4_cli_flags.py 6/6 |
| S04-F01 | high | WP2 | WP2-agent | fixed | 344ee96 | y | The main train parser's --mlh-weight (RL PUCT-selection weight, default=0.0) collides with... Shared --mlh-weight dest defaults to None; RL 0.0 default resolved via _resolve_rl_mlh_weight at both Phase4Orchestrator sites; supervised param table surfaces mlh_weight. tests/test_wp2_mlh_cli.py 3/3 + test_launcher_mlh_weight parser pin updated |
| S04-F02 | high | WP2 | WP2-agent | fixed | 86f7bd7 | y | Four supervised flags are silent no-ops device/policy_target_temp/label_smoothing/value_loss_weight are real train_supervised params (device honored + manifest-recorded; loss kwargs threaded into every train_step); unknown kwargs raise TypeError. tests/test_wp2_mlh_supervised_trainer.py 6/6 |
| S08-F01 | high | WP2 | WP2-agent | fixed | a57c856 | y | The ADP-12 self-play MLH (moves-left) selection term is silently disabled mlh_weight set on BOTH MCTSConfig copies BEFORE zeropawn_cpp.MCTS construction (SelfPlayGame ctor param); runner-loop post-construction mutation deleted. tests/test_wp2_mlh_selfplay.py 7/7 (construction-time config spy) |
| S08-F02 | high | WP2 | WP2-agent | fixed | a57c856 | y | WorkerBatchAggregator.evaluate_planes_batch returns a **3-tuple** (policies, values, mlh)... evaluate_planes_batch always returns the 2-tuple (search_batched binding contract); serial evaluate_game_state keeps the 3-tuple. Real search_batched with mlh_enabled no longer raises. tests/test_wp2_mlh_selfplay.py |
| S08-F06 | low | WP2 | WP2-agent | fixed | a57c856 | y | The per-ply noise toggle is dead Dead per-ply mcts_config.add_noise mutation + constant noise_enabled read deleted from play_game; dual-tree selection documented as the single noise mechanism. tests/test_wp2_mlh_selfplay.py noise-observable control |
| S09-F02 | medium | WP2 | WP2-agent | fixed | ff1ef8c | y | The RL-side MLH (moves-left) auxiliary loss is unreachable RLTrainer(mlh_weight=0.0, mlh_max_effect=0.0345) params assign self.mlh_weight/self.mlh_max_effect, recorded in run_metadata; Phase4Orchestrator threads mlh_weight into RLTrainer. tests/test_wp2_mlh_rl_trainer.py 6/6 |
| S09-F03 | medium | WP2 | WP2-agent | fixed | 86f7bd7 | y | train_supervised() mutates the module-level globals MLH_WEIGHT/MLH_MAX_EFFECT when explicit... train_supervised no longer mutates MLH_WEIGHT/MLH_MAX_EFFECT globals; resolved locals threaded into train_step + manifest. Real tiny certified run proves no leak; second call resolves to module default. tests/test_wp2_mlh_supervised_trainer.py |
| S11-F01 | low | WP2 | WP2-agent | fixed | ee8a96b | y | BinaryChessDataset.close() leaks the plies_left memmap plies_left added to BinaryChessDataset.close() tuple. tests/test_wp2_mlh_dataset.py (_mmap.closed after close) |
| S11-F02 | high | WP2 | WP2-agent | fixed | ee8a96b | y | plies_left.bin (ADP-13 MLH target, written by every builder, consumed by both loaders and... plies_left.bin in ARRAY_DTYPES (exact-size + sha256 in receipt), verify_receipt sidecar list, hard exact-size gate in both loaders, plies_left_domain check in validate_split. tests/test_wp2_mlh_dataset.py 7/7 |
| S13-F12 | low | WP2 | WP2-agent | fixed | 6777ecc | y | When mlh_weight > 0, _eval_callback runs the full model TWICE per evaluation —... UCI _eval_callback single forward_with_aux pass in MLH mode; _eval_batch_callback returns (policy,value,moves_left) per element at BatchSize>1 (was inert); MLHWeight=0 keeps 2-tuple. tests/test_wp2_mlh_uci.py 3/3 |
| S19-F04 | high | WP2 | WP2-agent | fixed | ff1ef8c | y | The MLH / moves-left auxiliary loss inside the trainers' training step has no test coverage... Trainer-level MLH coverage: supervised train_step (finite/sentinel batches, grad_diag[mlh_loss]==w*moves_left_loss, aux-head grads) + RL train_step (differential, all-sentinel, exact legal-mask branch). tests/test_wp2_mlh_supervised_trainer.py + tests/test_wp2_mlh_rl_trainer.py |
| S03-F01 | high | WP3 | WP3-agent | fixed | 762b706 | n | partial: helper-extraction remainder reassigned to WP5b |
| S13-F01 | high | WP3 | WP3-agent | fixed | 7a2458b | n |When Stockfish wedges and get_move restarts the subprocess via _start_process(), all UCI... _start_process re-applies stored elo on restart. tests/test_wp3_stockfish_player.py 5/5 (fake UCI engine; fail confirmed on unfixed code via stash) |
| S13-F02 | medium | WP3 | WP3-agent | fixed | 7a2458b | n |Race on subprocess restart. Reader thread binds its queue+process at thread start; deterministic race test proves sentinel lands in old generation only. tests/test_wp3_stockfish_player.py 5/5 |
| S13-F03 | medium | WP3 | WP3-agent | fixed | 15cfd03 | n |Hardcoded 10,000-simulation cap truncates go movetime and clock budgets on fast hardware. Sim ceiling scales with measured rate (max(10000, rate*budget)); deadline binds first. tests/test_wp3_uci_time_budgets.py 3/3 (allocate_time direct; fail confirmed pre-fix) |
| S13-F11 | medium | WP3 | WP3-agent | fixed | 3f65945 | n |The encode → tensor → (autocast + channels_last) → softmax → (policy, scalar value)... match_runner evaluator gates use _is_cuda_device (cuda:0 takes autocast/channels_last path); tests/test_wp3_match_runner_device.py 3/3. REMAINDER COMPLETE (WP5b, efb49c2): shared python/eval/position_eval.py (is_cuda_device/autocast_ctx/evaluate_positions) now backs all 7 sites in match_runner/uci_engine/puzzles incl. UCIEngine._eval_callback (WP2 region free); tests/test_wp5b_shared_eval_helper.py 6/6 |
| S13-F18 | low | WP3 | WP3-agent | fixed | 7a2458b | n |All StockfishPlayer handshake loops (uci/isready/ucinewgame/set_elo) break on the FIRST... _await_uci_token waits for the token (bounded handshake_timeout=30s default); get_move restart forfeits instead of aborting match. tests/test_wp3_stockfish_player.py 5/5 |
| S17-F04 | medium | WP3 | WP3-agent | fixed | bdf51c5 | n |The mandatory safety watchdog (RSS > 6 GB or free RAM < 2 GB) breaks the sampling loop, but... watchdog_event recorded in summary['watchdog_triggered'] + top-level watchdog_triggered_trials. tests/test_wp3_bench_watchdog.py 3/3 (real run_trial loop, collaborators mocked; fail confirmed pre-fix) |
| S17-F05 | medium | WP3 | WP3-agent | fixed | e9801ed | n |All three MCTS sweep scripts silently fall back to randomized weights when the checkpoint... All three sweep scripts SystemExit on missing/invalid checkpoint before any benchmark work. tests/test_wp3_sweep_fail_closed.py 9/9 (fail confirmed pre-fix: 6 failed) |
| S17-F07 | medium | WP3 | WP3-agent | fixed | facee20 | n |The measurement layer is built on private internals of production classes. UCIEngine.eval_callbacks() accessor + bench_uci_callback_ab uses it; tests/test_wp3_uci_eval_callbacks.py 2/2. REMAINDER COMPLETE (WP5b, f8a817e): WorkerBatchAggregator public telemetry API (submit_synthetic->PendingEvaluation, reset_window_counters, snapshot_counters, set_batching_limits); bench_selfplay/benchmark_batch_sizes migrated (duck-typed fallback kept for their test doubles); stale test_model_prediction_semantics aggregator test now drives the public path (pre-existing IndexError resolved); tests/test_wp5b_aggregator_telemetry.py 9/9 |
| S18-F01 | high | WP3 | WP3-agent | fixed | 395db2a | n |The pentanomial SPRT (the primary promotion decision) assumes consecutive stored records... order_batch_results_for_pairs sorts by (pair_idx, cand_white), game_idx re-derived; tests/test_wp3_sprt_pairing.py 3/3 (wrong pairing [0.5,0.25] vs correct [0.75,0.0]; fail confirmed pre-fix) |
| S18-F02 | high | WP3 | WP3-agent | fixed | af607c8 | n |_torch_evaluator unwraps checkpoints with state.get("model_state_dict", state) only. --checkpoint mandatory; canonical unwrap model->model_state_dict->state_dict; arch inferred; strict=True. tests/test_wp3_rescore_buffer.py 5/5 (fail confirmed pre-fix: 3 failed) |
| S18-F08 | medium | WP3 | WP3-agent | fixed | 7bec863 | n |The docstring declares a deterministic set that "must never be changed once created", but... Reuse verifies sha256 vs provenance; re-fetch refused when set/manifest exists but mismatches; legacy sets warn. tests/test_wp3_fetch_puzzles_freeze.py 5/5 (fail confirmed pre-fix: 3 failed) |
| S18-F23 | low | WP3 | WP3-agent | fixed | af607c8 | n |torch.load(checkpoint, map_location=torch_device) without weights_only=True, while every... torch.load(weights_only=True) in rescore_buffer _load_checkpoint_state; untrusted pickled payload refused. tests/test_wp3_rescore_buffer.py 5/5 |
| S03-F02 | medium | WP4 | WP4-agent | fixed | 1d630ae | n | Invalid preset value falls back to the config-file tier (fallback=effective_val) and no longer claims the preset tier in provenance; simulations/sims extras covered. tests/test_wp4_config_precedence.py 19/19 |
| Tier-3 (preset) validation violates the documented precedence chain |
| S03-F03 | medium | WP4 | WP4-agent | fixed | 1d630ae | n | Token builder extracted to main.build_operation_tokens: store_true-backed bool flags emit iff truthy; inverted op-registry bool defaults (puzzles_solve.human_guess, models_export.weights_only) aligned with parser defaults. tests/test_wp4_config_precedence.py |
| Interactive "Quick Run" silently inverts advertised bool defaults for two operations |
| S03-F04 | medium | WP4 | WP4-agent | fixed | 1d630ae | n | Op-registry numeric defaults corrected to parser defaults (train_rl.concurrent_games 24, train_rl.batch_size 512, match_run.workers 4, puzzles_eval.mcts_puzzles 50); enrichment single-sources every non-positional/non-required default from the parser catalog. tests/test_wp4_config_precedence.py |
| Interactive "Quick Run with Defaults" does not run with the CLI defaults |
| S03-F06 | medium | WP4 | WP4-agent | fixed | 1d630ae | n | resolve_configuration canonicalizes the typed command token via the parser (new optional parser kwarg, wired at main.py + presets-run call sites); display, short-flag lookup and propagation share one canonical name. tests/test_wp4_config_precedence.py |
| ResolvedConfiguration.summary_table() filters rows by the raw typed command token, while... |
| S03-F08 | medium | WP4 | WP4-agent | fixed | 1d630ae | n | launch_preset_quick threads _INTERACTIVE_CONFIG_PATH via with_global_config; run_preset_exec falls back to the operator's global --config. tests/test_wp4_config_precedence.py |
| launch_preset_quick (Path A) drops the interactive menu's global --config, unlike every... |
| S03-F11 | low | WP4 | WP4-agent | fixed | 6e7611b | n | CWD-dependent 'first existing data file' defaults resolve at call time against REPO_ROOT via helpers (default_filter_input_pgn/default_build_input_pgn/default_tactics_csv), applied by the enrichment pass; fresh-interpreter foreign-CWD reproduction green. tests/test_wp4_cli_checkpoint_scan.py |
| Operation registry defaults are computed at import time from the *current working directory* |
| S03-F14 | low | WP4 | WP4-agent | fixed | 6e7611b | n | get_available_checkpoints reads scalars via the shared mmap-backed peek_checkpoint_metadata (no full state-dict materialization per file); corrupt/untrusted payloads degrade non-fatally incl. pickle.UnpicklingError. tests/test_wp4_cli_checkpoint_scan.py |
| get_available_checkpoints calls torch.load(..., weights_only=True) on *every* discovered... |
| S03-F15 | low | WP4 | WP4-agent | fixed | 1d630ae | n | Env tier prefers the first VALID env spelling (invalid canonical form no longer shadows a valid alias form); int coercion warns on stderr when truncating a fractional float. tests/test_wp4_config_precedence.py |
| Two minor env-tier semantics gaps |
| S03-F17 | low | WP4 | WP4-agent | fixed | 1d630ae | n | CLI-tier detection scoped to the canonical command's fields (applicable_workflows or propagate_attrs) and reads only dests whose own flag was typed: puzzles eval --batch-size no longer marks training.batch_size CLI nor feeds mcts.batch_size; gate applies only when a parser was supplied (alias-safe). tests/test_wp4_config_precedence.py |
| CLI-tier detection is command-agnostic |
| S04-F15 | medium | WP4 | WP4-agent | fixed | 6e7611b | n | discover_checkpoints applies the same is_checkpoint_disqualified screen as get_available_checkpoints (ZC-010). tests/test_wp4_cli_checkpoint_scan.py |
| discover_checkpoints() does not filter quarantined/disqualified checkpoints, while... |
| S04-F17 | low | WP4 | WP4-agent | fixed | 6e7611b | n | discover_checkpoints uses the metadata peek (validity semantics preserved); inspect_model/compare_models load each file exactly once via _load_validated_checkpoint. tests/test_wp4_cli_checkpoint_scan.py |
| Checkpoints are repeatedly loaded in full |
| S14-F01 | medium | WP4 | WP4-agent | fixed | 792ba61 | n | verify_checkpoint_identity's unconditional verified catch-all made conditional: only status=='verified' carries the label; unknown/curator statuses echoed fail-closed with detail. tests/test_wp4_registry_failclosed.py 13/13 |
| verify_checkpoint_identity ends with an unconditional return {"status" |
| S14-F09 | low | WP4 | WP4-agent | fixed | 792ba61 | n | load_registry converts corrupt/truncated JSON into actionable DefaultCheckpointError naming the file + recovery recipe. tests/test_wp4_registry_failclosed.py |
| load_registry raises FileNotFoundError only for a missing file; a corrupt/truncated... |
| S14-F10 | low | WP4 | WP4-agent | fixed | 792ba61 | n | Designated tie-break sorts on the id's numeric component (raw id as fallback): ckpt-100 beats ckpt-99. tests/test_wp4_registry_failclosed.py |
| The multiple-designated-checkpoint tie-break sorts ids as raw strings... |
| S15-F04 | medium | WP4 | WP4-agent | fixed | 792ba61 | n | Fail-open screen preserved but logs a WARNING naming the artifact when the quarantine registry is unavailable or the hash is unreadable; dead except OSError removed. tests/test_wp4_registry_failclosed.py |
| The ZC-095/ZC-010 disqualification screen is fail-open |
| S16-F13 | low | WP4 | WP5c-agent | fixed | 0961767 | n | Single inspection pass in _select_resume_checkpoint (S16-F13): one inspect_rl_checkpoint torch.load per *.pt (was two: a hardcoded (12,128) run-id pass + an exp_arch eligibility pass), infos stored and terminal run_ids derived from them; exp_arch used throughout (server-model arch, 12x128 fallback); quarantined files still inspected so ZC-055 sibling exclusion is preserved. Test test_s16_f13_resume_scan_inspects_each_checkpoint_once (pre-fix FAIL: 2 inspections/file incl. (12,128)) + test_phase4_audit_remediation/rl_resume_and_pacing/wp5a_phase4_gates/wp5a_phase4_baseline_reuse/phase4_fresh_start_handoff/wp_l04/wp_m07/wp_m12/artifact_governance 83 passed, 6 skipped |
| S18-F14 | medium | WP4 | WP4-agent | fixed | 542214c | n | python/model/checkpoint_loader.py is the single implementation (canonical unwrap, metadata-or-shape arch inference, strict load, weights_only); migrated 9 sites: rescore_buffer (WP3 behavior preserved), run_sprt, run_head_to_head, eval_heldout, eval_puzzles_now, run_calibrated_baseline, verify_guardrails, test_value_signs, eval_val_reliability. DEFERRED call sites RESOLVED by WP5c (0066e18): bench_selfplay checkpoint-file branch + benchmark_batch_sweep/benchmark_concurrency_sweep/benchmark_verification loaders migrated to load_chessnet_checkpoint (S17-F05 fail-closed refusals, SystemExit wrapping, post-load .to/.eval/channels-last preserved; server/cpu-model in-memory state_dict copies are not checkpoint loads and stay local). measure_model_lag/profile_real_pacing/profile_cuda_events have NO checkpoint-file loading (in-memory server.model copies / fresh construction) — nothing to migrate; verify_parity remains out of the finding's site list. WP4's eval_puzzles_now migration regression (test_eval_puzzles_now_none_baseline_formatting) repaired test-side (0949231): the stub's empty 'model' dict violated the S18-F02 fail-closed contract; test_baselines.py 14/14. tests/test_wp4_checkpoint_loader.py 12/12 + WP3 test_wp3_rescore_buffer 5/5 |
| Checkpoint loading + architecture inference is re-implemented at least nine times across... |
| S01-F01 | medium | WP5 | WP5-agent | deferred |  | n | [DEFER: C++/pyd rebuild - cpp/src/mcts.cpp requires recompiling zeropawn_cpp.pyd] |
| S01-F03 | medium | WP5 | WP5-agent | deferred |  | n | [DEFER: C++/pyd rebuild - cpp/src/mcts.cpp requires recompiling zeropawn_cpp.pyd] |
| S01-F04 | medium | WP5 | WP5-agent | deferred |  | n | [DEFER: C++/pyd rebuild - cpp/src/mcts.cpp requires recompiling zeropawn_cpp.pyd] |
| S01-F07 | medium | WP5 | WP5-agent | deferred |  | n | [DEFER: C++/pyd rebuild - cpp/src/mcts.cpp requires recompiling zeropawn_cpp.pyd] |
| S03-F05 | medium | WP5 | WP5-agent | fixed | b938406 | n | Gated --print-resolved on get_output_mode() != OutputMode.PROTOCOL and routed KeyboardInterrupt/Exception errors to err_console(markup=False) in PROTOCOL mode. tests/test_wp5_cli_train_remediation.py + tests/test_uci_protocol.py |
| S03-F07 | medium | WP5 | WP5-agent | fixed | 6f7dbf7 | n | Validated data and data['settings'] are dicts in load_config_file, emitting emit_config_warning and returning {} otherwise. tests/test_wp5_cli_train_remediation.py + tests/test_cli_coverage_and_config.py |
| S03-F10 | medium | WP5 | WP5-agent | deferred |  | n | Three near-identical copies of the "parse tokens → resolve 5-tier config → propagate →... [DEFER: triplicated dispatcher - multi-file dedup refactor, needs design] |
| S04-F03 | medium | WP5 | WP5-agent | deferred |  | n | The verify and non-verify Phase4Orchestrator(...) constructions are two ~68-line... [DEFER: 68-line duplicated orchestrator ctor - refactor, needs design] |
| S04-F04 | medium | WP5 | WP5-agent | fixed | a8f03f5 | n | Dropped nonexistent tools/stockfish.exe fallback in run_training and failed closed via _fail when resolve_stockfish(None) returns None or non-file. tests/test_wp5_cli_train_remediation.py |
| S04-F08 | medium | WP5 | WP5-agent | fixed | a8f03f5 | n | Updated --max-wait-ms help text to document live self-play inference batch aggregator wait behavior. tests/test_wp5_cli_train_remediation.py |
| S04-F22 | medium | WP5 | WP5-agent | fixed | 30cc930 | n | Rejected empty/whitespace solution in run_manual_add and validated all sequential solution moves via game.is_legal/make_move_uci. tests/test_wp5_cli_train_remediation.py |
| S05-F02 | medium | WP5 | WP5-agent | fixed | 3cd6154 | n |  inspect renders Unknown for missing/null num_samples instead of ValueError/TypeError. tests/test_wp5a_commands_data.py |
| S05-F03 | medium | WP5 | WP5-agent | fixed | 3cd6154 | n |  zip auto-extraction stages to .part + os.replace; partial file cleaned on failure. tests/test_wp5a_commands_data.py |
| S05-F04 | medium | WP5 | WP5-agent | fixed | 3cd6154 | n |  explicit missing --input/--pgn fails closed; auto-discovery only for parser-default inputs. tests/test_wp5a_commands_data.py |
| S05-F07 | medium | WP5 | WP5-agent | deferred |  | n | Three near-identical ~60-line blocks [DEFER: CLI helper extraction refactor (REPORT 3.2.3)] |
| S05-F11 | medium | WP5 | WP5-agent | fixed | abdf809 | n |  MCTS row compares against the recorded MCTS baseline (sha/name lookup, verified) or omits the delta. tests/test_wp5a_commands_puzzles.py |
| S05-F12 | medium | WP5 | WP5-agent | fixed | abdf809 | n |  run_learn_puzzles validates numerics (count/lr/anchor-ratio + shared checks) before any model load. tests/test_wp5a_commands_puzzles.py 12/12 |
| S05-F16 | medium | WP5 | WP5-agent | fixed | 771575d | n |  match batch --pgn/--output-json route safe_resolve ValueError/OSError through _fail. tests/test_wp5a_match_book_paths.py |
| S05-F19 | medium | WP5 | WP5-agent | deferred |  | n | The ~50-line preamble (S5-07 empty---checkpoint rejection, default resolution,... [DEFER: CLI preamble helper extraction refactor (REPORT 3.2.3)] |
| S05-F20 | high | WP5 | WP5-agent | fixed | 079da8f | n |  book evaluate preserves stored stockfish evidence; atomic temp+replace export. tests/test_wp5a_book_evaluate.py 2/2 |
| S05-F21 | medium | WP5 | WP5-agent | fixed | 771575d | n |  book build syncs canonical only when the export target IS the canonical book; sync failures reported. tests/test_wp5a_match_book_paths.py |
| S06-F01 | high | WP5 | WP5-agent | fixed | 0c88f8b | n |  search fails closed (rc=1) when a requested checkpoint file is missing; '' remains the only uniform-evaluator request. tests/test_wp5a_search_checkpoint.py 2/2 |
| S06-F02 | medium | WP5 | WP5-agent | fixed | 0564ba0 | n |  cleanup dry-run prints the built summary panel (empty stray table removed). tests/test_wp5a_cli_misc.py 12/12 |
| S06-F03 | medium | WP5 | WP5-agent | fixed | 0564ba0 | n |  NO_COLOR no longer folds into is_interactive; quarantine prompt restored for NO_COLOR=1 ttys. tests/test_wp5a_cli_misc.py |
| S06-F04 | medium | WP5 | WP5-agent | fixed | 0564ba0 | n |  wizard [V] preview reuses split_direct_command_tokens (shared with build_preset_tokens); no orphan flags before placeholders. tests/test_wp5a_cli_misc.py |
| S06-F05 | medium | WP5 | WP5-agent | fixed | 0564ba0 | n |  bare bench delegates with bench-selfplay defaults (full_sims 50; typed --sims honored); typed --output routes to sweep; dispatch documented. tests/test_wp5a_cli_misc.py |
| S06-F06 | medium | WP5 | WP5-agent | fixed | 0564ba0 | n |  runs recover prefers resumable checkpoints inside the named run dir before the shared checkpoints dir. tests/test_wp5a_cli_misc.py |
| S06-F08 | medium | WP5 | WP5-agent | fixed | 0564ba0 | n |  terminate_process_tree kills the tree first (taskkill /F /T on Windows; killpg with start_new_session on POSIX). tests/test_wp5a_cli_misc.py grandchild-kill test |
| S06-F09 | medium | WP5 | WP5-agent | fixed | 0564ba0 | n |  run_config_get mirrors run_config_list four-branch bounds rendering. tests/test_wp5a_cli_misc.py |
| S06-F10 | medium | WP5 | WP5-agent | fixed | 0564ba0 | n |  --format json emitted via sys.stdout.write (no Rich soft-wrap) in search/hardware. tests/test_wp5a_cli_misc.py json-parse test |
| S07-F01 | medium | WP5 | WP5-agent | fixed | a94f8bf | n |  in-memory flush copies shards + final meta under self._lock (no torn shards vs meta). tests/test_wp5a_replay_buffer.py 4/4 |
| S07-F02 | medium | WP5 | WP5-agent | fixed | a94f8bf | n |  sidecars opened after _load_meta geometry validation; mismatched load no longer zeroes masks.bin/extras.bin. tests/test_wp5a_replay_buffer.py |
| S07-F07 | medium | WP5 | WP5-agent | fixed | a94f8bf | n |  module docstring randomness contract updated to the dedicated self.generator reality (ZC-243). tests/test_wp5a_replay_buffer.py |
| S08-F03 | medium | WP5 | WP5-agent | fixed | 0d4f0e6 | n | Retried predict_batch once after torch.cuda.empty_cache() on OOM in legacy SHM serving loop before falling back to sentinel-drain. tests/test_wp5_cli_train_remediation.py + tests/test_inference_server.py |
| S08-F04 | medium | WP5 | WP5-agent | fixed | 12a2db3 | n | Moved query_gpu_metrics() call outside MetricsTracker._lock in compute_metrics(). tests/test_wp5_cli_train_remediation.py + tests/test_metrics.py |
| S09-F01 | medium | WP5 | WP5-agent | fixed | 5b68207 | n | Replaced truthy `or` with `is None` identity check for replay_buffer in RLTrainer.load_checkpoint and save_checkpoint so empty buffers bind/check dataset receipts. tests/test_wp5_cli_train_remediation.py + tests/test_wp2_mlh_rl_trainer.py |
| S10-F01 | medium | WP5 | WP5-agent | deferred |  | n | The resume contract binds volatile, non-content policy state into dataset_identity, which... [DEFER: resume-contract semantics change, needs design decision] |
| S10-F02 | medium | WP5 | WP5-agent | deferred |  | n | Opening-policy "resume" is only a warm start [DEFER: opening-policy resume semantics change, needs design decision] |
| S10-F03 | medium | WP5 | WP5c-agent | fixed | 4882612 | n | evaluate_opening_policy now applies the SAME objective as train_opening_step: legal_masked_policy_loss(label_smoothing=0.0) (with its illegal-label data-integrity gate) instead of plain full-vocabulary CE, and logits are masked to legal actions (-inf) before compute_accuracy_topk so an illegal move can no longer steal a top-1/top-3 slot or inflate best-model selection. policy_target soft-label branch and the no-mask plain-CE fallback unchanged. Test test_evaluate_opening_policy_uses_masked_objective (pre-fix FAIL: val_top1 0.0 vs 100.0) + test_opening_policy_training 4/4, test_opening_book_resume_provenance/test_audit_pipeline_fixes/test_data_integrity_p2_fixes/test_puzzle_dataset/test_sampler_seed_propagation/test_wp_m05_remediation 64 passed |
| S10-F04 | medium | WP5 | WP5-agent | deferred |  | n | The connect4 entropy regularizer contradicts its claimed parity in two ways [DEFER: entropy-regularizer parity semantics, needs design decision] |
| S11-F03 | medium | WP5 | WP5c-agent | deferred | 8587f14 | n | _check_build_record comment corrected (SKIPPED forces overall="incomplete"); [DEFER: CLI --write-receipt / --scan-planes bounded default in python/cli/commands_data.py is outside WP5 data ownership and requires design decision] |
| S11-F04 | medium | WP5 | WP5c-agent | fixed | 8587f14 | n | check_split_integrity caches per-split _plane_row_hashes across pairs (3 splits hashed once each instead of twice). tests/test_wp5_data_fixes.py + data integrity suite 33 passed, 5 skipped |
| S11-F05 | medium | WP5 | WP5c-agent | fixed | 75527d0 | n | build_binary_dataset docstring updated to document actual RAM bounds (train chunk-streamed; val/test ~3% + train_state_keys + seen_games buffered). |
| S11-F10 | medium | WP5 | WP5c-agent | fixed | 75527d0 | n | OUTCOME_UNAVAILABLE single-sourced in dataset_contract.py; dataset.py, build_dataset.py, stockfish_eval.py, build_tactics.py, build_puzzle_dataset.py, build_opening_dataset.py import from dataset_contract (no transitive zeropawn_cpp/chess.pgn import). tests/test_wp5_data_fixes.py 2/2 |
| S12-F01 | medium | WP5 | WP5-agent | fixed | 24e3f21 | n |  StockfishEvaluator closes the spawned engine on UCI-handshake failure. tests/test_wp5a_data_rest.py |
| S12-F02 | medium | WP5 | WP5-agent | fixed | 24e3f21 | n |  centipawns_to_wdl calibration comment corrected (P(win)=50% at +1.00 pawn; divergence from native WDL documented); math pinned by characterization test. tests/test_wp5a_data_rest.py |
| S12-F04 | medium | WP5 | WP5-agent | fixed | 24e3f21 | n |  position_key canonicalizes ep by legality; legal-ep/standard-ep spellings share one key. tests/test_wp5a_data_rest.py |
| S12-F06 | medium | WP5 | WP5-agent | fixed | 24e3f21 | n |  resume sends If-Range from a recorded ETag/Last-Modified sidecar; no validator (or 200 answer) restarts from byte 0. tests/test_wp5a_data_rest.py + updated test_download.py/test_data_integrity.py resume fixtures |
| S12-F09 | medium | WP5 | WP5-agent | fixed | 24e3f21 | n |  build_puzzle_dataset docstring documents the masked value target (synthetic label removed). tests/test_wp5a_data_rest.py |
| S12-F18 | medium | WP5 | WP5-agent | deferred |  | n | Three near-identical ~100-line _write_dataset_split implementations (plus build_tactics'... [DEFER: 4x write_split dedup refactor (REPORT 3.2.3)] |
| S13-F05 | medium | WP5 | WP5-agent | fixed | 56b62e7 | n | _wait_for_running_search() moved to the top of the go branch (before side_to_move/_go_search_limits native reads); ZC-215 ponder-flag ordering kept. tests/test_wp5b_uci_go_wait_order.py 2/2 (order-recorder test fails pre-fix); test_uci_stall_safety 8/8 |
| S15-F01 | medium | WP5 | WP5c-agent | fixed | 5a38d59 | n | git_commit(short=False) passes ["rev-parse", "HEAD"] (no duplicate HEAD) and takes first line. tests/test_wp5_common_fixes.py |
| S15-F03 | medium | WP5 | WP5c-agent | fixed | 5a38d59 | n | atomic_write_text/atomic_torch_save use unique per-writer tmp (<name>.<pid>.<uuid>.tmp) + cleanup on failure; artifact_lock documented. tests/test_wp5_common_fixes.py |
| S15-F05 | medium | WP5 | WP5c-agent | fixed | 5a38d59 | n | verify_baseline_checkpoint compares full 64-char expected_baseline_sha256 when present (prefix fallback only if empty). tests/test_wp5_common_fixes.py 4/4 + governance/quarantine 19/19 |
| S15-F11 | medium | WP5 | WP5-agent | deferred |  | n | Three hand-maintained, **divergent** native-extension search-path lists [DEFER: native search-path list unification refactor (REPORT 3.2.3)] |
| S16-F02 | high | WP5 | WP5-agent | fixed | 7eef616 | n |  _current_model_sha falls back to the resumed checkpoint before the first save, making ZC-142 baseline reuse live. tests/test_wp5a_phase4_baseline_reuse.py 3/3 |
| S16-F03 | medium | WP5 | WP5-agent | fixed | 2c6d5c8 | n |  ZC-087 resume gate reads the run manifest from self.run_manifest_path (log dir) with the old location as fallback. tests/test_wp5a_phase4_gates.py 7/7 |
| S16-F04 | medium | WP5 | WP5-agent | deferred |  | n | Passing --seed silently collapses self-play to a single concurrent game [DEFER: determinism-vs-concurrency semantics, needs design decision] |
| S16-F05 | medium | WP5 | WP5-agent | fixed | 2c6d5c8 | n |  low-GPU trigger measures a 600s wall-clock window (LOW_GPU_SUSTAINED_SEC), reset on healthy readings. tests/test_wp5a_phase4_gates.py |
| S16-F07 | medium | WP5 | WP5-agent | fixed | 2c6d5c8 | n |  _status_for_checkpoint ctor-initialized; _set_terminal_status first-writer-wins with monotonic severity upgrade; all writes routed through it. tests/test_wp5a_phase4_gates.py |
| S16-F08 | medium | WP5 | WP5-agent | fixed | 2c6d5c8 | n |  run_eval_cycle raises SafetyTriggerException when stop_event is set (cycle start and between puzzle/match phases). tests/test_wp5a_phase4_gates.py |
| S17-F01 | high | WP5 | WP5-agent | fixed | 8433e0d | n | StubGameWorker now issues bursts via WorkerBatchAggregator.submit_synthetic (S17-F07 public path; 4-tuple/4-slot contract by construction) instead of poking pending with pre-ZC-149 3-tuples; flush counters via snapshot_counters. tests/test_wp5b_bench_dispatcher_ceiling.py 1/1 (pre-fix: IndexError tuple index out of range, dispatcher thread died, zero latencies) |
| S17-F02 | medium | WP5 | WP5-agent | fixed | bf14965 | n | seed_replay_buffer now reads uint8 outcomes, uses PLANES_SHAPE/NUM_ACTIONS, and skips masked/invalid rows without fabricating labels. tests/test_wp5_eval_bench_fixes.py |
| S17-F03 | medium | WP5 | WP5-agent | fixed | cfb6062 | n | ab_bench only writes AB_DONE.json when a valid summary is produced; failures/timeouts write AB_FAILED.json and retry on resume. tests/test_wp5_eval_bench_fixes.py |
| S17-F06 | medium | WP5 | WP5-agent | deferred |  | n | Heavy copy-paste across the ~20 scripts [DEFER: bench-lib extraction across ~20 scripts, refactor (REPORT 3.2.3)] |
| S18-F03 | medium | WP5 | WP5-agent | fixed | 5f4c021 | n | MatchRunner validates cap_policy against VALID_CAP_POLICIES=('exclude','draw') and run_calibrated_baseline restricts --cap-policy choices to MatchRunner.VALID_CAP_POLICIES. tests/test_wp5_eval_bench_fixes.py, tests/test_match_runner.py |
| S18-F04 | medium | WP5 | WP5-agent | fixed | 3a7c8e5 | n | run_head_to_head stores outcome_class in pairs_results and build_pair_scores excludes engine_failure pairs cleanly. tests/test_wp5_eval_bench_fixes.py |
| S18-F06 | medium | WP5 | WP5-agent | fixed | a3e97fa | n | fetch_tactics derives rating bins from min_rating/max_rating via build_bins instead of ignoring lo/hi. tests/test_wp5_eval_bench_fixes.py |
| S18-F11 | medium | WP5 | WP5-agent | fixed | 16b8ecc | n | verify_uci and verify_launchers return (False, msg) instead of raising AssertionError and enforce 120s subprocess timeouts. tests/test_wp5_eval_bench_fixes.py |
| S18-F13 | medium | WP5 | WP5-agent | fixed | 788a320 | n | setup_env.ps1 builds $candidateDirs with statements instead of statement-comma syntax inside @(...). tests/test_wp5_eval_bench_fixes.py |
| S18-F16 | medium | WP5 | WP5-agent | fixed | 02f95ca | n | run_all_baseline uses models/checkpoints_* paths, adds __main__ guard, and fails fast if checkpoints are missing; run_calibrated_baseline docstring updated. tests/test_wp5_eval_bench_fixes.py |
| S02-F01 | medium | WP6 | WP6-agent | fixed | db2345f | n | Added horizontal + both diagonal wins (both branch ends), 42-move full-board draw (winner==-1, terminal_value==0, legal_actions empty, raise on move), finished-game apply_action raise, encode_state own/opp/turn planes, and clone independence in cpp/tests/test_main.cpp::test_connect4. Verified via standalone g++ harness against connect4.cpp (CONNECT4_EXTRA_PASS); note full test_main.cpp fails to compile pre-existing on Evaluator->EvalOut mismatch. |
| S19-F01 | medium | WP6 | WP6-agent | fixed | 36cf4c8 | n | Self-comparing LR assert replaced with optimizer-vs-scheduler LR sync check driven through real trainer update. tests/test_wp6b_recon.py scope; mutation-checked |
| S19-F02 | medium | WP6 | WP6-agent | fixed | 2afbcff | n | Warm-start pacing gate test drives real load_checkpoint + orchestrator gate math. tests/test_rl_resume_and_pacing.py |
| S19-F03 | medium | WP6 | WP6-agent | fixed | 86416ce | n | SLQ-16 gradient-clear pin driven through real train_supervised window handler. tests/test_supervised_remediation_regressions.py |
| S19-F05 | medium | WP6 | WP6-agent | fixed | f233edf | n | CLI defaults test parses the real run_phase4_rl parser and exercises the override flow. tests/test_rl_trainer.py |
| S19-F07 | medium | WP6 | WP6-agent | fixed | 0d6c6f7 | n | Worker/inference/replay tests hermetic — repo-artifact probes dropped. tests/test_inference_server.py, tests/test_replay_buffer.py, tests/test_worker.py |
| S20-F01 | high | WP6 | WP6-agent | fixed | 20aed95 | n | F-8 parity test really exercises the intra-tree batched path (B=4) with batch-contract pins. tests/test_search_quality_remediation.py |
| S20-F02 | high | WP6 | WP6-agent | fixed | f30e11c | n | N-07 repetition plane pinned at 30 with non-repetition control; hermetic UCI constructors. tests/test_uci.py |
| S20-F03 | medium | WP6 | WP6-agent | fixed | 3619d25 | n | Baseline parity skip-gated behind real fixtures; determinism split into honest always-run tests. tests/test_subtree_reuse.py |
| S20-F04 | medium | WP6 | WP6-agent | fixed | 70a3475 | n | Engines built with explicit model-less CPU defaults (f30e11c, 3619d25, 70a3475). tests/test_uci.py, tests/test_subtree_reuse.py, tests/test_chess_rules_remediation.py, tests/test_uci_protocol.py |
| S20-F05 | medium | WP6 | WP6-agent | fixed | bf17c36 | n | VRAM benchmark opt-in via ZEROPAWN_VRAM_TEST=1 (no unconditional GPU allocation). tests/test_chess_net.py |
| S20-F06 | medium | WP6 | WP6-agent | fixed | 9e87aaa | n | Stale terminal-eval docstring corrected; reference never evaluates terminal states is asserted. tests/test_mcts_internal_batched_parity.py |
| S21-F01 | high | WP6 | WP6-agent | fixed | 0352e6d | n | Masked tactical outcome pins the ZC-167 255 sentinel, not the retired -1 decode. tests/test_dataset_training.py |
| S21-F02 | medium | WP6 | WP6-agent | fixed | 40d41ce | n | Both tests now drive real code: process_pgn_game (URL identity + hash_game_id + 2/3% thresholds, boundary-pinned) and _outcome_to_value_target calibration semantics. Mutation-proofed (identity corrupt → fail; sentinel 254 → fail). tests/test_split_integrity.py 2/2 |
| S21-F03 | medium | WP6 | WP6-agent | fixed | 15aeaf1 | n | Real boundary check: model/eval/uci packages have zero syzygy refs; tb_adjudicate imported only by worker.py+syzygy_dataset.py; zeropawn_cpp MCTS surface tablebase-free. Mutation: injected python/eval/_defect_probe.py import → test failed → removed. tests/test_syzygy_remediation.py |
| S21-F04 | medium | WP6 | WP6-agent | fixed | d7c654a | n | test_rl_wdl_loss_safety_gate drives real RLTrainer.train_step: raw 5-class raises ValueError (fail-closed, step_num==0), remapped trains cleanly, all-255 masked batch yields wdl_loss 0. Mutation: gate-less simulation raises IndexError (not ValueError) → test would fail. tests/test_syzygy_rl_remapping.py 5/5 |
| S22-F01 | high | WP6 | WP6-agent | fixed | 6ddc75e | n | The test builds its own decay/no_decay split using the same predicate as production, then... |
| S22-F02 | high | WP6 | WP6-agent | fixed | 26daf05 | n | The test constructs ckpt_state dict itself and asserts the values it just wrote |
| S22-F03 | high | WP6 | WP6-agent | fixed | 26daf05 | n | Docstring says "Warm-start ignores opening run manifest equality check", but the test only... |
| S22-F04 | high | WP6 | WP6-agent | fixed | 26daf05 | n | The test re-implements the capped-draw scoring branch logic inline and asserts on its own... |
| S22-F05 | high | WP6 | WP6-agent | fixed | 26daf05 | n | The test builds a local dict and applies the fallback expression it is supposed to verify... |
| S22-F06 | high | WP6 | WP6-agent | fixed | 26daf05 | n | The test re-implements the value-cutoff adjudication loop (White-perspective conversion,... |
| S22-F07 | high | WP6 | WP6-agent | fixed | 82bc439 | n | The test patches torch.cuda, then computes safe_budget // sample_bytes inside the test and... |
| S22-F08 | high | WP6 | WP6-agent | fixed | ef89538 | n | The test builds its own argparse parser, parses its own args, and asserts argparse worked |
| S22-F09 | high | WP6 | WP6-agent | fixed | ef89538 | n | The test patches Phase4Orchestrator.__init__ to a no-op, hand-sets attributes, then... |
| S22-F10 | high | WP6 | WP6-agent | fixed | ef89538 | n | The test sets torch.backends.cudnn.deterministic = True itself and then asserts it is True |
| S22-F11 | high | WP6 | WP6-agent | fixed | 5633e14 | n | The test re-implements the tb_feasibility counting logic... |
| S22-F12 | high | WP6 | WP6-agent | fixed | df99ed3 | n | The test manually appends items to aggregator.pending and manually performs the... |
| S22-F13 | medium | WP6 | WP6-agent | fixed | df99ed3 | n | The first half of the test (real evaluate_planes_batch flush → first_arrival_time is None)... |
| S22-F14 | high | WP6 | WP6-agent | fixed | 170d607 | n | The test mocks train_step, then re-implements the orchestrator loop increment (if... |
| S22-F15 | high | WP6 | WP6-agent | fixed | 170d607 | n | After constructing a real Phase4Orchestrator, the test re-implements the baseline-eval... |
| S22-F16 | high | WP6 | WP6-agent | fixed | 170d607 | n | Same pattern as F15 |
| S22-F17 | high | WP6 | WP6-agent | fixed | e6fafe4 | n | The test computes the size-weighted average of a local list and asserts the arithmetic it... |
| S22-F18 | high | WP6 | WP6-agent | fixed | 3d87a5e | n | The test stubs runner.opening_book with a MagicMock and then calls the MOCK's get_move... |
| S22-F19 | high | WP6 | WP6-agent | fixed | 3d87a5e | n | The comment says "Emulate the inference logic from eval_puzzles_now" — the test copies the... |
| S22-F20 | high | WP6 | WP6-agent | fixed | 63ba86f | n | The test builds its own argparse parser with --warmup and asserts it parses |
| S22-F21 | high | WP6 | WP6-agent | fixed | 56415db | n | First half is a tautology |
| S22-F22 | high | WP6 | WP6-agent | fixed | 5f14c49 | n | The test constructs both generators itself (primary seed 42, secondary seed 42+2_000_003)... |
| S22-F23 | medium | WP6 | WP6-agent | fixed | df99ed3 | n | Docstring/heading claim "Acquire file lock during telemetry CSV header creation" (ZC-199's... |
| S22-F24 | medium | WP6 | WP6-agent | fixed | ef89538 | n | The test computes the compatible-key intersection itself and calls... |
| S22-F25 | medium | WP6 | WP6-agent | fixed | 3483d34 | n | mem_get_info/current_device are mocked, but the second scenario (12 GB free → capacity 10 >... |
| S22-F26 | medium | WP6 | WP6-agent | fixed | ed9497c | n | Both tests assert on source-code substrings of scripts ("buffer.close()" in source_text,... |
| S22-F27 | medium | WP6 | WP6-agent | fixed | e0d8f99 | n | Docstring claims "cleans up temporary merge dir and certifies receipt", but the test mocks... |
| S22-F28 | medium | WP6 | WP6-agent | fixed | b1cc96b | n | m14 imports zeropawn_cpp at module level (collection error, not a skip, when the native... |
| S22-F29 | medium | WP6 | WP6-agent | fixed | 97d0580 | n | The last pytest.raises(RuntimeError) intends to verify the client-side negative-version... |
| S23-F01 | medium | WP6 | WP6-agent | fixed | 5190262 | n | Test drives real run_operation_selection_flow (stub console answers '2', wizard boundary stub) and asserts captured config_path == from-menu.json; tautological self-assert dropped. Mutation: severed forwarding (config_path=None) → assert fails. tests/test_high_sweep_second_batch.py 5/5 |
| S23-F02 | medium | WP6 | WP6-agent | fixed | b7b7f9b | n | Test reads written game_ids.bin: seed=0 places C60 (bucket 80) together in train, B20 (bucket 7) in val; asserts both C60 gids share train, B20 in val, disjoint sets. Mutation: leaky per-sample gid assignment → C60-together assert fails. tests/test_audit_wp_h05.py 7/7 |
| S23-F03 | medium | WP6 | WP6-agent | fixed | 5449ad4 | n | Two differential tests drive real zeropawn_cpp.MCTS.search: all-mass-on-illegal and unequal sub-threshold legal masses must match a uniform-evaluator run exactly (pins shipped 1e-8 threshold + 1/k fallback, not the transcription). Discrimination probe: skewed above-threshold policy does NOT match uniform -> asserts discriminate. tests/test_policy_inference.py 6/6 |
| S23-F04 | medium | WP6 | WP6-agent | fixed | 6c475f7 | n | test_zc135_mid_epoch_resume_fast_forward_batch_idx drives real train_supervised(..., resume_path=ckpt_path) on 32-sample dataset (batch_size=8, batch_idx=2) and spies on train_step to assert 2 windows execute (batches 0-1 skipped). tests/test_audit_wp_h14.py 9/9 |
| S23-F05 | medium | WP6 | WP6-agent | deferred |  | n | [DEFER: systemic repo-wide "source guard" convention across 7+ test files (test_audit_wp_h16_harness.py, test_audit_untraced_findings.py, test_max_wait_ms_contract.py, test_launcher_mlh_weight.py, test_audit_wp_h14.py, test_audit_wp_h17.py, test_default_checkpoint_resolver.py); replacing with AST/behavioral alternatives requires a design decision on source-guard policy and large multi-file refactor] |
| S23-F06 | medium | WP6 | WP6-agent | fixed | d3285e8 | n | test_subprocess_bridge_cancellation polls bridge._proc with 15s deadline instead of fixed 0.5s sleep. tests/test_subprocess_bridge.py 4/4 (crash-recovery reconcile) |
| S23-F07 | medium | WP6 | WP6-agent | fixed | d3285e8 | n | test_mode_a_pure_cpu_subprocess timeout raised 25s->120s. tests/test_device_matrix.py 1/1 (crash-recovery reconcile) |
| S24-F01 | high | WP6 | WP6-agent | fixed | 26051f9 | n | docs/model_io_contract.md updated to 32-plane v2 layout (planes 0-31, ep=28, halfmove=29, rep=30, history-mask=31), 4,393,289 param signature, and ckpt-12 default. |
| S24-F02 | medium | WP6 | WP6-agent | fixed | 8c25fac | n | Removed unregistered ep1_safe row/checksum from README.md, dropped Elo strength claim in favor of registry-recorded metrics (no SPRT/Elo claim), and aligned val loss/epoch to 2.0846 (ep4, step 33304). |
| S24-F03 | medium | WP6 | WP6-agent | fixed | a13f503 | n | Updated docs/mcts_search_contracts.md: python/eval/batched.py marked retired/deleted, evaluator accepts 2- or 3-tuple (EvalOut, mlh_weight=0 bit-identical), c_puct=2.0 default with opt-in adaptive_cpuct. |
| S24-F07 | medium | WP6 | WP6-agent | fixed | 8c25fac | n | Unified README.md curated-operations counts (88/90 -> 89, matching OperationDef count) and updated native C++ test count (23 -> 33, matching cpp/tests/test_main.cpp main()). |
| S24-F08 | medium | WP6 | WP6-agent | fixed | b032711 | n | Added Generation 4 (2026-12-04 32-plane Stockfish-WDL dataset, receipts, row counts, ckpt-12 consumer) to docs/dataset_lineage.md and updated Generation 3 + row-arithmetic notes. |
| S24-F14 | medium | WP6 | WP6-agent | fixed | 6ce11a0 | n | Added build-dist job to .github/workflows/ci.yml: builds sdist + wheel via python -m build, installs wheel into a fresh venv, and smoke-tests zeropawn --help, python -m zeropawn --help, and zeropawn_cpp.version(). Validated with yaml.safe_load. |
| S01-F02 | low | WP7 | WP7-agent | fixed | 0c80927 | n | Updated max_depth_reached_ in internal-batched search() and search_batched() (reset at start of search_batched); verified via g++ test_wp_wave2a_cpp_fixes |
| S01-F05 | low | WP7 | WP7-agent | fixed | 0c80927 | n | Sized action_values to num_actions in terminal early returns of search() and search_batched(); verified via g++ test_wp_wave2a_cpp_fixes |
| S01-F06 | low | WP7 | WP7-agent | fixed | 0c80927 | n | Added is_searching_ RAII re-entrancy guard to search_batched() and updated THR-06 comment in bindings.cpp; verified via g++ test_wp_wave2a_cpp_fixes |
| S01-F08 | low | WP7 | WP7-agent | deferred |  | n | NN-cache keys fold draw_history_key, which hashes the *multiset of every position reached... [DEFER: NN-cache key semantics change, needs design decision] |
| S01-F09 | low | WP7 | WP7-agent | deferred |  | n | The ZC-264 refactor unified root aggregation but left other duplicates [DEFER: duplicated backup-loop dedup refactor] |
| S01-F10 | low | WP7 | WP7-agent | deferred |  | n | is_legal, make_move_uci, and apply_action triplicate the same validation sequence (format... [DEFER: triplicated action validation dedup refactor] |
| S01-F11 | low | WP7 | WP7-agent | fixed | 0c80927 | n | Removed unused Candidate::leaf_node, unreachable action_idx < 0 branch in search_batched(), and unused num_actions param in set_priors(); compiled with -Wall -Wextra (0 warnings) |
| S01-F12 | low | WP7 | WP7-agent | fixed | 0c80927 | n | Clarified [0, 255] halfmove policy bound in chess_game.cpp and search_batched vs internal-batched transposition dedup in mcts.hpp |
| S02-F02 | low | WP7 | WP7-agent | fixed | 6e5d405 | n | Added C++ Connect4 search_batched test in test_main.cpp (verified via g++) and documented Python ownership of bindings contracts |
| S02-F03 | low | WP7 | WP7-agent | deferred |  | n | search_batched exposes its last two positional parameters under arg3/arg4 [DEFER: requires .pyd rebuild + pybind11 to verify Python kwarg dispatch] |
| S02-F04 | low | WP7 | WP7-agent | fixed | 0c80927 | n | Documented intentional strict_float32=false forcecast asymmetry on serial evaluator path in bindings.cpp NB-3 comment |
| S02-F05 | low | WP7 | WP7-agent | fixed | 6e5d405 | n | Connect4::action_to_string now returns "" for out-of-range actions outside [0, COLS); verified via g++ |
| S02-F06 | low | WP7 | WP7-agent | fixed | 0c80927 | n | Documented c_style contiguity guarantee on stride invariant check in bindings.cpp extract_1d_policy |
| S02-F07 | low | WP7 | WP7-agent | deferred | 6e5d405 | n | Removed unused <algorithm> in connect4.cpp (verified g++); <pybind11/functional.h> in bindings.cpp [DEFER: pybind11 not installed locally to verify bindings.cpp compile] |
| S02-F08 | low | WP7 | WP7-agent | fixed | 6e5d405 | n | Renamed local abort to abort_fn in test_abort_fn_stops_search in cpp/tests/test_main.cpp |
| S02-F09 | low | WP7 | WP7-agent | fixed | 6e5d405 | n | Added alt_move field to MateCase in test_main.cpp instead of special-casing i == 3 |
| S02-F10 | low | WP7 | WP7-agent | fixed | 6e5d405 | n | Added comment in test_zc052 documenting chess_game.cpp/encoder.cpp NO_SQ dependency |
| S02-F11 | low | WP7 | WP7-agent | fixed | 6e5d405 | n | Pinned zeropawn::version() == "0.1.0" in test_stub() in cpp/tests/test_main.cpp; verified via g++ |
| S02-F12 | low | WP7 | WP7-agent | fixed | 6e5d405 | n | Added -Wall -Wextra for GNU/Clang and dropped redundant cxx_std_17 in cpp/CMakeLists.txt |
| S03-F09 | low | WP7 | WP7-agent | fixed | 1d630ae | n | DEFAULT_CONFIG_FILE/_duplicate_aliases/ResolvedConfiguration.is_explicitly_supplied already removed by 1d630ae (verified zero refs); module-level _is_explicitly_supplied kept (tests/test_wp_m11_remediation.py pins it) |
| S03-F12 | low | WP7 | WP7-agent | fixed | 3962137 | n | Dispatcher/registry-enrichment failures logged with exc_info (crash-recovery reconcile) |
| S03-F13 | low | WP7 | WP7-agent | fixed | 3962137 | n | enrich_operations_registry_from_parser logs exceptions with exc_info instead of silent pass (crash-recovery reconcile) |
| S03-F16 | low | WP7 | WP7-agent | deferred |  | n | resolve_path and safe_resolve are near-duplicates (NUL check → absolutize → resolve →... [DEFER: resolve_path/safe_resolve merge refactor] |
| S03-F18 | low | WP7 | WP7-agent | fixed | 9bf1ea0 | n | Removed hardcoded "88" count from OPERATIONS registry header comment |
| S04-F05 | low | WP7 | WP7-wave2b | fixed | ab36fe1 | y | Added is_file/is_dir checks for openings_path and human_dir in run_training. tests/test_wp7_wave2b.py |
| S04-F06 | low | WP7 | WP7-agent | fixed | 3c0ef88 | n | Dead -b alias branch + duplicate lr/warmup_steps special cases removed from raw-argv fallback (generic dest_flag match retained) |
| S04-F07 | low | WP7 | WP7-agent | fixed | 3c0ef88 | n | Dead data_dir/source_ratio getattr fallbacks removed (argparse aliases share dest train_dir/tactics_ratio) |
| S04-F09 | low | WP7 | WP7-wave2b | fixed | ab36fe1 | y | _supervised_artifact_ticket compares raw_ckpt_dir/raw_log_dir against documented defaults instead of bool(). tests/test_wp7_wave2b.py |
| S04-F10 | low | WP7 | WP7-wave2b | fixed | ab36fe1 | y | Validated num_blocks>=1, num_filters>=1, workers>=0; removed .endswith(".pt") heuristic in --checkpoint-dir. tests/test_wp7_wave2b.py |
| S04-F11 | low | WP7 | WP7-agent | fixed | 3c0ef88 | n | merge_datasets force kwarg dropped; FileExistsError no longer advises nonexistent --force/--yes flags (fail-closed raise kept) |
| S04-F12 | low | WP7 | WP7-wave2b | fixed | ab36fe1 | y | Updated commands_finetune.py docstring to document ephemeral TemporaryDirectory merge. tests/test_wp7_wave2b.py |
| S04-F13 | low | WP7 | WP7-wave2b | fixed | ab36fe1 | y | Added >0 validation (batch_size, lr, epochs, warmup_steps>=0) and try/except around train_supervised in run_finetune. tests/test_wp7_wave2b.py |
| S04-F14 | low | WP7 | WP7-wave2b | fixed | ab36fe1 | y | Routed path-form --resume through safe_resolve and documented digit-index caveat in help. tests/test_wp7_wave2b.py |
| S04-F16 | low | WP7 | WP7-wave2b | fixed | ab36fe1 | y | Added _first_not_none helper in models.py preserving 0.0 loss metadata. tests/test_wp7_wave2b.py |
| S04-F18 | low | WP7 | WP7-wave2b | fixed | ab36fe1 | y | Replaced inline __import__("time").time() with top-level import time in commands_models.py. tests/test_wp7_wave2b.py |
| S04-F19 | low | WP7 | WP7-agent | deferred |  | n | The catalog key available is computed for every spec (spec["available"] = spec["filename"]... [KEPT: tests/test_models_download_lineage.py asserts spec["available"] — rail: test-referenced = keep] |
| S04-F20 | low | WP7 | WP7-wave2b | fixed | ab36fe1 | y | build_model_catalog always includes "baseline" local-artifact entry when no designated checkpoint exists. tests/test_wp7_wave2b.py |
| S04-F21 | low | WP7 | WP7-agent | fixed | 3c0ef88 | n | all-baseline help/description corrected to 3 Elo levels x 2 checkpoints (matches run_all_baseline.py 1320/1500/1700 x finetuned/scaled) |
| S04-F23 | low | WP7 | WP7-wave2b | fixed | ab36fe1 | y | Non-append fetch_puzzles fetches only remaining count and preserves existing_rows. tests/test_wp7_wave2b.py |
| S04-F24 | low | WP7 | WP7-wave2b | fixed | ab36fe1 | y | Sniffed header row in run_import_puzzles and added finally tmp_path.unlink(missing_ok=True) in fetch/import. tests/test_wp7_wave2b.py |
| S05-F05 | low | WP7 | WP7-agent | fixed | bfacdde | n | Fetch-elite description corrected to Elo 2500+; --month default left unchanged (runtime date.today() default is behavioral, out of quick-win scope) |
| S05-F06 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | check-leakage rejects --max-positions < 1 with exit 2 and uses explicit None check. tests/test_wp7_wave3a.py |
| S05-F08 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | run_data_build_syzygy closes generator in try/finally and uses res.get(...) defaults. tests/test_wp7_wave3a.py |
| S05-F09 | low | WP7 | WP7-agent | fixed | bfacdde | n | hash_mb read directly from args (parser default 128; dead contradictory 64 fallback removed) |
| S05-F10 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | run_data_list wraps per-file stat().st_size in OSError-safe helper. tests/test_wp7_wave3a.py |
| S05-F13 | low | WP7 | WP7-agent | deferred |  | n | The ~30-line puzzle-file resolution block (explicit --puzzles-file via safe_resolve, then... [DEFER: puzzle-resolution helper extraction refactor] |
| S05-F14 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | puzzles learn --output defaults to None so explicit default path is honored in --curriculum mode. tests/test_wp7_wave3a.py |
| S05-F15 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | run_learn_puzzles guards device/model load; run_eval_puzzles guards evaluate_policy/evaluate_mcts via _fail. tests/test_wp7_wave3a.py |
| S05-F17 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | Interrupted 0-game match emits elo_ci_95=None and serializes with allow_nan=False. tests/test_wp7_wave3a.py |
| S05-F18 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | Odd --games emits explicit rounding notice in run_batch_match. tests/test_wp7_wave3a.py |
| S05-F22 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | run_book_build passes actual file names as source_name to corpus ingestion. tests/test_wp7_wave3a.py |
| S05-F23 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | run_book_inspect uses validate_fen_or_raise; run_book_evaluate guards corrupt book JSON/schema. tests/test_wp7_wave3a.py |
| S05-F24 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | run_book_evaluate closes StockfishSoundnessEvaluator in try/finally. tests/test_wp7_wave3a.py |
| S05-F25 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | run_book_build_puzzles adds REPO_ROOT fallback for --csv/--output and --force overwrite guard. tests/test_wp7_wave3a.py |
| S05-F26 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | run_book_train warns when both --warm-start and --resume are passed. tests/test_wp7_wave3a.py |
| S05-F27 | low | WP7 | WP7-agent | deferred |  | n | run_tb_build_dataset is a verbatim duplicate of run_data_build_syzygy (same banner,... [DEFER: duplicate command consolidation is user-facing, needs design] |
| S05-F28 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | tablebase validate/feasibility reject --max-games < 1. tests/test_wp7_wave3a.py |
| S05-F29 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | run_build_status globs .pyd/.so and shares _find_tests_executable with build/cmake/cpp. tests/test_wp7_wave3a.py |
| S05-F30 | low | WP7 | WP7-wave3a | fixed | 88ec353 | y | run_build_compat replaces bare assert statements with explicit error checks. tests/test_wp7_wave3a.py |
| S06-F07 | medium | WP7 | WP7-agent | fixed | ff2cbce | n | Dead SubprocessOutputBridge/_stream_reader duplicate removed from output_context.py (crash-recovery reconcile) |
| S06-F11 | low | WP7 | WP7-wave2b | fixed | 6a275d8 | y | Added resolve().parent == quarantine_dir.resolve() containment check in run_inspect_quarantine. tests/test_wp7_wave2b.py |
| S06-F12 | low | WP7 | WP7-wave2b | fixed | 6a275d8 | y | Validated --lines > 0 and replaced f.readlines() with collections.deque(f, maxlen=n). tests/test_wp7_wave2b.py |
| S06-F13 | low | WP7 | WP7-wave2b | fixed | 6a275d8 | y | Recorded group_aliases in CommandCatalog and resolved multi-segment alias prefixes in get_command. tests/test_wp7_wave2b.py |
| S06-F14 | low | WP7 | WP7-wave2b | fixed | 6a275d8 | y | Rejected unknown positional suite names in run_tests and added --check-terminal flag. tests/test_wp7_wave2b.py |
| S06-F15 | low | WP7 | WP7-wave2b | fixed | 6a275d8 | y | Added "--override-ini" to DENIED_PYTEST_ARGS in commands_test.py. tests/test_wp7_wave2b.py |
| S06-F16 | low | WP7 | WP7-agent | fixed | bfacdde | n | -v/--show-output no longer default True (real ON switches; -q/--capture stay off-switches); cpp mapping path kept — matches run_build_test's first probe |
| S06-F17 | low | WP7 | WP7-wave2b | fixed | 6a275d8 | y | Capped eval_history display to last 20 rows, guarded per-row float parsing, preserved summary_block. tests/test_wp7_wave2b.py |
| S06-F18 | low | WP7 | WP7-wave2b | fixed | 6a275d8 | y | Printed probed sf_path in status; used REPO_ROOT for disk_usage and fixed threshold comment in diagnose. tests/test_wp7_wave2b.py |
| S06-F19 | low | WP7 | WP7-wave2b | fixed | 6a275d8 | y | Replaced fabricated gpu_util/Directory/Autotuned strings with honest N/A/not found labels in ui.py. tests/test_wp7_wave2b.py |
| S06-F20 | low | WP7 | WP7-wave2b | deferred |  | n | [DEFER: requires CLI exit-code convention decision across cleanup/config/logs] |
| S06-F21 | low | WP7 | WP7-agent | deferred |  | n | ~15 near-identical wrapper functions repeat the same cmd_args = []; if getattr(args, "x", None) [DEFER: table-driven wrapper refactor (REPORT 3.2.3)] |
| S06-F22 | low | WP7 | WP7-agent | deferred |  | n | Token-building logic (_build_tokens vs ArgumentCombination.to_argv) is duplicated with... [DEFER: token-builder dedup refactor (REPORT 3.2.3)] |
| S06-F23 | low | WP7 | WP7-agent | deferred |  | n | The --no-<flag> negation derivation (f"--{flag_name[3:]}" if flag_name.startswith("no-")... [DEFER: negation-flag derivation refactor (REPORT 3.2.3)] |
| S06-F24 | low | WP7 | WP7-wave2b | fixed | 6a275d8 | y | Replaced rglob("*") in run_runs_list with depth-capped os.scandir skipping buffer/. tests/test_wp7_wave2b.py |
| S06-F25 | low | WP7 | WP7-wave2b | fixed | 6a275d8 | y | Dropped restrictive choices=["cuda","cpu"] on uci --device to match search/resolve_device. tests/test_wp7_wave2b.py |
| S06-F26 | low | WP7 | WP7-agent | fixed | bfacdde | n | Dead on_broken_pipe hook assignments + _raise_broken_pipe closure deleted from output_context.py (zero readers repo-wide) |
| S06-F27 | low | WP7 | WP7-agent | fixed | bfacdde | n | _stream_reader's two unreachable post-read EOF guards deleted; stop_event call-site threading kept |
| S06-F28 | low | WP7 | WP7-wave2b | fixed | 6a275d8 | y | Added force=False guard to duplicate_preset and import_preset to prevent silent overwrites. tests/test_wp7_wave2b.py |
| S06-F29 | low | WP7 | WP7-wave2b | fixed | 6a275d8 | y | Cached enumerated+filtered combinations per (command, filter_query, include_invalid) in CombinationEngine. tests/test_wp7_wave2b.py |
| S06-F30 | low | WP7 | WP7-wave3a | fixed | 549b5a4 | y | Public format_bytes + QuarantineManager.format_bytes exposed in python/common/quarantine.py (CLI duplicate import already removed in 6a275d8). tests/test_wp7_wave3a.py |
| S07-F03 | low | WP7 | WP7-wave2c | fixed | 5629fcc | y | _load_human_cache() GPU branch clears _human_cache_masks = None alongside planes/moves/outcomes. tests/test_wp7_wave2c.py |
| S07-F04 | low | WP7 | WP7-wave2c | fixed | 5629fcc | y | ReplayBuffer.close() clears _human_gpu_masks and _human_cache_masks. tests/test_wp7_wave2c.py |
| S07-F05 | low | WP7 | WP7-wave2c | fixed | 5629fcc | y | _load_tactical_positions_from_csv_with_offset tracks data rows consumed and updates _tactical_csv_offset accurately. tests/test_wp7_wave2c.py |
| S07-F06 | low | WP7 | WP7-wave2c | fixed | 5629fcc | y | Sidecar _assemble_masks/_assemble_extras inside add_positions validation block; _assemble_extras wraps float32 conversion as ReplayRecordValidationError. tests/test_wp7_wave2c.py |
| S07-F08 | low | WP7 | WP7-agent | fixed | 01e3442 | n | Comment corrected to full-pool permutation + prefix slice (ZC-120 stability rationale kept; Floyd claim removed) |
| S07-F09 | low | WP7 | WP7-agent | fixed | 01e3442 | n | Hardcoded 23,574-byte arithmetic comment replaced with pointer to estimate_sample_bytes (real figure 129,152 B at 30 planes + per-action int64) |
| S07-F10 | low | WP7 | WP7-wave2c | fixed | 5629fcc | y | VRAM clamps in enable_gpu_cache/_load_human_cache/_load_tactical_cache use max(1, max_safe_*) instead of 1000/500 floors. tests/test_wp7_wave2c.py |
| S07-F11 | low | WP7 | WP7-wave2c | fixed | 5629fcc | y | Documented uint64->int64 cast assumption (game_id < 2**63, sentinel 0) at all 3 cast sites |
| S07-F12 | low | WP7 | WP7-agent | deferred |  | n | pack_legal_mask() has zero prod callers [KEPT: referenced by tests/test_buffer_record_v3.py — rail: test-referenced = keep] |
| S07-F13 | low | WP7 | WP7-agent | deferred |  | n | Two different bit-packing conventions coexist for the same conceptual artifact [DEFER: on-disk packing-format unification, needs design decision] |
| S07-F14 | low | WP7 | WP7-agent | fixed | 01e3442 | n | Write-only saved_tactical_pool_size mirror deleted; tactical_pool_size meta restore kept |
| S07-F15 | low | WP7 | WP7-agent | fixed | 01e3442 | n | _open_sidecar's never-honored recreate parameter removed (call-site args dropped; ctor create_new threading kept) |
| S07-F16 | low | WP7 | WP7-agent | fixed | 01e3442 | n | Unused coverage unpack renamed _coverage in cache_uniform branch |
| S07-F17 | low | WP7 | WP7-wave2c | fixed | 5629fcc | y | _save_meta_locked/_save_meta return bool; write_shard_checksums raises BufferIntegrityError and close() logs durability warning on False. tests/test_wp7_wave2c.py |
| S07-F18 | low | WP7 | WP7-agent | deferred |  | n | sample_batch (numpy, test-only) and sample_batch_tensors (production) duplicate ~200 lines... [DEFER: sample_batch/sample_batch_tensors merge refactor] |
| S07-F19 | low | WP7 | WP7-wave2c | fixed | 5629fcc | y | compute_shard_checksums raises RuntimeError on in_memory=True and supports include_sidecars=True for masks/extras (default False preserves test_replay_buffer_remediation contract). tests/test_wp7_wave2c.py |
| S07-F20 | low | WP7 | WP7-wave2c | fixed | 5629fcc | y | ReplayBuffer.add_positions stages GPU tensors outside self._lock; only ring-ordered copy runs under lock. tests/test_wp7_wave2c.py |
| S07-F21 | low | WP7 | WP7-wave2c | fixed | 5629fcc | y | Updated GpuResidentReplayCache comment from "four tensors" to "all cache tensors" |
| S08-F05 | low | WP7 | WP7-wave2c | fixed | a5e3b74 | y | Added reuse_tree: bool = True param to SelfPlayGame.__init__ threaded into both MCTSConfig copies and _advance_trees. tests/test_wp7_wave2c.py |
| S08-F07 | low | WP7 | WP7-agent | fixed | 84c8efe | n | Unused PacingRegulator import removed from run_phase4_rl.py; class kept (tests/test_wp_m07_remediation.py pins it) |
| S08-F08 | low | WP7 | WP7-wave2c | deferred |  | n | TablebaseAdjudicator.probe_optimal_move [DEFER: test-referenced by tests/test_audit_wp_h05.py:118 owned by Wave 2A — rail: test-referenced = keep] |
| S08-F09 | low | WP7 | WP7-wave2c | fixed | a5e3b74 | y | WorkerSlotAllocator validates num_workers > 0 and capacity > 0 and documents remainder slots. tests/test_wp7_wave2c.py |
| S08-F10 | low | WP7 | WP7-wave2c | fixed | a5e3b74 | y | Updated metrics.py module and compute_metrics docstrings from 12 to 14 metrics (including target_entropy) |
| S08-F11 | low | WP7 | WP7-wave2c | fixed | a5e3b74 | y | _init_csv_locked uses csv.reader/csv.writer with CSV_LINE_END and inserts 0.0 for all short rows. tests/test_wp7_wave2c.py |
| S08-F12 | low | WP7 | WP7-wave2c | fixed | a5e3b74 | y | InferenceServer.current_fill_rate reads _window_batches/_window_evaluations non-destructively under _window_lock. tests/test_wp7_wave2c.py |
| S08-F13 | low | WP7 | WP7-wave2c | fixed | a5e3b74 | y | Documented that DirectInferenceClient.evaluate_leaves ignores timeout (synchronous in-process parity) |
| S08-F14 | low | WP7 | WP7-wave2c | fixed | a5e3b74 | y | Corrected _telemetry_lock comment in tb_adjudicate.py to match fast-filter vs _probe_lock vs get_stats locking |
| S08-F15 | low | WP7 | WP7-wave2c | fixed | a5e3b74 | y | Updated worker.py module docstring resignation threshold to -0.95 (RESIGN_THRESHOLD) |
| S08-F16 | low | WP7 | WP7-wave2c | fixed | a5e3b74 | y | Fixed GameSummary.moves, WorkerBatchAggregator.pending (4-tuple), and evaluate_game_state return annotations |
| S08-F17 | low | WP7 | WP7-wave2c | fixed | a5e3b74 | y | Clamped dispatcher_loop idle wait to max(self.max_wait_sec, 0.0005) to avoid 100% CPU spin at max_wait_ms=0 |
| S08-F18 | low | WP7 | WP7-wave2c | fixed | a5e3b74 | y | _resolve_tablebase_path checks CWD then REPO_ROOT uniformly for both files and directories. tests/test_wp7_wave2c.py |
| S08-F19 | low | WP7 | WP7-wave2c | fixed | a5e3b74 | y | TablebaseAdjudicator.get_instance reopens tablebase when singleton was closed and documents process-wide path. tests/test_wp7_wave2c.py |
| S08-F20 | low | WP7 | WP7-wave2c | fixed | a5e3b74 | y | Extracted cached accepts_return_moves_left in ipc.py (used by client/inference_server/worker) and _deliver_batch_results in WorkerBatchAggregator. tests/test_wp7_wave2c.py |
| S08-F21 | low | WP7 | WP7-agent | fixed | 01e3442 | n | Dead writer-is-None guards dropped (writer unconditionally constructed; add_scalar still exception-guarded) |
| S08-F22 | low | WP7 | WP7-wave2c | fixed | a5e3b74 | y | SelfPlayWorker._game_runner_loop applies capped exponential backoff on consecutive TimeoutError/InferenceError. tests/test_wp7_wave2c.py |
| S09-F04 | low | WP7 | WP7-wave2b | fixed | 5a32fc6 | y | Hoisted len(train_loader) == 0 guard to cover GpuResidentDataLoader as well as disk-backed loader. tests/test_wp7_wave2b.py |
| S09-F05 | low | WP7 | WP7-wave2b | fixed | 5a32fc6 | y | Aligned train_supervised main() --workers default with 0 if sys.platform == "win32" else 2. tests/test_wp7_wave2b.py |
| S09-F06 | low | WP7 | WP7-wave2b | fixed | 5a32fc6 | y | Logged explicit warning when tactics_ratio is requested without outcomes.bin/plies.bin markers. tests/test_wp7_wave2b.py |
| S09-F07 | low | WP7 | WP7-wave2b | fixed | 5a32fc6 | y | Applied batch legal_mask to evaluate() policy logits before CE, top-k, and entropy. tests/test_wp7_wave2b.py |
| S09-F08 | low | WP7 | WP7-wave2b | fixed | 5a32fc6 | y | Included mlh_weight * mlh_loss in unscaled_total and updated train_supervised docstring. tests/test_wp7_wave2b.py |
| S09-F09 | low | WP7 | WP7-wave2b | fixed | 5a32fc6 | y | Empty-target skip in RLTrainer sets skipped_batch/skip_reason="empty targets" and drops skipped_nonfinite. tests/test_wp7_wave2b.py |
| S09-F10 | low | WP7 | WP7-agent | fixed | 9fed48c | n | Removed unreachable `if content_class == "unknown"` branch in classify_optimizer_state; moved ZC-151 comment to saw_any_keys fallback |
| S09-F11 | low | WP7 | WP7-wave2b | fixed | 5a32fc6 | y | Entropy path in RLTrainer falls back to _legal_move_mask(full_visits) when legal_mask batch dim mismatches. tests/test_wp7_wave2b.py |
| S09-F12 | low | WP7 | WP7-wave2b | fixed | 5a32fc6 | y | _current_entropy_bonus uses scheduler.total_steps when present (matching adopted resume geometry). tests/test_wp7_wave2b.py |
| S09-F13 | low | WP7 | WP7-agent | fixed | 9fed48c | n | Removed unused `accum_target` parameter from _step_window and both call sites |
| S09-F14 | low | WP7 | WP7-agent | fixed | 9fed48c | n | Removed unused `train_dir`/`val_dir` parameters from _build_run_metadata and its call site |
| S09-F15 | low | WP7 | WP7-agent | fixed | 5e84e79 | n | Routed supervised scheduler restore through WarmupCosineScheduler.load_state_dict(override_geometry=False), hoisted schema imports, simplified prune_checkpoints import |
| S09-F16 | low | WP7 | WP7-agent | deferred |  | n | The two trainers duplicate parallel machinery with silently divergent semantics [DEFER: trainer parallel-machinery dedup refactor] |
| S09-F17 | low | WP7 | WP7-agent | fixed | 5e84e79 | n | Removed **kwargs and manual kwargs guard from train_supervised() so unknown kwargs raise TypeError natively |
| S09-F18 | low | WP7 | WP7-wave2b | fixed | 5a32fc6 | y | Accumulated v_total on-tensor across micro-batches (1 .item() sync/window) and deduplicated legal_counts .item(). tests/test_wp7_wave2b.py |
| S10-F05 | low | WP7 | WP7-wave2b | fixed | 7be4c45 | y | Cached load_benchmark_quarantine_ids by (path, mtime_ns) and added offset param to load_puzzle_items. tests/test_wp7_wave2b.py |
| S10-F06 | low | WP7 | WP7-wave2b | fixed | 7be4c45 | y | Precomputed legal_mask at mining time and merged legality+masking in train_on_mistakes. tests/test_wp7_wave2b.py |
| S10-F07 | low | WP7 | WP7-agent | deferred |  | n | Internal duplication in MistakeLearner [DEFER: MistakeLearner internal dedup refactor] |
| S10-F08 | low | WP7 | WP7-agent | deferred |  | n | The WDL value-supervision path advertised in docs does not exist [DEFER: advertised-but-absent WDL path: implement vs unadvertise, needs design] |
| S10-F09 | low | WP7 | WP7-agent | fixed | a5ee966 | n | Removed dead `"REPO_ROOT" in globals()` guards and cwd-relative search_dirs in learn_from_mistakes.py |
| S10-F10 | low | WP7 | WP7-agent | fixed | a5ee966 | n | OpeningCorpus._record_source_manifest now delegates to opening_run_manifest._record_source_manifest (single impl) |
| S10-F11 | low | WP7 | WP7-agent | deferred |  | n | The multi-ply expansion feature ships dark and has a latent off-by-N bug when enabled [DEFER: dormant multi-ply expansion: enable vs remove, needs design] |
| S10-F12 | low | WP7 | WP7-wave2b | fixed | 7be4c45 | y | Added upper_exclusive=True for non-final curriculum tiers in ensure_puzzle_dataset. tests/test_wp7_wave2b.py |
| S10-F13 | low | WP7 | WP7-wave2b | fixed | 7be4c45 | y | Handled network errors in ensure_puzzle_dataset/run_curriculum and wrote CSV atomically via .csv.tmp + os.replace. tests/test_wp7_wave2b.py |
| S10-F14 | low | WP7 | WP7-agent | fixed | a5ee966 | n | Guarded greedy best_action against -1 sentinel in train_connect4.py (falls back to py_rng.choice(legal)) |
| S10-F15 | low | WP7 | WP7-wave2b | fixed | 7be4c45 | y | Switched Connect4 self-play from per-node predict_single to mcts.search_batched. tests/test_wp7_wave2b.py |
| S10-F16 | low | WP7 | WP7-wave2b | fixed | 7be4c45 | y | Replaced hand-rolled WinLibs/build_dir bootstrap in train_connect4.py with central import python. tests/test_wp7_wave2b.py |
| S10-F17 | low | WP7 | WP7-agent | fixed | a5ee966 | n | Updated train_opening_policy.py docstring invariant to reflect ZC-210 in-place resume overwrite rule |
| S10-F18 | low | WP7 | WP7-agent | fixed | a5ee966 | n | Logged per-file quarantine count and dropped nonexistent DailyDate column from fallback puzzle header |
| S11-F06 | low | WP7 | WP7-wave2c | fixed | ffa6564 | y | Moved <200 MB disk-space check outside try/except in build_binary_dataset so low disk fails the build. tests/test_wp7_wave2c.py |
| S11-F07 | low | WP7 | WP7-wave2c | fixed | ffa6564 | y | _check_pair_integrity compares full target sets across duplicate-state groups. tests/test_wp7_wave2c.py |
| S11-F08 | low | WP7 | WP7-wave2c | fixed | ffa6564 | y | validate_split emits CheckStatus.NOT_APPLICABLE for outcome_domain and role_label_availability when role is unresolved. tests/test_wp7_wave2c.py |
| S11-F09 | low | WP7 | WP7-wave2c | fixed | ffa6564 | y | verify_receipt and require_validated_dataset guard metadata.json parsing and num_samples int conversion. tests/test_wp7_wave2c.py |
| S11-F11 | low | WP7 | WP7-wave2c | fixed | ffa6564 | y | Updated REQUIRED_ARRAYS comment and stat-checked game_ids.bin in GpuResidentDataLoader when present. tests/test_wp7_wave2c.py |
| S11-F12 | low | WP7 | WP7-agent | fixed | d876291 | n | Removed duplicate sample_weights init, local SCHEMA_VERSION import, packed_bytes recompute, unused data_dir param in classify_role, and dead recorded_path binding |
| S11-F13 | low | WP7 | WP7-agent | fixed | d876291 | n | Reworded stale schema-1/schema-2 terminology to datasets with/without masks.bin |
| S11-F14 | low | WP7 | WP7-wave2c | fixed | ffa6564 | y | SourceAwareCombinedDataset honors tactics_ds.is_tactical and GpuResidentDataLoader documents game_id/is_tactical parity. tests/test_wp7_wave2c.py |
| S11-F15 | low | WP7 | WP7-wave2c | fixed | ffa6564 | y | GpuResidentDataLoader logs warning when 0 < tactics_ratio < 1 on a single-source dataset. tests/test_wp7_wave2c.py |
| S11-F16 | low | WP7 | WP7-wave2c | fixed | ffa6564 | y | Mixed-tier _staging allocates per-batch tensors directly instead of allocating persistent _buf and cloning every batch |
| S11-F17 | low | WP7 | WP7-wave2c | fixed | ffa6564 | y | BinaryChessDataset passes exact=True for stm/value_targets/policy_targets/masks and includes syzygy outcome domain (<=4) in value_targets check. tests/test_wp7_wave2c.py |
| S12-F03 | low | WP7 | WP7-wave3a | fixed | 855408c | y | stockfish_eval.py module docstring updated to describe UCI_ShowWDL / centipawns_to_wdl / blend_targets. tests/test_wp7_wave3a.py |
| S12-F05 | low | WP7 | WP7-wave3a | fixed | 8990f0a | y | filter.py lets insufficient-disk-space OSError propagate while guarding shutil.disk_usage IO errors. tests/test_wp7_wave3a.py |
| S12-F07 | low | WP7 | WP7-wave3a | fixed | 8990f0a | y | download.check_size_limit rejects negative/unknown sizes unless allow_over_30gb=True. tests/test_wp7_wave3a.py |
| S12-F08 | low | WP7 | WP7-wave3a | fixed | 8990f0a | y | build_puzzle_dataset skips rows with missing rating column instead of bypassing rating band. tests/test_wp7_wave3a.py |
| S12-F10 | low | WP7 | WP7-wave3a | fixed | 855408c | y | Removed dead/no-op constructs in stockfish_eval, download, syzygy_dataset, build_puzzle_dataset, build_opening_dataset; wired make_stockfish_cache_key into stockfish_soundness (855408c, 8990f0a). tests/test_wp7_wave3a.py |
| S12-F11 | low | WP7 | WP7-wave3a | fixed | 855408c | y | StockfishEvaluator._readline joins _reader_thread briefly before concluding EOF. tests/test_wp7_wave3a.py |
| S12-F12 | low | WP7 | WP7-wave3a | fixed | 855408c | y | generate_value_targets_for_dataset validates stm.bin length >= num_samples. tests/test_wp7_wave3a.py |
| S12-F13 | low | WP7 | WP7-wave3a | fixed | 8990f0a | y | eval_certification.certified_subset returns [] when max_puzzles <= 0. tests/test_wp7_wave3a.py |
| S12-F14 | low | WP7 | WP7-wave3a | fixed | 8990f0a | y | syzygy_dataset._write_split emits unified kind/dtz_available/has_dtz/label_semantics for empty & non-empty splits. tests/test_wp7_wave3a.py |
| S12-F15 | low | WP7 | WP7-wave3a | fixed | 8990f0a | y | OpeningCorpus.update_qualification_status excludes synthetic catalog_* IDs from real-game frequency gate. tests/test_wp7_wave3a.py |
| S12-F16 | low | WP7 | WP7-wave3a | fixed | 8990f0a | y | build_tactics._collect_puzzle_records stops cleanly on mate/stalemate without incrementing illegal_opponent_move. tests/test_wp7_wave3a.py |
| S12-F17 | low | WP7 | WP7-wave3a | fixed | 8990f0a | y | build_tactics failure cleanup unlinks only *.bin.part, preserving prior *.bin files. tests/test_wp7_wave3a.py |
| S12-F19 | low | WP7 | WP7-wave3a | fixed | 8990f0a | y | OpeningBook.load sums line frequencies and returns deepcopies from bounded _BOOK_CACHE. tests/test_wp7_wave3a.py |
| S12-F20 | low | WP7 | WP7-wave3a | fixed | 8990f0a | y | OpeningCorpus.ingest_pgn aborts after 100 consecutive read errors and counts Elo-filtered games in records_filtered. tests/test_wp7_wave3a.py |
| S12-F21 | low | WP7 | WP7-wave3a | fixed | 8990f0a | y | build_opening_dataset keeps <=1-group corpora wholly in train with warning to prevent group leakage. tests/test_wp7_wave3a.py |
| S12-F22 | low | WP7 | WP7-wave3a | fixed | 8990f0a | y | build_opening_dataset parameter renamed from include_all_qualified to qualified_only. tests/test_wp7_wave3a.py |
| S12-F23 | low | WP7 | WP7-wave3a | fixed | 8990f0a | y | filter.run_filter guards log_interval > 0 before modulo check. tests/test_wp7_wave3a.py |
| S13-F04 | low | WP7 | WP7-agent | todo |  | n | _ponder_move drops a legitimate ponder move whenever the runner-up root action index is 0 |
| S13-F06 | low | WP7 | WP7-agent | todo |  | n | Alternative-mate credit (ZC-150) is applied inconsistently between the two evaluators on... |
| S13-F07 | low | WP7 | WP7-agent | todo |  | n | evaluate_mcts silently continues on malformed FEN rows but still counts them in the... |
| S13-F08 | low | WP7 | WP7-agent | fixed | b0cb091 | n | Removed unused module-level global `move_overhead` in time_management.py |
| S13-F09 | low | WP7 | WP7-agent | fixed | b0cb091 | n | Removed unreachable `"fifty_move_countdown"` token from MatchRunner._finish is_adjudicated tuple |
| S13-F10 | low | WP7 | WP7-agent | todo |  | n | The paired-stats cap predicate (res == "1/2-1/2" and g.get("outcome_class") != "capped") is... |
| S13-F13 | low | WP7 | WP7-agent | todo |  | n | The parameter/variable named deadline_ms actually carries an absolute monotonic timestamp... |
| S13-F14 | low | WP7 | WP7-agent | todo |  | n | load_puzzles parses rating = int(row[3]) unguarded — one malformed rating cell aborts the... |
| S13-F15 | low | WP7 | WP7-agent | todo |  | n | get_baselines_file_path() has a write side effect (path.parent.mkdir(parents=True,... |
| S13-F16 | low | WP7 | WP7-agent | deferred |  | n | stats.elo_ci(w, d, l, z=1.959963984540054, confidence=None) uses an isclose heuristic to... [DEFER: statistical heuristic (elo_ci) change, needs design decision] |
| S13-F17 | low | WP7 | WP7-agent | fixed | b0cb091 | n | Updated stats.py module docstring to reflect empirical-variance SPRT default and fixed 0.25 opt-in |
| S14-F02 | low | WP7 | WP7-agent | todo |  | n | The ZC-128 relabel changed CalibrationReport.cpu_infer_latencies_ms from key 1 to the... |
| S14-F03 | medium | WP7 | WP7-agent | deferred |  | n | AdaptiveBatchScheduler (87 lines [DEFER: unwired AdaptiveBatchScheduler: wire vs remove, needs design] |
| S14-F04 | low | WP7 | WP7-agent | todo |  | n | log_softmax_fp32 (the ZC-176 fp32-upcast helper) has no production caller; only... |
| S14-F05 | low | WP7 | WP7-agent | todo |  | n | HardwareInfo.is_16gb_ram_tier (the ZC-292 >= 14.5 GB tier predicate) is never used by... |
| S14-F06 | low | WP7 | WP7-agent | deferred |  | n | Linux hybrid-P/E fallbacks 2 and 3 in _detect_linux_core_efficiency appear unreachable on... [DEFER: unverified Linux sysfs fallback paths, needs verification] |
| S14-F07 | low | WP7 | WP7-wave3a | fixed | c22a597 | y | validate_warm_start reuses info.sha256 from inspect_checkpoint and removes duplicate sha256 check. tests/test_wp7_wave3a.py |
| S14-F08 | low | WP7 | WP7-wave3a | fixed | c22a597 | y | verify_checkpoint_identity docstring clarifies content-hash quarantine requires hash_file=True. tests/test_wp7_wave3a.py |
| S14-F11 | low | WP7 | WP7-agent | todo |  | n | Two robustness gaps in run_calibration |
| S14-F12 | low | WP7 | WP7-agent | todo |  | n | Stale/misleading comment and measurement semantics for gpu_peak_vram_mb |
| S14-F13 | low | WP7 | WP7-agent | todo |  | n | resolve_batch_size(..., device="cpu") in auto mode runs calibrate_and_create_profile() —... |
| S14-F14 | low | WP7 | WP7-agent | todo |  | n | Two rationale/UX gaps in recommend_configuration |
| S14-F15 | low | WP7 | WP7-wave3a | fixed | c22a597 | y | build_run_metadata and build_provenance use _detect_git_commit / commit_override without shadowing git_commit(). tests/test_wp7_wave3a.py |
| S14-F16 | low | WP7 | WP7-agent | todo |  | n | After a save/load round trip, HardwareProfile.gpu_infer_latencies_ms returns **string**... |
| S15-F02 | low | WP7 | WP7-agent | fixed | b0cb091 | n | Removed unused cleanup.PROTECTED_CHECKPOINTS, updated artifacts.PROTECTED_ARTIFACT_NAMES comment, and added curriculum_final_latest.pt |
| S15-F06 | low | WP7 | WP7-wave3a | fixed | 549b5a4 | y | execute_quarantine checks dest.is_relative_to(archive_dir.resolve()) and skips traversal. tests/test_wp7_wave3a.py |
| S15-F07 | low | WP7 | WP7-wave3a | fixed | 549b5a4 | y | TOCTOU stat() calls guarded with _safe_mtime / try-except OSError in quarantine, artifacts, cleanup. tests/test_wp7_wave3a.py |
| S15-F08 | low | WP7 | WP7-agent | fixed | b0cb091 | n | Initialized `removed = 0` in sweep_stale_lock_files so failed unlink does not misreport removal |
| S15-F09 | low | WP7 | WP7-wave3a | fixed | 549b5a4 | y | is_checkpoint_disqualified caches QuarantineManager per (root, mtimes) and uses O(1) 16-char prefix index. tests/test_wp7_wave3a.py |
| S15-F10 | low | WP7 | WP7-wave3a | fixed | 549b5a4 | y | is_production_artifact resolves via resolve_artifact_path(path).resolve() instead of CWD. tests/test_wp7_wave3a.py |
| S15-F12 | low | WP7 | WP7-wave3a | fixed | 549b5a4 | y | format_progress_line and ProgressReporter accept resign_enabled flag. tests/test_wp7_wave3a.py |
| S15-F13 | low | WP7 | WP7-wave3a | fixed | 549b5a4 | y | dataset_contract.bytes_per_sample() derives from and asserts against constants.BYTES_PER_SAMPLE. tests/test_wp7_wave3a.py |
| S15-F14 | low | WP7 | WP7-agent | todo |  | n | sys.meta_path = [f for f in sys.meta_path if "Editable" not in getattr(f, "__name__", "")]... |
| S15-F15 | low | WP7 | WP7-wave3a | fixed | 549b5a4 | y | is_file_locked_or_in_use falls back to read-only probe on PermissionError and logs at info. tests/test_wp7_wave3a.py |
| S15-F16 | low | WP7 | WP7-agent | todo |  | n | _load_native_impl publishes the loaded C extension as sys.modules["chessrl_cpp"] **while... |
| S16-F06 | low | WP7 | WP7-agent | todo |  | n | The "draw rate > 70%" safety trigger evaluates the cumulative mean over all games ever... |
| S16-F09 | low | WP7 | WP7-agent | fixed | 84c8efe | n | Removed dead import signal, 2x inner import shutil in bootstrap, dead locals policy_entropy/rss_mb/free_ram_gb/batch_avg/lag_min + unused query_process_memory import; counters already wired by other WPs; promotion_min_margin kept (test sets attribute) |
| S16-F10 | low | WP7 | WP7-agent | deferred |  | n | The _warm_start_info property ("backward-compatibility alias", added by audit F-12) has no... [KEPT: asserted by tests/test_performance_hardware_remediation.py — rail: test-referenced = keep] |
| S16-F11 | low | WP7 | WP7-agent | fixed | 187e323 | n | Removed duplicate match log, duplicate match_games_csv_path and allow_unverified_warm_start assignments, and updated stale module docstring |
| S16-F12 | low | WP7 | WP7-agent | fixed | 187e323 | n | Unified startup banner and run() min_fill via _effective_min_fill() helper |
| S16-F14 | low | WP7 | WP7-agent | fixed | 187e323 | n | _run_promotion_sprt bootstrap now uses _atomic_copy_artifact instead of bare shutil.copyfile |
| S16-F16 | low | WP7 | WP7-agent | todo |  | n | Locking inconsistency around eval ledgers |
| S17-F08 | low | WP7 | WP7-agent | todo |  | n | The module docstring describes a 5-change session (flush-s0/s1/s2, time-05, time-30) and... |
| S17-F09 | low | WP7 | WP7-agent | todo |  | n | Docstring says the protocol is "concurrency=6 .. |
| S17-F10 | low | WP7 | WP7-agent | todo |  | n | The parameter table flags human_data_dir as "user" whenever it differs from... |
| S17-F11 | low | WP7 | WP7-agent | todo |  | n | Docstring promises "3m warm-up (180s) + 6m counted (360s) = 540s max" but the... |
| S17-F12 | low | WP7 | WP7-agent | todo |  | n | Docstring says concurrency C=[1,2,4,6,8,12,16,24,32] under delays [0.5, 1.0, 2.0, 3.0] ms,... |
| S17-F13 | low | WP7 | WP7-agent | todo |  | n | Docstring item 3 says "Simulations completed in 0.5s and 1.0s" but the equal-time benchmark... |
| S17-F14 | low | WP7 | WP7-agent | todo |  | n | If no game finishes within the 240 s wait, lengths is empty |
| S17-F15 | low | WP7 | WP7-agent | todo |  | n | Reported lag is "age at experiment end" (final_version - gen_v, t_end - t_created) for all... |
| S17-F16 | low | WP7 | WP7-agent | todo |  | n | "TOP 3 BOTTLENECKS IDENTIFIED" prints three hardcoded static strings regardless of... |
| S17-F17 | low | WP7 | WP7-agent | todo |  | n | The time-budget breakdown mixes windows |
| S17-F18 | low | WP7 | WP7-agent | todo |  | n | Both scripts sample GPU utilization every ~1 s, but query_gpu_metrics() caches results for... |
| S17-F19 | low | WP7 | WP7-agent | todo |  | n | Queue-wait is inconsistent with the throughput window |
| S17-F20 | low | WP7 | WP7-agent | todo |  | n | ThreadAwareProfiler._profile_func handles only call/c_call/return/c_return |
| S17-F21 | low | WP7 | WP7-agent | todo |  | n | cProfile, pstats, and io are imported but never used (the script ships a hand-rolled... |
| S17-F22 | low | WP7 | WP7-agent | todo |  | n | Dead/dormant code |
| S17-F23 | low | WP7 | WP7-agent | todo |  | n | Two deviations from the documented SPSA contract |
| S17-F24 | low | WP7 | WP7-agent | todo |  | n | _command_objective parses completed.stdout.strip().splitlines()[-1] without checking for... |
| S17-F25 | low | WP7 | WP7-agent | todo |  | n | Unguarded divisions on user-tunable paths |
| S17-F26 | low | WP7 | WP7-agent | todo |  | n | The CSV file opened for counting counted-rows is never closed (open(rundir /... |
| S17-F27 | low | WP7 | WP7-agent | todo |  | n | Inconsistent working-directory assumptions |
| S17-F28 | low | WP7 | WP7-agent | todo |  | n | from scripts.run_phase4_rl import pacing_target_step imports a trivial pure function... |
| S17-F29 | low | WP7 | WP7-agent | todo |  | n | Cleanup gaps on the failure path |
| S17-F30 | low | WP7 | WP7-agent | todo |  | n | Throughput accounting includes requests that never completed |
| S17-F31 | low | WP7 | WP7-agent | todo |  | n | None of the aggregation/percentile/CV/keep-rule math or the SPSA update has unit tests;... |
| S18-F05 | low | WP7 | WP7-agent | todo |  | n | When zero scorable games exist (e.g |
| S18-F07 | low | WP7 | WP7-agent | todo |  | n | The theme-diversity cap only applies to single-theme puzzles |
| S18-F09 | low | WP7 | WP7-agent | todo |  | n | Both Lichess-DB downloads call urllib.request.urlopen(req) with no timeout, so a stalled... |
| S18-F10 | low | WP7 | WP7-agent | todo |  | n | --keep ("Keep tmp artifacts") is parsed and threaded into check_op(op, keep=args.keep), but... |
| S18-F12 | low | WP7 | WP7-agent | todo |  | n | The module docstring lists 7 verification areas but the script performs 8; step labels are... |
| S18-F15 | low | WP7 | WP7-agent | todo |  | n | The default checkpoint path models/checkpoints_scaled/best_model.pt is hardcoded in at... |
| S18-F17 | low | WP7 | WP7-agent | todo |  | n | harness_positions_list/harness_summaries_list are created and their len() reported as... |
| S18-F18 | low | WP7 | WP7-agent | todo |  | n | audit_dataset divides by total_games in five places without a guard; an empty JSONL (or... |
| S18-F19 | low | WP7 | WP7-agent | todo |  | n | get_expected_checksums() is never called by the script (main uses load_manifest directly);... |
| S18-F20 | low | WP7 | WP7-agent | todo |  | n | Per batch, the PGN is appended before the state file is atomically replaced |
| S18-F21 | low | WP7 | WP7-agent | todo |  | n | run_sprt._make_eval_fn executes import numpy as np inside the eval closure — once per MCTS... |
| S18-F22 | low | WP7 | WP7-agent | todo |  | n | The reported gate metric pct_legal_top1 ("100% legal moves verification") is vacuous by... |
| S18-F24 | low | WP7 | WP7-agent | todo |  | n | The Connect4-vs-random evaluation seeds nothing |
| S18-F25 | low | WP7 | WP7-agent | todo |  | n | The "Windows MinGW runtime DLL directory" bootstrap block (LOCALAPPDATA WinGet path +... |
| S18-F26 | low | WP7 | WP7-agent | todo |  | n | The final sync step copies the freshly built book to the canonical default locations... |
| S18-F27 | low | WP7 | WP7-agent | todo |  | n | The staged-extension filter is p.suffix in {".pyd", ".so", ".dylib"} or... |
| S18-F28 | low | WP7 | WP7-agent | todo |  | n | _source_hashes walks the ENTIRE repository with repo_root.rglob("*") and filters parts[0]... |
| S18-F29 | low | WP7 | WP7-agent | todo |  | n | stockfish_version spawns Stockfish with Popen(...) + communicate(timeout=30) |
| S19-F06 | low | WP7 | WP7-agent | fixed | f456608 | n | Added differential all-fast-search batch check (policy_loss == 0.0, wdl_loss > 0.0) in tests/test_rl_trainer.py |
| S19-F08 | low | WP7 | WP7-agent | fixed | f456608 | n | Pinned full_search_prob=1.0 and 0.0 endpoints in test_playout_cap_randomization (tests/test_worker.py) |
| S19-F09 | low | WP7 | WP7-agent | fixed | f456608 | n | Replaced x == x with math.isfinite(x) in tests/test_rl_correctness_remediation_20261101.py and tests/test_rl_training_path_integration.py |
| S19-F10 | low | WP7 | WP7-agent | fixed | f456608 | n | Replaced source-string checks in test_rl27_eval_row_records_the_match_seed and test_slq18_tactics_ratio_default_shared with behavioral tests |
| S19-F11 | low | WP7 | WP7-agent | fixed | f456608 | n | Changed ChessNet(2, 32) to ChessNet(num_blocks=2, num_filters=32) in tests/test_rl_entrypoint_remediation.py |
| S19-F12 | low | WP7 | WP7-agent | fixed | f456608 | n | Removed misleading control comment above capacity check in tests/test_rl_correctness_remediation_20261101.py |
| S19-F13 | low | WP7 | WP7-agent | fixed | f456608 | n | Corrected slot==game_id comment and removed stray sentinel comment in tests/test_replay_buffer_remediation.py |
| S19-F14 | low | WP7 | WP7-agent | fixed | f456608 | n | Replaced fixed sleeps with threading.Event/is_alive checks and named worker_id*1_000_000+1 in test_worker.py, test_inference_server.py, test_selfplay_replay_remediation.py |
| S19-F15 | low | WP7 | WP7-agent | fixed | f456608 | n | Removed unused imports across test_phase4_triggers.py, test_worker_adjudication.py, test_replay_buffer_remediation.py, test_worker.py, test_worker_hooks.py |
| S19-F16 | low | WP7 | WP7-agent | fixed | f456608 | n | Replaced __import__("torch").long walrus with top-level import torch and .to(torch.long) in tests/test_replay_buffer_remediation.py |
| S19-F17 | low | WP7 | WP7-agent | fixed | f456608 | n | Tightened pytest.raises(Exception) to pytest.raises(WeightPushError) in tests/test_rl_correctness_remediation_20261101.py |
| S19-F18 | low | WP7 | WP7-agent | fixed | f456608 | n | Seeded np.random.default_rng in fixture factories across test_rl_trainer.py, test_buffer_restore_contract.py, test_rl_resume_and_pacing.py, test_rl_correctness_remediation_20261101.py |
| S20-F07 | low | WP7 | WP7-agent | fixed | 84c8efe | n | Dead uniform_eval_from_planes + unused numpy import deleted from tests/test_repetition_plane_parity.py (zero refs; file outside test-agent ownership) |
| S20-F08 | low | WP7 | WP7-agent | fixed | fabbba4 | n | Renamed _plane18/test_plane18_* to _repetition_plane/test_repetition_plane_* and updated docstring/assertion message to plane 30 in tests/test_repetition_play_path.py |
| S20-F09 | low | WP7 | WP7-agent | fixed | fabbba4 | n | Guarded MCTS.search_batched attr-removal check in tests/test_search_mode.py when orig is None |
| S20-F10 | low | WP7 | WP7-agent | fixed | fabbba4 | n | Caught TimeoutExpired/BrokenPipeError with proc.kill()+communicate() and removed dead stdout_lines/stderr_lines in tests/test_uci_protocol.py |
| S20-F11 | low | WP7 | WP7-agent | fixed | fabbba4 | n | Updated test_model_less_engine_reports_honest_depth docstring to match real tree depth (>= 1) assertion in tests/test_uci.py |
| S20-F12 | low | WP7 | WP7-agent | fixed | fabbba4 | n | Clarified nn_cache_cap == 0 sentinel comment in tests/test_search_quality_remediation.py |
| S20-F13 | low | WP7 | WP7-agent | fixed | fabbba4 | n | Tightened pytest.raises(Exception) to pytest.raises(RuntimeError, match="batch_evaluator must return") in tests/test_batched_evaluator_contract.py |
| S20-F14 | low | WP7 | WP7-agent | fixed | fabbba4 | n | Tightened mate note assertion to note.startswith("mate: unsupported by MCTS") in tests/test_uci_adoption.py |
| S21-F05 | low | WP7 | WP7-agent | fixed | ce1b23c | n | Deleted unused _run_supervised_cli helper in tests/test_checkpoint_schema_and_modes.py |
| S21-F06 | low | WP7 | WP7-agent | fixed | ce1b23c | n | Renamed test_play_fifty_move_countdown_is_a_genuine_draw to test_play_fifty_move_countdown_is_inconclusive_not_a_genuine_draw in tests/test_sprt_cap_semantics.py |
| S21-F07 | low | WP7 | WP7-agent | fixed | ce1b23c | n | Pinned train/val split assignment via hash_game_id and asserted removed == 4 in tests/test_dataset.py |
| S21-F08 | low | WP7 | WP7-agent | fixed | ce1b23c | n | Renamed test_four_tier_precedence_resolution to test_preset_config_default_precedence_resolution and updated docstring to 5-tier in tests/test_cli_universal.py |
| S21-F09 | low | WP7 | WP7-agent | fixed | ce1b23c | n | Updated stale plane 18 references to plane 30 / rep_plane in tests/test_cli_eval_path_history.py |
| S21-F10 | low | WP7 | WP7-agent | fixed | ce1b23c | n | Seeded tmp_path build/cpp and build/cmake/cpp dirs with monkeypatched REPO_ROOT so S3-04 ordering assertion runs unconditionally in tests/test_config_precedence_remediation_20261103.py |
| S21-F11 | low | WP7 | WP7-agent | fixed | ce1b23c | n | Deleted stray unused verify_eval_certification call in tests/test_data_integrity.py |
| S21-F12 | low | WP7 | WP7-agent | fixed | ce1b23c | n | Reworded comment and asserted weights moved off fixture (.cpu()) after training step in tests/test_checkpoint_legacy_ledger_20261103.py |
| S21-F13 | low | WP7 | WP7-agent | fixed | ce1b23c | n | Removed unused imports across 13 S21 test files |
| S21-F14 | low | WP7 | WP7-agent | fixed | ce1b23c | n | Rooted paths on REPO_ROOT, dropped ../chess-rl fallback, and replaced silent return with pytest.skip in tests/test_dataset_training.py |
| S21-F15 | low | WP7 | WP7-agent | fixed | ce1b23c | n | Widened timing slacks in test_hardware.py (5s) and test_tb_adjudicate.py (5%), and used threading.Event completion signal in test_match_runner.py |
| S21-F16 | low | WP7 | WP7-agent | fixed | ce1b23c | n | Asserted decided <= 2 and capped_games == 2 - decided in test_match_runner_single_pair (tests/test_match_runner.py) |
| S21-F17 | low | WP7 | WP7-agent | fixed | ce1b23c | n | Replaced inspect.getsource substring checks with behavioral StockfishEvaluator factory stub in tests/test_stockfish_eval.py |
| S21-F18 | low | WP7 | WP7-agent | fixed | ce1b23c | n | Sent "uci\nquit\n" and asserted returncode == 0 and "uciok" in stdout for UCI wrapper leg in tests/test_cli_clean_standardization.py |
| S22-F30 | low | WP7 | WP7-agent | fixed | 3edff58 | n | Removed unused imports across 10 WP test files and unused swept local in test_wp_h13_remediation.py |
| S22-F31 | low | WP7 | WP7-agent | fixed | 3edff58 | n | Consolidated _make_game_summary into tests/_helpers.py:make_game_summary for l03/l06; zc198/zc200 already separated by WP6 |
| S22-F32 | low | WP7 | WP7-agent | fixed | 3edff58 | n | Snapshot and restore random/numpy/torch RNG states in try/finally in test_zc298 |
| S22-F33 | low | WP7 | WP7-agent | fixed | 3edff58 | n | Asserted pool not in _ACTIVE_POOLS and len(pool.shm_blocks) == 0 instead of global len(_ACTIVE_POOLS) == 0 |
| S22-F34 | low | WP7 | WP7-agent | fixed | 3edff58 | n | Seeded/restored RNG in zc076 with [0.80, 1.20] bound; switched zc079 to 2-block/32-filter ChessNet |
| S22-F35 | low | WP7 | WP7-agent | fixed | 3edff58 | n | Dropped private _init_done assert in h12 and KeyError-prone dict indexing in h13 test_zc119 |
| S22-F36 | low | WP7 | WP7-agent | fixed | 3edff58 | n | Deleted tautological test_assertion_fails_on_stray_file and test_assertion_fails_on_phantom_known_test in test_wp_m14_remediation.py |
| S22-F37 | low | WP7 | WP7-agent | fixed | 3edff58 | n | Anchored test_zc300 path to Path(__file__).resolve().parent in test_wp_l06_remediation.py |
| S22-F38 | low | WP7 | WP7-agent | fixed | 3edff58 | n | Tightened test_zc267 to "underlying::NO_SQ = 64" and test_zc303 to "PyTorch 2.1+" in test_wp_l01_remediation.py |
| S23-F08 | low | WP7 | WP7-agent | fixed | 5ff9e62 | n | Seeded and restored torch RNG in test_sanity_supervised.py and relaxed top1_acc >= 99.0 |
| S23-F09 | low | WP7 | WP7-agent | fixed | 5ff9e62 | n | Removed unused imports in test_board, test_perft, test_metrics, test_filter, test_progress (test_audit_wp_h14 already uses train_supervised) |
| S23-F10 | low | WP7 | WP7-agent | fixed | 5ff9e62 | n | Removed dead _python_next_draw helper in test_restoration_exactness.py |
| S23-F11 | low | WP7 | WP7-agent | fixed | 5ff9e62 | n | Replaced stale "phase1" assertion in test_import.py with exact pyproject.toml version comparison |
| S23-F12 | low | WP7 | WP7-agent | fixed | 5ff9e62 | n | Skipped test_the_known_root_tests_are_still_documented when KNOWN_ROOT_TESTS is empty |
| S23-F13 | low | WP7 | WP7-agent | fixed | 5ff9e62 | n | Removed untested "priority" claim from test_cuda_streams.py docstring and comment |
| S23-F14 | low | WP7 | WP7-agent | fixed | 5ff9e62 | n | Asserted len(executed) == 100 and "background_worker" in report without vacuous or-clause in test_audit_wp_h16_harness.py |
| S23-F15 | low | WP7 | WP7-agent | fixed | 5ff9e62 | n | Switched test_compat_shim.py sys.modules cleanup to monkeypatch.delitem |
| S23-F16 | low | WP7 | WP7-agent | fixed | 5ff9e62 | n | Deleted unreachable __main__ block in test_playtime_defaults_contract.py |
| S23-F17 | low | WP7 | WP7-agent | fixed | 5ff9e62 | n | Wrapped p.communicate in try/except TimeoutExpired with p.kill() + reap in test_interactive_control_center_e2e.py |
| S24-F04 | medium | WP7 | WP7-agent | fixed | 5633e14 | n | full_test_log.txt untracked (removed by 5633e14) and /full_test_log.txt in .gitignore; verified git ls-files=0 + check-ignore hits |
| S24-F05 | medium | WP7 | WP7-agent | deferred |  | n | Mixed status, largely dead weight [DEFER: docs/rename relocation + MANIFEST packaging decision] |
| S24-F06 | low | WP7 | WP7-agent | fixed | d8b399e | n | Removed docs/perf/sweep_concurrency.csv and added docs/perf/*.csv to .gitignore |
| S24-F09 | low | WP7 | WP7-agent | fixed | d8b399e | n | Added v1 19-plane staleness banner to docs/alphazero_delta_analysis.md and updated ADP-13 MLH default in adoption.md |
| S24-F10 | low | WP7 | WP7-agent | deferred |  | n | Artifacts of the previous (36-section, ZC-xxxx) audit live in docs/ [DEFER: prior-audit artifact relocation decision] |
| S24-F11 | low | WP7 | WP7-agent | fixed | d8b399e | n | Updated SECURITY.md fallback to note no direct email contact and guide to minimal private-reporting issue |
| S24-F12 | low | WP7 | WP7-agent | fixed | d8b399e | n | Narrowed MANIFEST.in python include to *.py *.json plus python/_native *.dll; pinned in tests/test_wp7_wave2a.py |
| S24-F13 | low | WP7 | WP7-agent | fixed | d8b399e | n | Updated setup.py stage_data_files() to compare SHA-256 content instead of size+mtime; pinned in tests/test_wp7_wave2a.py |
| S24-F15 | low | WP7 | WP7-agent | fixed | 9bf1ea0 | n | Removed inert S101/PLR2004/T201 ruff ignores from pyproject.toml and "and not soak" from CONTRIBUTING.md |
| S24-F16 | low | WP7 | WP7-agent | fixed | 9bf1ea0 | n | Updated CONTRIBUTING.md C++ test paths from legacy build_zeropawn to build/cmake-default |

## Seed summary (indexer, 2026-12-07)

- Total findings: 492 (1 critical, 40 high, 123 medium, 328 low). All from audit/findings/ (24 sections, Sxx-Fyy only).
- Counts: WP1=3, WP2=11, WP3=13, WP4=17, WP5=71, WP6=58, WP7=319 (deferred within WPs: WP5=11, WP7=20).
- No findings marked already-fixed at base a8c7236 (audit ran AT that HEAD); no informational-severity findings exist; ADP-12/ADP-13 are feature tags inside finding text, not standalone IDs.
- Deferred = refactor-needing-design or needs-design-decision only (31 total: 11 in WP5, 20 in WP7).
