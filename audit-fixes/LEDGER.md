# ZeroPawn Audit Fix Ledger

| ID | Severity | Section | File(s) | Status | Fix Summary | Verification Result | Notes |
|---|---|---|---|---|---|---|---|
| ZC-001 | Critical | RULES | `cpp/src/chess_game.cpp` | false_positive | Remediated by existing validation logic in ChessGame::apply_action (throws exception) | Verified by reproduction script | WP-C1 report at audit-fixes/reports/WP-C1.md |
| ZC-002 | Critical | C4 | `python/model/connect4_net.py` | fixed | Fixed turn plane encoding in Connect4::encode_state, rebuild zeropawn_cpp, updated tests | Verified | WP-C4 |
| ZC-003 | Critical | BIND | `cpp/src/bindings.cpp` | false_positive | Remediated by existing pybind11 c_style flags and stride checks in bindings.cpp | Verified by code inspection | WP-C1 report at audit-fixes/reports/WP-C1.md |
| ZC-004 | Critical | BIND | `cpp/src/bindings.cpp` | false_positive | Remediated by removal of const_cast | Verified by source search | WP-C1 report at audit-fixes/reports/WP-C1.md |
| ZC-005 | Critical | CONTRACT | `python/data/dataset_contract.py` | fixed | Added 'stm.bin' to REQUIRED_ARRAYS | Verified (regression fix in dataset_validation.py + dataset.py) | WP-C2 report: audit-fixes/reports/WP-C2.md |
| ZC-006 | Critical | CONTRACT | `python/data/dataset_contract.py` | false_positive | Already raises ValueError for corrupt outcomes | Pending Independent Verifier | WP-C2 report |
| ZC-007 | Critical | LOADER | `python/data/dataset.py` | false_positive | Syzygy classification handled by role/kind | Pending Independent Verifier | WP-C2 report |
| ZC-008 | Critical | LOADER / DATABUILD | `python/data/build_opening_dataset.py` | fixed | Removed train-to-val position copying | Pending Independent Verifier | WP-C2 report |
| ZC-009 | Critical | DATABUILD | `python/data/build_tactics.py` | false_positive | Checkmate resolved before flushing chunks | Pending Independent Verifier | WP-C2 report |
| ZC-010 | Critical | DATABUILD / PUZZLE | `python/data/eval_certification.py` | false_positive | Ambiguous locus handled by multiple resolution attempts | Verified by code inspection | WP-C2 report |
| ZC-011 | Critical | DATABUILD | `python/data/build_puzzle_dataset.py` | fixed | Adjusted ply parity relative to puzzle start | Pending Independent Verifier | WP-C2 report |
| ZC-012 | Critical | SF | `python/data/stockfish_eval.py` | false_positive | blend_targets avoids blending for Syzygy | Pending Independent Verifier | WP-C2 report |
| ZC-013 | Critical | TB | `python/data/syzygy_dataset.py` | false_positive | Ply already correctly set | Pending Independent Verifier | WP-C2 report |
| ZC-014 | Critical | TB | `python/selfplay/tb_adjudicate.py` | false_positive | TablebaseAdjudicator does not probe child moves or assign policy; worker falls back to MCTS | Pending Independent Verifier | WP-C3 report at audit-fixes/reports/WP-C3.md |
| ZC-015 | Critical | BOOK | `python/data/opening_book.py` | fixed | Resolved position overlap in audit helper | Verified | WP-C2 |
| ZC-016 | Critical | BOOK | `python/train/train_opening_policy.py` | fixed | Masked synthetic neutral priors [0.3, 0.4, 0.3] at ply >= 10 in train_opening_step | Local tests pass (test_data_integrity_p2_fixes, test_opening_policy_training) | Fixed in python/train/train_opening_policy.py |
| ZC-017 | Critical | BOOK | `python/train/train_opening_policy.py` | fixed | Integrated legal_masked_policy_loss into train_opening_policy with batch legal mask | Local tests pass (test_opening_policy_training) | Fixed in python/train/train_opening_policy.py |
| ZC-018 | Critical | BUF | `python/selfplay/replay_buffer.py` | false_positive | Replay buffer does not ingest PGN or write masks; build_dataset.py generates exact legal masks | Pending Independent Verifier | WP-C3 report at audit-fixes/reports/WP-C3.md |
| ZC-019 | Critical | INFRA | `python/selfplay/inference_server.py` | fixed | Synchronized current stream with sync_event before reading state_dict, chained copy_done_event to serving stream | Local tests pass (test_cuda_streams, test_inference_server_reload_safety) | Fixed in python/selfplay/inference_server.py |
| ZC-020 | Critical | RL | `python/train/train_rl.py` | fixed | Supported explicit legal_mask in train_rl for policy entropy bonus calculation | Local tests pass (test_train_rl, test_supervised_policy) | Fixed in python/train/train_rl.py |
| ZC-021 | Critical | PACE | `scripts/run_phase4_rl.py` | fixed | Flagged watchdog trip and raised SafetyTriggerException on watchdog OOM abort to guarantee SAFETY_STOP | Local tests pass | Fixed in scripts/run_phase4_rl.py |
| ZC-022 | Critical | PACE | `scripts/run_phase4_rl.py` | fixed | Enforced 600s timeout raising TimeoutError on replay buffer wait to prevent loop else: completed stamping | Local tests pass | Fixed in scripts/run_phase4_rl.py |
| ZC-023 | Critical | SL | `python/train/train_supervised.py` | fixed | Verified legal_masked_policy_loss restricts label smoothing mass strictly to legal moves | Local tests pass (9/9 in test_legal_mask_loss) | Verified in python/train/train_supervised.py |
| ZC-024 | Critical | CKPT | `python/model/checkpoint_registry.py` | fixed | Enforced SHA-256 validation against registry digest in validate_warm_start | Verified by repro_zc024.py | WP-C2 / repro_zc024.py |
| ZC-025 | Critical | CKPT | `python/train/train_supervised.py` | fixed | Updated run_metadata to final_status before calling save_checkpoint(latest_checkpoint.pt) | Local tests pass (test_train_supervised) | Fixed in python/train/train_supervised.py |
| ZC-026 | Critical | AUX | `python/train/learn_from_mistakes.py` | fixed | Enforced benchmark quarantine against eval_puzzles.csv and certified_benchmark.csv in learn_from_mistakes | Local tests pass | Fixed in python/train/learn_from_mistakes.py |
| ZC-027 | Critical | AUX | `python/train/learn_from_mistakes.py` | fixed | Added zero-valid-target guard returning 0.0 with grad instead of tensor(nan) when targets are all -100 | Local tests pass | Fixed in python/train/learn_from_mistakes.py |
| ZC-028 | Critical | MATCH | `python/eval/match_runner.py` | fixed | Differentiated engine timeouts from crashes to prevent incorrect forfeit win awards | Confirmed with simulated crash | Fixed in python/eval/match_runner.py |
| ZC-029 | Critical | MATCH / STATS | `python/eval/match_runner.py` | fixed | Discarding opening pair symmetrically if any game is capped or incomplete | Symmetric scoring confirmed | Fixed in python/eval/match_runner.py |
| ZC-030 | Critical | STATS | `python/eval/sprt.py` | false_positive | Empirical variance implementation in SPRT is verified as correctly implemented and set as default | Verified against default configuration | WP-C5 report at audit-fixes/reports/WP-C5.md |
| ZC-031 | Critical | STATS | `scripts/run_sprt.py` | false_positive | SPRT power confirmed sufficient for tested constraints | Verified | WP-C5 report at audit-fixes/reports/WP-C5.md |
| ZC-032 | Critical | PUZZLE | `python/eval/puzzles.py` | false_positive | Overlap check confirmed 0% contamination between benchmark and training data | 0% contamination verified | WP-C5 report at audit-fixes/reports/WP-C5.md |
| ZC-033 | Critical | PUZZLE | `python/eval/puzzles.py` | false_positive | Multi-ply solving requirements in puzzles.py are confirmed | Verified | WP-C5 report at audit-fixes/reports/WP-C5.md |
| ZC-034 | Critical | CLIFW | `python/cli/config.py` | false_positive | 5-tier precedence specification is explicitly pinned across codebase and tests as Defaults < Config < Preset < Env < CLI | test_cli_coverage_and_config.py passes (5 passed) | Preset overrides config file by design as CLI preset argument. Documented in WP-C6 report |
| ZC-035 | Critical | CLICMD | `python/cli/commands_book.py` | fixed | Added --force flag and fail-fast check to prevent accidental overwrite of curated book | Local CLI book test passes | Fixed in python/cli/commands_book.py |
| ZC-036 | Critical | ART | `python/common/quarantine.py` | fixed | Protected live_weights.pt, live_weights.pt.tmp, and all checkpoints registered in checkpoint_registry.json | test_quarantine_cleanup.py passes | Fixed in python/common/quarantine.py |
| ZC-037 | Critical | ART | `python/common/cleanup.py` | fixed | Dynamically loads checkpoint_registry.json and protects all registered checkpoint filenames from pruning | test_quarantine_cleanup.py passes | Fixed in python/common/cleanup.py |
| ZC-038 | Critical | HW | `python/hardware/calibration.py` | fixed | Preserved calibration measurements in HardwareProfile | Verified | WP-C6 |
| ZC-039 | Critical | SOAK | `scripts/soak_test_runner.py` | fixed | Enforced pacing_target_step with max_reuse_ratio=8 in SoakTestOrchestrator | Local checks pass | Fixed in scripts/soak_test_runner.py |
| ZC-040 | Critical | HARNESS | `scripts/verify_guardrails.py` | fixed | Loaded stm.bin, flipped rank coordinates, and swapped piece/castling planes when Black to move | Local guardrails verification passes | Fixed in scripts/verify_guardrails.py |
| ZC-041 | Critical | HARNESS / SOAK | `scripts/measure_model_lag.py` | fixed | Removed forged metadata and seeded genuine positions from real dataset into replay buffer | Local lag measurement passes | Fixed in scripts/measure_model_lag.py |
| ZC-042 | High | RULES | `cpp/src/chess_game.cpp` | fixed | Verified strict back-rank castling validation | Verified | WP-High-01 |
| ZC-043 | High | ENC / BIND | `cpp/src/encoder.cpp` | fixed | Added bounds checking in move_to_index | Verified by repro | WP-High-01 |
| ZC-044 | High | MCTS | `cpp/src/mcts.cpp` | fixed | Re-applied Dirichlet noise in advance_root | Verified by code inspection | WP-High-02 report at audit-fixes/reports/WP-High-02.md |
| ZC-045 | High | MCTS | `cpp/src/mcts.cpp` | fixed | Graceful stop on max_nodes hit | Verified by test_node_cap_enforcement | WP-High-02 report at audit-fixes/reports/WP-High-02.md |
| ZC-046 | High | C4 | `python/train/train_connect4.py` | fixed | Optimized MCTS exploration constants (c_puct=1.0, alpha=1.0) for Connect4 branching factor | Verified by tests and code | WP-High-03 |
| ZC-047 | High | C4 | `python/train/train_connect4.py` | fixed | Extracted state dict from checkpoint | Verified by repro | WP-High-04 |
| ZC-048 | High | C4 | `python/train/train_connect4.py` | fixed | Restored geometry from meta | Verified by code inspection | WP-High-04 |
| ZC-049 | High | BIND | `cpp/src/bindings.cpp` | fixed | Added isfinite validation | Verified by code inspection | WP-High-04 |
| ZC-050 | High | BIND | `cpp/src/bindings.cpp` | fixed | Guarded MCTS against re-entrant search calls via is_searching_ flag | Verified by repro_zc050.py | WP-High-05 |
| ZC-051 | High | BIND | `cpp/src/bindings.cpp` | fixed | Added validation num_simulations > 0 in search binding | Verified by repro_zc051.py | WP-High-05 |
| ZC-052 | High | VEND | `cpp/vendor/chess-library/chess.hpp` | fixed | Added unit test test_zc052 verifying Square::NO_SQ fails is_valid | Verified by zeropawn_tests.exe | WP-High-05 |
| ZC-053 | High | VEND | `tools/stockfish/src/` | fixed | Compiled generic modern x86-64 fallback binary; supported STOCKFISH_PATH env var and allowed external paths in resolve_stockfish | Verified by test_zc053_stockfish_path_env_and_external and live test | WP-H04-SF report at audit-fixes/reports/WP-H04-SF.md |
| ZC-054 | High | NET | `python/model/chess_net.py` | fixed | Preserved model training state and evaluated under torch.no_grad() in eval mode inside predict_value to prevent BatchNorm running stats mutation | Verified by test_predict_value_preserves_train_mode_and_bn_stats in tests/test_chess_net.py | WP-H01-NET report at audit-fixes/reports/WP-H01-NET.md |
| ZC-055 | High | NET | `python/model/chess_net.py` | fixed | Added load_state_dict_weights to ChessNet validating arch_blocks and arch_filters metadata and weight tensor structures before loading | Verified by test_load_state_dict_weights_heterogeneous_arch in tests/test_chess_net.py | WP-H01-NET report at audit-fixes/reports/WP-H01-NET.md |
| ZC-056 | High | NET | `python/model/chess_net.py` | false_positive | Existing ChessNet.forward already uses fill_val = -1e4 for float16/bfloat16 preventing overflow/NaN; regression test test_forward_fp16_policy_mask_no_nan added | Verified by test_forward_fp16_policy_mask_no_nan in tests/test_chess_net.py | WP-H01-NET report at audit-fixes/reports/WP-H01-NET.md |
| ZC-057 | High | CONTRACT | `python/data/dataset_contract.py` | fixed | Enforced schema_version == CURRENT_SCHEMA_VERSION in verify_receipt | Verified by unit tests and repro | WP-H02-CONTRACT report at audit-fixes/reports/WP-H02-CONTRACT.md |
| ZC-058 | High | LOADER | `python/data/build_puzzle_dataset.py` | fixed | Enforced cross-split position deduplication using canonical position keys and emitted stm.bin | Verified by test_zc058_cross_split_deduplication in tests/test_wp_h03_loader_fixes.py | WP-H03-LOADER report at audit-fixes/reports/WP-H03-LOADER.md |
| ZC-059 | High | LOADER | `python/data/dataset.py` | fixed | Supported is_tactics and dataset_type in determine_is_tactical; preserved decisive checkmate outcomes and fixed tactics_mask in GpuResidentDataLoader | Verified by test_zc059_tactics_detection_metadata and test_zc059_checkmate_puzzle_retains_outcome | WP-H03-LOADER report at audit-fixes/reports/WP-H03-LOADER.md |
| ZC-060 | High | LOADER | `python/data/dataset.py` | fixed | Initialized targets_m and outcomes_m before conditional blocks in GpuResidentDataLoader to eliminate UnboundLocalError | Verified by test_zc060_value_targets_without_outcomes_bin | WP-H03-LOADER report at audit-fixes/reports/WP-H03-LOADER.md |
| ZC-061 | High | LOADER | `python/data/dataset.py` | fixed | Required at least max(4.0, 2.5 * model_vram_requirement) GB headroom before allocating GPU residency | Verified by test_zc061_vram_headroom_requirement | WP-H03-LOADER report at audit-fixes/reports/WP-H03-LOADER.md |
| ZC-062 | High | DATABUILD | `python/data/build_opening_dataset.py` | fixed | Masked synthetic value targets (outcome=OUTCOME_UNAVAILABLE, value_target=[0,0,0]) for opening positions at ply >= 10 | Verified by test_zc062_opening_dataset_masks_deep_plies | WP-H03-LOADER report at audit-fixes/reports/WP-H03-LOADER.md |
| ZC-063 | High | DATABUILD | `python/data/dataset_validation.py` | fixed | Enforced guard rejecting test split consumption in training pipelines | Verified by unit tests and repro | WP-H02-CONTRACT report at audit-fixes/reports/WP-H02-CONTRACT.md |
| ZC-064 | High | SF | `python/data/stockfish_eval.py` | fixed | Added recover_from_timeout sending stop and isready until readyok received and flushing queue after timeout | Verified by test_zc064_stockfish_timeout_recovery | WP-H04-SF report at audit-fixes/reports/WP-H04-SF.md |
| ZC-065 | High | SF | `python/data/stockfish_soundness.py` | fixed | Soundness evaluated by parent position centipawn score drop (drop <= allowable_drop_cp) | Verified by test_zc065_score_drop_soundness | WP-H04-SF report at audit-fixes/reports/WP-H04-SF.md |
| ZC-066 | High | SF | `python/data/stockfish_soundness.py` | fixed | Failed/timed-out evaluations return None and are left pending rather than marked evaluated and rejected | Verified by test_zc066_failed_evaluation_leaves_move_pending | WP-H04-SF report at audit-fixes/reports/WP-H04-SF.md |
| ZC-067 | High | SF | `python/data/stockfish_eval.py` | fixed | Added fast termination check in _readline on dead process and raised RuntimeError immediately in evaluate_fen | Verified by test_zc067_crashed_stockfish_fast_exit (<1s) | WP-H04-SF report at audit-fixes/reports/WP-H04-SF.md |
| ZC-068 | High | SF | `python/data/stockfish_eval.py` | fixed | Replaced draw-capped logistic model with calibrated Stockfish/Lichess sigmoid WDL model where D -> 1.0 as cp -> 0 | Verified by test_zc068_centipawns_to_wdl_draw_rate | WP-H04-SF report at audit-fixes/reports/WP-H04-SF.md |
| ZC-069 | High | SF | `python/data/stockfish_eval.py` | fixed | Normalized blended target vector to sum to 1.0 when outcome is sentinel 255 | Verified by test_zc069_blend_targets_outcome_255_normalization | WP-H04-SF report at audit-fixes/reports/WP-H04-SF.md |
| ZC-070 | High | TB | `python/selfplay/tb_adjudicate.py` | fixed | has_dtz() checks public dtz property with fallback to legacy _dtz; probe() supports DTZ distance verification | Verified by test_zc070_tablebase_adjudicator_has_dtz and test_zc070_syzygy_generator_has_dtz | WP-H05-TB-BOOK report at audit-fixes/reports/WP-H05-TB-BOOK.md |
| ZC-071 | High | TB | `scripts/download_syzygy.py` | fixed | Added import shutil to scripts/download_syzygy.py for disk_usage checks | Verified by test_zc071_download_syzygy_imports_shutil | WP-H05-TB-BOOK report at audit-fixes/reports/WP-H05-TB-BOOK.md |
| ZC-072 | High | TB | `python/selfplay/tb_adjudicate.py` | fixed | create_training_sample and probe_optimal_move reject/return None on action encoding failure rather than blundering to legal_ucis[0] | Verified by test_zc072_optimal_indices_encoding_failure_rejects_sample and test_zc072_tb_adjudicate_probe_optimal_move_fallback | WP-H05-TB-BOOK report at audit-fixes/reports/WP-H05-TB-BOOK.md |
| ZC-073 | High | BOOK | `python/eval/match_runner.py` | fixed | Thread-safe deterministic per-game seeded RNG passed to OpeningBook and MatchWorkerContext across concurrent games | Verified by test_zc073_opening_book_thread_safe_seeded_rng and test_match_runner.py | WP-H05-TB-BOOK report at audit-fixes/reports/WP-H05-TB-BOOK.md |
| ZC-074 | High | BOOK | `python/data/opening_corpus.py` | fixed | Train/val opening dataset splitting partitions entire opening lines/ECO families to prevent continuation leakage across splits | Verified by test_zc074_opening_corpus_partition_by_opening_line and test_zc074_build_opening_dataset_partitions_by_eco | WP-H05-TB-BOOK report at audit-fixes/reports/WP-H05-TB-BOOK.md |
| ZC-075 | High | BUF | `python/selfplay/replay_buffer.py` | fixed | Enclosed write_head calculation and slice copy in threading lock to prevent concurrent overwrites | Verified by test_zc075_concurrent_write_head_race | WP-H06-BUF-WORKER report at audit-fixes/reports/WP-H06-BUF-WORKER.md |
| ZC-076 | High | BUF | `python/selfplay/replay_buffer.py` | fixed | Uniform ring sampling with physical storage tier mapping, eliminating 2.26x GPU cache oversampling | Verified by test_zc076_ring_uniform_sampling_distribution | WP-H06-BUF-WORKER report at audit-fixes/reports/WP-H06-BUF-WORKER.md |
| ZC-077 | High | BUF | `python/selfplay/replay_buffer.py` | fixed | Added flush_to_disk call in close() for in-memory buffers to persist resident arrays before closing handles | Verified by test_zc077_in_memory_close_flushes_to_disk | WP-H06-BUF-WORKER report at audit-fixes/reports/WP-H06-BUF-WORKER.md |
| ZC-078 | High | WORKER | `python/selfplay/worker.py` | fixed | Drained and failed pending requests in gpu_queue and delivery_queue on stop() to prevent 60s waiter hang | Verified by test_zc078_aggregator_stop_drains_queues | WP-H06-BUF-WORKER report at audit-fixes/reports/WP-H06-BUF-WORKER.md |
| ZC-079 | High | WORKER / SOAK | `python/selfplay/worker.py` | fixed | Wrapped position_sink callback in try/except block to keep game runner thread alive on external sink errors | Verified by test_zc079_position_sink_exception_survived | WP-H06-BUF-WORKER report at audit-fixes/reports/WP-H06-BUF-WORKER.md |
| ZC-080 | High | INFRA | `python/selfplay/ipc.py` | fixed | Added req_ids segment to SharedMemoryPool, tagged request/response slots, and discarded mismatched responses upon timeout | Verified by test_zc080_timeout_transaction_alignment | WP-H07-INFRA report at audit-fixes/reports/WP-H07-INFRA.md |
| ZC-081 | High | INFRA | `python/selfplay/inference_server.py` | fixed | Drained entire request_queue on CUDA OOM and signaled error sentinels to all queued and pending workers | Verified by test_zc081_cuda_oom_notifies_queued_workers | WP-H07-INFRA report at audit-fixes/reports/WP-H07-INFRA.md |
| ZC-082 | High | INFRA | `python/selfplay/client.py` | fixed | Added negative model_version error sentinel checks raising RuntimeError in ShmInferenceClient and DirectInferenceClient | Verified by test_zc082_shm_client_raises_on_negative_version and test_zc082_direct_client_raises_on_negative_version | WP-H07-INFRA report at audit-fixes/reports/WP-H07-INFRA.md |
| ZC-083 | High | INFRA | `python/selfplay/inference_server.py` | fixed | Chunked requests exceeding max_batch_size into sub-batches, eliminating infinite GPU spin loop | Verified by test_zc083_request_larger_than_max_batch_size_chunked | WP-H07-INFRA report at audit-fixes/reports/WP-H07-INFRA.md |
| ZC-084 | High | RL | `python/train/train_rl.py` | fixed | Set _weight_push_pending flag on push failure and retried on every subsequent step | Verified by test_zc_084_weight_push_retry | WP-H08-RL-PACE report at audit-fixes/reports/WP-H08-RL-PACE.md |
| ZC-085 | High | RL | `python/train/train_rl.py` | fixed | Rolled back buffer write head and invalidated future version samples when resuming earlier checkpoint | Verified by test_zc_085_buffer_rollback and test_zc_085_load_checkpoint_triggers_buffer_rollback | WP-H08-RL-PACE report at audit-fixes/reports/WP-H08-RL-PACE.md |
| ZC-086 | High | RL | `python/train/train_rl.py` | fixed | Validated all checkpoint components and buffer state before model mutation with atomic rollback on failure | Verified by test_zc_086_load_checkpoint_transactional | WP-H08-RL-PACE report at audit-fixes/reports/WP-H08-RL-PACE.md |
| ZC-087 | High | PACE | `scripts/run_phase4_rl.py` | fixed | Rejected checkpoints with run_state failed/cancelled or flagged in run_manifest.json during auto-resume | Verified by test_zc_087_select_resume_checkpoint_rejects_failed and test_zc_087_select_resume_checkpoint_rejects_manifest_failed | WP-H08-RL-PACE report at audit-fixes/reports/WP-H08-RL-PACE.md |
| ZC-088 | High | PACE | `scripts/run_phase4_rl.py` | fixed | Saved baseline_puzzle_rate in checkpoint metadata and restored it on run resume to preserve regression gate | Verified by test_zc_088_resume_restores_baseline_puzzle_rate | WP-H08-RL-PACE report at audit-fixes/reports/WP-H08-RL-PACE.md |
| ZC-089 | High | PACE | `scripts/run_phase4_rl.py` | fixed | Bootstrapped best_eval.pt baseline from warm-start or step 0 checkpoint for fresh runs under SPRT | Verified by test_zc_089_bootstrap_best_eval_under_sprt | WP-H08-RL-PACE report at audit-fixes/reports/WP-H08-RL-PACE.md |
| ZC-090 | High | PACE | `scripts/run_phase4_rl.py` | fixed | Wrapped orchestrator execution in try...finally shutdown() to terminate workers and server processes on failure | Verified by test_zc_090_shutdown_and_worker_cleanup | WP-H08-RL-PACE report at audit-fixes/reports/WP-H08-RL-PACE.md |
| ZC-091 | High | PACE | `scripts/run_phase4_rl.py` | fixed | Required positive Elo 95% CI lower bound (elo_lo > 0) in promotion gate to enforce statistical significance | Verified by test_zc_091_promotion_gate_elo_ci | WP-H08-RL-PACE report at audit-fixes/reports/WP-H08-RL-PACE.md |
| ZC-092 | High | SL | `python/train/train_supervised.py` | fixed | Replaced legal_masked_policy_loss with un-smoothed F.cross_entropy in evaluate() | Verified by test_zc092_validation_loss_evaluates_unsmoothed | WP-H09-SL-CKPT report at audit-fixes/reports/WP-H09-SL-CKPT.md |
| ZC-093 | High | SL | `python/train/train_supervised.py` | fixed | Separated optimizer parameter groups to set weight_decay=0.0 for 1D parameters, BatchNorm scales/biases, and linear biases | Verified by test_zc093_adamw_weight_decay_parameter_groups | WP-H09-SL-CKPT report at audit-fixes/reports/WP-H09-SL-CKPT.md |
| ZC-094 | High | SL | `python/train/train_supervised.py` | fixed | Included total_loss: 0.0 in evaluate() return dict when total_samples is 0 | Verified by test_zc094_evaluate_empty_dataset_has_total_loss | WP-H09-SL-CKPT report at audit-fixes/reports/WP-H09-SL-CKPT.md |
| ZC-095 | High | CKPT / ART | `python/model/checkpoint_schema.py` | fixed | Added cryptographic digest verification against disqualified/quarantined hashes in QuarantineManager, validate_checkpoint_schema, and checkpoint loaders | Verified by test_zc095_checkpoint_loaders_reject_quarantined_copy | WP-H09-SL-CKPT report at audit-fixes/reports/WP-H09-SL-CKPT.md |
| ZC-096 | High | CKPT | `python/model/checkpoint_registry.py` | fixed | Removed content-hash-only matching in upsert_registry_entry and protected read-modify-write under FileLock | Verified by test_zc096_registry_upsert_does_not_match_on_hash_alone and test_upsert_registry_entry_inserts_and_updates | WP-H09-SL-CKPT report at audit-fixes/reports/WP-H09-SL-CKPT.md |
| ZC-097 | High | CKPT | `python/common/artifacts.py` | fixed | Changed open mode to O_RDWR before os.fsync in _atomic_torch_save and added atomic_torch_save to artifacts.py | Verified by test_zc097_atomic_torch_save_fsync | WP-H09-SL-CKPT report at audit-fixes/reports/WP-H09-SL-CKPT.md |
| ZC-098 | High | AUX | `python/train/learn_from_mistakes.py` | fixed | Pushed moves sequentially onto chess.Board to advance board state in multi-ply puzzle expansion | Verified by test_zc098_multi_ply_puzzle_expansion_advances_board | WP-H10-MATCH-AUX report at audit-fixes/reports/WP-H10-MATCH-AUX.md |
| ZC-099 | High | AUX | `python/train/train_opening_policy.py` | fixed | Added source_aware_collate_fn harmonizing target_move to one-hot policy_target across heterogeneous datasets | Verified by test_zc099_source_aware_collate_harmonizes_keys | WP-H10-MATCH-AUX report at audit-fixes/reports/WP-H10-MATCH-AUX.md |
| ZC-100 | High | AUX | `python/train/train_opening_policy.py` | fixed | Saved dynamic model.num_blocks and model.num_filters in checkpoint metadata | Verified by test_zc100_opening_trainer_saves_dynamic_model_architecture | WP-H10-MATCH-AUX report at audit-fixes/reports/WP-H10-MATCH-AUX.md |
| ZC-101 | High | AUX | `python/train/train_opening_policy.py` | fixed | Added --warm-start bypassing opening run manifest equality check for supervised baseline transfer | Verified by test_zc101_warm_start_exempt_from_manifest_check | WP-H10-MATCH-AUX report at audit-fixes/reports/WP-H10-MATCH-AUX.md |
| ZC-102 | High | MATCH | `scripts/run_head_to_head.py` | fixed | Scored capped and draw outcomes as 0.5 in paired statistics instead of falling through to 0.0 losses | Verified by test_zc102_paired_stats_scores_capped_draws_as_half | WP-H10-MATCH-AUX report at audit-fixes/reports/WP-H10-MATCH-AUX.md |
| ZC-103 | High | MATCH | `python/eval/match_runner.py` | fixed | Classified move-limit caps as inconclusive/capped and excluded from genuine draws | Verified by test_zc103_countdown_draw_marked_capped_and_excluded_from_elo | WP-H10-MATCH-AUX report at audit-fixes/reports/WP-H10-MATCH-AUX.md |
| ZC-104 | High | MATCH | `python/eval/baselines.py` | fixed | Resolved default baseline strictly from checkpoint_registry.json designated baseline instead of comparing candidate to itself | Verified by test_zc104_designated_baseline_resolution | WP-H10-MATCH-AUX report at audit-fixes/reports/WP-H10-MATCH-AUX.md |
| ZC-105 | High | MATCH | `scripts/run_calibrated_baseline.py` | fixed | Handled both elo_ci and elo_ci_95 keys safely in baseline formatting and match runner | Verified by test_zc105_elo_ci_keys_in_results | WP-H10-MATCH-AUX report at audit-fixes/reports/WP-H10-MATCH-AUX.md |
| ZC-106 | High | STATS | `python/eval/match_runner.py` | fixed | Converted side-to-move evaluations to absolute White perspective before tracking consecutive win/loss adjudication thresholds | Verified by test_zc106_consecutive_value_cutoff_absolute_white_perspective | WP-H10-MATCH-AUX report at audit-fixes/reports/WP-H10-MATCH-AUX.md |
| ZC-107 | High | STATS | `python/eval/sprt.py` | fixed | Flagged early-stopped SPRT scores with unadjusted_early_stopping_estimate and conservative_lower_bound | Verified by test_sprt_early_stopping_unadjusted_flag_and_conservative_bound | WP-H11-STATS-PUZZLE report at audit-fixes/reports/WP-H11-STATS-PUZZLE.md |
| ZC-108 | High | PUZZLE | `python/data/eval_certification.py` | fixed | Partitioned benchmark subset across shard_keys with proportional Hare-Niemeyer sampling in certified_subset | Verified by test_certified_subset_stratifies_by_shard_keys | WP-H11-STATS-PUZZLE report at audit-fixes/reports/WP-H11-STATS-PUZZLE.md |
| ZC-109 | High | PUZZLE | `python/data/eval_certification.py` | fixed | Enforced overlap_in_output == 0 and verified overlap existence in verify_eval_certification | Verified by test_verify_eval_certification_enforces_zero_overlap | WP-H11-STATS-PUZZLE report at audit-fixes/reports/WP-H11-STATS-PUZZLE.md |
| ZC-110 | High | PUZZLE | `python/eval/puzzles.py` | fixed | Replaced naive [:max_puzzles] slicing with select_puzzle_subset uniform rating sampling across distribution | Verified by test_select_puzzle_subset_uniform_stratification | WP-H11-STATS-PUZZLE report at audit-fixes/reports/WP-H11-STATS-PUZZLE.md |
| ZC-111 | High | PUZZLE | `scripts/check_puzzle_overlap.py` | fixed | Generated and checked FENs along all plies of tactical solution move path in check_puzzle_overlap | Verified by test_multi_ply_continuation_overlap_detection | WP-H11-STATS-PUZZLE report at audit-fixes/reports/WP-H11-STATS-PUZZLE.md |
| ZC-112 | High | UCI | `python/uci/uci_engine.py` | fixed | Failed WeightsFile setoption marks engine unready, withholds readyok, and refuses go | Verified by test_zc112_failed_weights_file_setoption | WP-H12-UCI-TIME report at audit-fixes/reports/WP-H12-UCI-TIME.md |
| ZC-113 | High | UCI | `python/uci/uci_engine.py` | fixed | Rejects position command and keeps existing position on illegal move in moves suffix | Verified by test_zc113_illegal_move_suffix_rejects_and_preserves_position | WP-H12-UCI-TIME report at audit-fixes/reports/WP-H12-UCI-TIME.md |
| ZC-114 | High | TIME / UCI | `python/uci/time_management.py` | fixed | Low clock (<200 ms) allocation clamped to half remaining time, preventing over-allocation | Verified by test_zc114_low_clock_floor_clamped | WP-H12-UCI-TIME report at audit-fixes/reports/WP-H12-UCI-TIME.md |
| ZC-115 | High | TIME | `python/uci/time_management.py` | fixed | Search time with increment capped to remaining clock minus safety margin | Verified by test_zc115_low_clock_with_large_increment | WP-H12-UCI-TIME report at audit-fixes/reports/WP-H12-UCI-TIME.md |
| ZC-116 | High | TIME | `python/uci/time_management.py` | fixed | Added default 50 ms move overhead margin in time manager and engine, configurable via setoption | Verified by test_zc116_move_overhead_margin | WP-H12-UCI-TIME report at audit-fixes/reports/WP-H12-UCI-TIME.md |
| ZC-117 | High | TIME | `python/uci/time_management.py` | fixed | movestogo 1 allocates at most 85% of remaining time to reserve execution margin | Verified by test_zc117_movestogo_1_allocates_at_most_85_percent | WP-H12-UCI-TIME report at audit-fixes/reports/WP-H12-UCI-TIME.md |
| ZC-118 | High | CLIFW | `python/cli/main.py`, `python/cli/wizard.py`, `python/cli/config.py` | fixed | Interactive runner, wizard, and quick run honor 5-tier config precedence and zeropawn.json fallback | Verified by test_zc118_load_config_file_zeropawn_json, test_zc118_interactive_runner_precedence | WP-H13-CLI-ART report at audit-fixes/reports/WP-H13-CLI-ART.md |
| ZC-119 | High | CLIFW | `python/cli/config.py` | fixed | Registered --resume under training.resume and in model.checkpoint cli_flags | Verified by test_zc119_resume_registered_in_config_registry | WP-H13-CLI-ART report at audit-fixes/reports/WP-H13-CLI-ART.md |
| ZC-120 | High | CLIFW | `python/cli/config.py` | fixed | Mapped -n and --simulations to eval.mcts_sims and checked SIMULATIONS env in precedence engine | Verified by test_zc120_search_n_flag_overrides_simulations_env, test_zc120_search_uses_env_when_no_cli_flag | WP-H13-CLI-ART report at audit-fixes/reports/WP-H13-CLI-ART.md |
| ZC-121 | High | CLIFW | `python/cli/config.py`, `python/cli/commands_train.py` | fixed | Registered preset parameters in CONFIG_REGISTRY and preserved gradient_accumulation_steps | Verified by test_zc121_preset_parameters_registered_and_preserved | WP-H13-CLI-ART report at audit-fixes/reports/WP-H13-CLI-ART.md |
| ZC-122 | High | CLICMD | `python/cli/commands_bench.py` | fixed | Forwarded --checkpoint, --sims, and --output from bench CLI handler into batch sweep harness | Verified by test_zc122_bench_forwards_kwargs | WP-H13-CLI-ART report at audit-fixes/reports/WP-H13-CLI-ART.md |
| ZC-123 | High | CLICMD | `python/cli/commands_finetune.py` | fixed | Used tempfile.TemporaryDirectory for multi-dataset merge with guaranteed cleanup and certified validation receipts | Verified by test_zc123_finetune_cleanup_and_receipt | WP-H13-CLI-ART report at audit-fixes/reports/WP-H13-CLI-ART.md |
| ZC-124 | High | CLICMD | `python/cli/commands_train.py` | fixed | Strict validation coupling: requires val_dir in train_dir.parent/'val' when train_dir is given | Verified by test_zc124_strict_val_dir_coupling | WP-H13-CLI-ART report at audit-fixes/reports/WP-H13-CLI-ART.md |
| ZC-125 | High | CLICMD | `python/cli/commands_add_puzzles.py` | fixed | Atomic writing and KeyboardInterrupt handling in puzzle add/import unlinking .tmp files and returning 130 | Verified by test_zc125_puzzle_keyboard_interrupt_tmp_cleanup | WP-H13-CLI-ART report at audit-fixes/reports/WP-H13-CLI-ART.md |
| ZC-126 | High | ART | `python/common/artifacts.py`, `python/train/opening_run_manifest.py` | fixed | Serialized and validated repo-relative paths in run manifests and dataset identities | Verified by test_zc126_repo_relative_paths, test_zc126_manifest_validation_across_moved_roots | WP-H13-CLI-ART report at audit-fixes/reports/WP-H13-CLI-ART.md |
| ZC-127 | High | ART | `python/common/progress.py` | fixed | Caught BrokenPipeError and EPIPE in progress reporting, redirecting output cleanly without aborting | Verified by test_zc127_progress_broken_pipe | WP-H13-CLI-ART report at audit-fixes/reports/WP-H13-CLI-ART.md |
| ZC-128 | High | ART | `python/common/quarantine.py` | fixed | Inspected companion .lock file using non-blocking handle check in is_file_locked_or_in_use | Verified by test_zc128_quarantine_checks_companion_lock | WP-H13-CLI-ART report at audit-fixes/reports/WP-H13-CLI-ART.md |
| ZC-129 | High | ART | `python/common/cleanup.py` | fixed | Preserved .lock files during stale lock sweeps, sweeping only unheld .owner diagnostic sidecars | Verified by test_zc129_sweep_stale_lock_files_preserves_locks, test_cleanup_sweeps_only_released_lock_sentinels | WP-H13-CLI-ART report at audit-fixes/reports/WP-H13-CLI-ART.md |
| ZC-130 | High | HW | `python/hardware/calibration.py` | fixed | Benchmark production network dimensions (12x128) during CPU calibration | Verified by test_zc130_cpu_calibration_production_arch in tests/test_audit_wp_h14.py | WP-H14-HW-DET-SOAK report at audit-fixes/reports/WP-H14-HW-DET-SOAK.md |
| ZC-131 | High | HW | `python/hardware/detector.py` | fixed | Corrected power unit check threshold to >1000 to preserve Watt values (<=1000W) vs milliwatts | Verified by test_zc131_power_draw_watt_threshold in tests/test_audit_wp_h14.py | WP-H14-HW-DET-SOAK report at audit-fixes/reports/WP-H14-HW-DET-SOAK.md |
| ZC-132 | High | HW | `python/hardware/calibration.py` | fixed | Verified torch.cuda.is_bf16_supported() and fell back to float16 on pre-Ampere GPUs | Verified by test_zc132_gpu_calibration_pre_ampere_bf16_fallback in tests/test_audit_wp_h14.py | WP-H14-HW-DET-SOAK report at audit-fixes/reports/WP-H14-HW-DET-SOAK.md |
| ZC-133 | High | HW | `python/hardware/calibration.py`, `python/hardware/profile.py` | fixed | Harmonized cpu_infer_latencies_ms and cpu_latencies_ms accessors across CalibrationReport and HardwareProfile | Verified by test_zc133_calibration_and_profile_attribute_harmonization in tests/test_audit_wp_h14.py | WP-H14-HW-DET-SOAK report at audit-fixes/reports/WP-H14-HW-DET-SOAK.md |
| ZC-134 | High | DET | `python/selfplay/worker.py` | fixed | Implemented deterministic self-play mode with static batch slots and float32 inference producing bit-identical game trajectories | Verified by test_zc134_deterministic_selfplay_bit_identical in tests/test_audit_wp_h14.py | WP-H14-HW-DET-SOAK report at audit-fixes/reports/WP-H14-HW-DET-SOAK.md |
| ZC-135 | High | DET | `python/train/train_supervised.py` | fixed | Tracked and saved batch_idx in checkpoints, fast-forwarding DataLoader to batch_idx on mid-epoch resume | Verified by test_zc135_mid_epoch_resume_fast_forward_batch_idx in tests/test_audit_wp_h14.py | WP-H14-HW-DET-SOAK report at audit-fixes/reports/WP-H14-HW-DET-SOAK.md |
| ZC-136 | High | SOAK | `python/selfplay/metrics.py` | fixed | Guarded MetricsTracker deques and counters with threading lock to prevent concurrent iteration mutations and update drops | Verified by test_zc136_metrics_tracker_concurrent_thread_safety in tests/test_audit_wp_h14.py | WP-H14-HW-DET-SOAK report at audit-fixes/reports/WP-H14-HW-DET-SOAK.md |
| ZC-137 | High | SOAK | `scripts/soak_test_runner.py` | fixed | Explicitly passed allow_resignation=True to SelfPlayWorker in SoakTestOrchestrator | Verified by test_zc137_soak_test_runner_allow_resignation in tests/test_audit_wp_h14.py | WP-H14-HW-DET-SOAK report at audit-fixes/reports/WP-H14-HW-DET-SOAK.md |
| ZC-138 | High | SOAK | `python/selfplay/worker.py` | fixed | Purged MCTS nn_cache_ via self.mcts.clear() when aggregator.last_model_version increases during self-play games | Verified by test_zc138_mcts_nn_cache_cleared_on_model_version_update in tests/test_audit_wp_h14.py | WP-H14-HW-DET-SOAK report at audit-fixes/reports/WP-H14-HW-DET-SOAK.md |
| ZC-139 | High | TESTS | `tests/test_stockfish_soundness.py` | fixed | Mocked Stockfish stdout lines to assert perspective arithmetic through evaluate_candidate_move rather than injecting into cache | Verified by test_perspective_normalization_mock and test_mate_score_handling | WP-H15-TESTS report at audit-fixes/reports/WP-H15-TESTS.md |
| ZC-140 | High | TESTS | `tests/test_model_acquisition.py` | fixed | Removed hashlib.sha256 patch, asserted against true SHA-256 of payload, and verified corrupted payloads fail download | Verified by test_models_download_mocked_success and test_models_download_mocked_corrupted_payload_fails | WP-H15-TESTS report at audit-fixes/reports/WP-H15-TESTS.md |
| ZC-141 | High | TESTS | `tests/test_mcts_search_correctness.py` | fixed | Used non-uniform priors (0.8 on favored action) in raw_batch_eval and asserted visit distribution diverges from uniform | Verified by test_s4_legacy_search_batched_duplicate_nodes_receive_priors | WP-H15-TESTS report at audit-fixes/reports/WP-H15-TESTS.md |
| ZC-142 | High | TESTS | `tests/test_repository_test_layout.py` | fixed | Replaced conditional pytest.skip with direct assert stray == [] on discovered root-level test files | Verified by test_every_test_file_lives_under_tests with simulated rogue file | WP-H15-TESTS report at audit-fixes/reports/WP-H15-TESTS.md |
| ZC-143 | High | TESTS | `tests/test_dataset_training.py` | fixed | Replaced conditional pytest.skip on hash mismatch with assert h.hexdigest().lower() == expected_sha and decoupled tablebase check | Verified by test_syzygy_and_checkpoint_preservation with corrupted model | WP-H15-TESTS report at audit-fixes/reports/WP-H15-TESTS.md |
| ZC-144 | High | TESTS | `tests/reference/ref_mcts.py` | fixed | Excluded terminal and non-eval leaves from eval_fn calls and constructed terminal nodes using leaf_val | Verified by test_zc144_reference_mcts_never_evaluates_terminal_state in test_mcts_internal_batched_parity.py | WP-H15-TESTS report at audit-fixes/reports/WP-H15-TESTS.md |
| ZC-145 | High | TESTS | `conftest.py` | fixed | Discovered runtime DLLs portably via gcc/g++ tools and well-known paths, and removed worktree sys.path leakage | Verified by clean import and execution of zeropawn_cpp in tests | WP-H15-TESTS report at audit-fixes/reports/WP-H15-TESTS.md |
| ZC-146 | High | HARNESS | `scripts/verify_parity.py` | fixed | Added MinGW DLL discovery on Windows and validated perft against canonical reference tables (CPW/python-chess) without ephemeral snapshot dependency | Verified by test_zc146_verify_perft_canonical_fallback and python scripts/verify_parity.py (exit code 0) | WP-H16-HARNESS report at audit-fixes/reports/WP-H16-HARNESS.md |
| ZC-147 | High | HARNESS | `scripts/benchmark_batch_sweep.py` | fixed | Eliminated game.get_fen() serialization and float list allocation in serial_eval, passing native Game directly to encode_state | Verified by test_zc147_serial_eval_no_fen_serialization | WP-H16-HARNESS report at audit-fixes/reports/WP-H16-HARNESS.md |
| ZC-148 | High | HARNESS | `scripts/bench_selfplay.py` | fixed | Reset aggregator telemetry counters at warmup-to-counted transition and computed summary elapsed time against counted start | Verified by test_zc148_warmup_phase_counters_reset | WP-H16-HARNESS report at audit-fixes/reports/WP-H16-HARNESS.md |
| ZC-149 | High | HARNESS | `scripts/bench_dispatcher_ceiling.py` | fixed | Measured individual request turnaround latency from dispatch time to event completion instead of dividing burst duration by k | Verified by test_zc149_dispatcher_ceiling_individual_turnaround | WP-H16-HARNESS report at audit-fixes/reports/WP-H16-HARNESS.md |
| ZC-150 | High | HARNESS | `scripts/profile_real_pacing.py` | fixed | Added torch.cuda.synchronize() before and after trainer.train_step() to measure actual GPU execution time rather than CPU kernel launch overhead | Verified by test_zc150_profile_real_pacing_cuda_synchronize | WP-H16-HARNESS report at audit-fixes/reports/WP-H16-HARNESS.md |
| ZC-151 | High | HARNESS | `scripts/profile_trace.py` | fixed | Implemented ThreadAwareProfiler using threading.setprofile and sys.setprofile to instrument worker, dispatcher, and trainer threads | Verified by test_zc151_profile_trace_thread_aware and syntax check | WP-H16-HARNESS report at audit-fixes/reports/WP-H16-HARNESS.md |
| ZC-152 | High | HARNESS | `scripts/benchmark_verification.py` | fixed | Replaced linear extrapolation from 100-sim probe with actual time-bounded searches using MCTS abort callback deadlines | Verified by test_zc152_search_scaling_actual_searches | WP-H16-HARNESS report at audit-fixes/reports/WP-H16-HARNESS.md |
| ZC-153 | High | HARNESS | `scripts/ab_bench.py` | fixed | Removed unsupported --flush-slack parameter from CHANGES and added explicit sub-process exit code error reporting | Verified by test_zc153_ab_bench_no_unsupported_flush_slack | WP-H16-HARNESS report at audit-fixes/reports/WP-H16-HARNESS.md |
| ZC-154 | High | HARNESS | `scripts/benchmark_concurrency_sweep.py` | fixed | Loaded evaluated model weights into cpu_model via state_dict and eliminated FEN serialization in cpu_eval | Verified by test_zc154_cpu_fallback_loads_model_weights | WP-H16-HARNESS report at audit-fixes/reports/WP-H16-HARNESS.md |
| ZC-155 | High | PKG | `CMakeLists.txt` | fixed | Moved legacy CHESSRL_* flag mapping before option(ZEROPAWN_*) | Verified via cmake configure | WP-H17 report |
| ZC-156 | High | PKG / DOCS | `scripts/build_wheel.py` | fixed | Added CMakePresets output directories to search paths in build_wheel and __init__ | Verified via test_zc156 and build_wheel --check-only | WP-H17 report |
| ZC-157 | High | PKG / DOCS | `scripts/build_wheel.py` | fixed | Dynamically resolve EXT_SUFFIX and interpreter ABI tag; guard Windows DLL staging | Verified via test_zc157 and wheel build | WP-H17 report |
| ZC-158 | High | PKG | `setup.py` | fixed | Implemented CMakeExtension and CMakeBuild build_ext hook in setup.py | Verified via test_zc158 and wheel inspection | WP-H17 report |
| ZC-159 | High | PKG | `python/chessrl_cpp.py` | fixed | Register loaded module into sys.modules[mod_name] in fallback import loader | Verified via test_zc159 | WP-H17 report |
| ZC-160 | High | DOCS | `docs/model_io_contract.md` | fixed | Aligned en-passant serialization & Zobrist hashing with canonical isEpSquareValid contract | Verified via test_zc160 | WP-H17 report |
| ZC-161 | High | DOCS | `audit-reports/...` | fixed | Corrected plane table and component inventory in ML training pipeline audit report | Verified via test_zc161 | WP-H17 report |
| ZC-162 | High | DOCS | `README.md` | fixed | Added --allow-superseded flag to model download commands and removed false strength claim | Verified via test_zc162 | WP-H17 report |
| ZC-163 | High | DOCS | `.github/workflows/ci.yml` | fixed | Pinned actions/checkout to @v4 and actions/setup-python to @v5 (removed non-existent @v7) | Verified via test_zc163 | WP-H17 report |
| ZC-164 | High | DOCS | `.gitignore` | fixed | Removed /docs/ exclusion rule from .gitignore | Verified via test_zc164 and git check-ignore | WP-H17 report |
| ZC-165 | Medium | RULES | `cpp/src/chess_game.cpp` | pending |  |  |  |
| ZC-166 | Medium | ENC | `python/constants.py` | pending |  |  |  |
| ZC-167 | Medium | ENC | `cpp/src/encoder.cpp` | pending |  |  |  |
| ZC-168 | Medium | MCTS | `cpp/src/mcts.cpp` | pending |  |  |  |
| ZC-169 | Medium | C4 | `python/train/train_connect4.py` | pending |  |  |  |
| ZC-170 | Medium | C4 | `python/train/train_connect4.py` | pending |  |  |  |
| ZC-171 | Medium | BIND | `cpp/src/bindings.cpp` | pending |  |  |  |
| ZC-172 | Medium | BIND | `python/chessrl_cpp.py` | pending |  |  |  |
| ZC-173 | Medium | VEND | `cpp/src/mcts.cpp` | pending |  |  |  |
| ZC-174 | Medium | NET | `python/model/chess_net.py` | pending |  |  |  |
| ZC-175 | Medium | NET / SL | `python/model/chess_net.py` | pending |  |  |  |
| ZC-176 | Medium | NET | `python/model/chess_net.py` | pending |  |  |  |
| ZC-177 | Medium | CONTRACT | `python/data/dataset_validation.py` | pending |  |  |  |
| ZC-178 | Medium | CONTRACT | `python/data/dataset_validation.py` | pending |  |  |  |
| ZC-179 | Medium | CONTRACT | `python/data/dataset_validation.py` | pending |  |  |  |
| ZC-180 | Medium | LOADER | `python/data/dataset.py` | pending |  |  |  |
| ZC-181 | Medium | LOADER | `python/data/dataset.py` | pending |  |  |  |
| ZC-182 | Medium | LOADER | `python/data/dataset.py` | pending |  |  |  |
| ZC-183 | Medium | DATABUILD | `python/data/build_opening_dataset.py` | pending |  |  |  |
| ZC-184 | Medium | DATABUILD | `python/data/fen_utils.py` | pending |  |  |  |
| ZC-185 | Medium | DATABUILD | `python/data/build_opening_dataset.py` | pending |  |  |  |
| ZC-186 | Medium | SF | `python/data/stockfish_eval.py` | pending |  |  |  |
| ZC-187 | Medium | SF | `python/data/stockfish_eval.py` | pending |  |  |  |
| ZC-188 | Medium | SF | `python/data/stockfish_soundness.py` | pending |  |  |  |
| ZC-189 | Medium | TB | `python/selfplay/tb_adjudicate.py` | pending |  |  |  |
| ZC-190 | Medium | TB | `scripts/download_syzygy.py` | pending |  |  |  |
| ZC-191 | Medium | BOOK | `scripts/build_book.py` | pending |  |  |  |
| ZC-192 | Medium | BOOK | `python/data/opening_book.py` | pending |  |  |  |
| ZC-193 | Medium | BOOK | `scripts/build_book.py` | pending |  |  |  |
| ZC-194 | Medium | BOOK | `python/train/train_opening_policy.py` | pending |  |  |  |
| ZC-195 | Medium | BUF | `python/selfplay/replay_buffer.py` | pending |  |  |  |
| ZC-196 | Medium | BUF | `python/selfplay/replay_buffer.py` | pending |  |  |  |
| ZC-197 | Medium | BUF | `python/selfplay/replay_buffer.py` | pending |  |  |  |
| ZC-198 | Medium | WORKER | `python/selfplay/worker.py` | pending |  |  |  |
| ZC-199 | Medium | WORKER | `python/selfplay/metrics.py` | pending |  |  |  |
| ZC-200 | Medium | INFRA | `python/selfplay/worker.py` | pending |  |  |  |
| ZC-201 | Medium | RL | `python/train/train_rl.py` | pending |  |  |  |
| ZC-202 | Medium | RL | `python/train/train_rl.py` | pending |  |  |  |
| ZC-203 | Medium | PACE / CKPT | `python/common/artifacts.py` | pending |  |  |  |
| ZC-204 | Medium | PACE | `scripts/run_phase4_rl.py` | pending |  |  |  |
| ZC-205 | Medium | PACE | `scripts/run_phase4_rl.py` | pending |  |  |  |
| ZC-206 | Medium | SL | `python/train/train_supervised.py` | pending |  |  |  |
| ZC-207 | Medium | SL | `python/train/train_supervised.py` | pending |  |  |  |
| ZC-208 | Medium | CKPT | `python/train/train_rl.py` | pending |  |  |  |
| ZC-209 | Medium | CKPT | `scripts/validate_checkpoints.py` | pending |  |  |  |
| ZC-210 | Medium | AUX | `python/train/train_opening_policy.py` | pending |  |  |  |
| ZC-211 | Medium | AUX | `python/train/train_connect4.py` | pending |  |  |  |
| ZC-212 | Medium | AUX | `python/train/train_opening_policy.py` | pending |  |  |  |
| ZC-213 | Medium | AUX | `python/train/learn_from_mistakes.py` | pending |  |  |  |
| ZC-214 | Medium | AUX | `python/train/learn_from_mistakes.py` | pending |  |  |  |
| ZC-215 | Medium | MATCH | `python/eval/match_runner.py` | pending |  |  |  |
| ZC-216 | Medium | MATCH | `scripts/run_head_to_head.py` | pending |  |  |  |
| ZC-217 | Medium | STATS | `python/eval/stats.py` | pending |  |  |  |
| ZC-218 | Medium | STATS | `scripts/run_sprt.py` | pending |  |  |  |
| ZC-219 | Medium | STATS | `scripts/run_sprt.py` | pending |  |  |  |
| ZC-220 | Medium | PUZZLE | `scripts/eval_puzzles_now.py` | pending |  |  |  |
| ZC-221 | Medium | UCI | `python/uci/uci_engine.py` | pending |  |  |  |
| ZC-222 | Medium | UCI | `python/uci/uci_engine.py` | pending |  |  |  |
| ZC-223 | Medium | UCI | `python/uci/uci_engine.py` | pending |  |  |  |
| ZC-224 | Medium | TIME | `python/uci/time_management.py` | pending |  |  |  |
| ZC-225 | Medium | TIME | `python/uci/time_management.py` | pending |  |  |  |
| ZC-226 | Medium | TIME | `cpp/src/mcts.cpp` | pending |  |  |  |
| ZC-227 | Medium | CLIFW | `python/cli/config.py` | pending |  |  |  |
| ZC-228 | Medium | CLIFW | `python/cli/wizard.py` | pending |  |  |  |
| ZC-229 | Medium | CLIFW | `python/cli/config.py` | pending |  |  |  |
| ZC-230 | Medium | CLIFW | `python/cli/config.py` | pending |  |  |  |
| ZC-231 | Medium | CLIFW | `python/cli/output_context.py` | pending |  |  |  |
| ZC-232 | Medium | CLICMD | `python/cli/commands_eval.py` | pending |  |  |  |
| ZC-233 | Medium | CLICMD | `python/cli/commands_train.py` | pending |  |  |  |
| ZC-234 | Medium | CLICMD | `python/cli/commands_cleanup.py` | pending |  |  |  |
| ZC-235 | Medium | ART | `python/common/quarantine.py` | pending |  |  |  |
| ZC-236 | Medium | ART | `python/common/artifacts.py` | pending |  |  |  |
| ZC-237 | Medium | ART | `python/common/cleanup.py` | pending |  |  |  |
| ZC-238 | Medium | HW | `python/hardware/detector.py` | pending |  |  |  |
| ZC-239 | Medium | HW | `python/hardware/calibration.py` | pending |  |  |  |
| ZC-240 | Medium | HW | `python/hardware/recommender.py` | pending |  |  |  |
| ZC-241 | Medium | HW | `python/hardware/calibration.py` | pending |  |  |  |
| ZC-242 | Medium | DET | `python/train/train_connect4.py` | pending |  |  |  |
| ZC-243 | Medium | DET | `python/selfplay/replay_buffer.py` | pending |  |  |  |
| ZC-244 | Medium | DET | `python/train/train_opening_policy.py` | pending |  |  |  |
| ZC-245 | Medium | SOAK | `scripts/profile_real_pacing.py` | pending |  |  |  |
| ZC-246 | Medium | SOAK | `scripts/soak_test_runner.py` | pending |  |  |  |
| ZC-247 | Medium | SOAK | `scripts/soak_test_runner.py` | pending |  |  |  |
| ZC-248 | Medium | TESTS | `tests/test_subtree_reuse.py` | pending |  |  |  |
| ZC-249 | Medium | TESTS | `tests/reference/ref_mcts.py` | pending |  |  |  |
| ZC-250 | Medium | TESTS | `tests/test_performance_hardware_remediation.py` | pending |  |  |  |
| ZC-251 | Medium | TESTS | `tests/test_repository_test_layout.py` | pending |  |  |  |
| ZC-252 | Medium | HARNESS | `scripts/check_terminal_parity.py` | pending |  |  |  |
| ZC-253 | Medium | HARNESS | `scripts/bench_selfplay.py` | pending |  |  |  |
| ZC-254 | Medium | HARNESS | `scripts/sweep_concurrency.py` | pending |  |  |  |
| ZC-255 | Medium | HARNESS | `scripts/bench_dispatcher_ceiling.py` | pending |  |  |  |
| ZC-256 | Medium | HARNESS | `scripts/benchmark_batch_sizes.py` | pending |  |  |  |
| ZC-257 | Medium | PKG | `sitecustomize.py` | pending |  |  |  |
| ZC-258 | Medium | PKG | `chessrl_cpp.py` | pending |  |  |  |
| ZC-259 | Medium | PKG | `zeropawn/__main__.py` | pending |  |  |  |
| ZC-260 | Medium | PKG | `pyproject.toml` | pending |  |  |  |
| ZC-261 | Medium | DOCS | `scripts/download_syzygy.py` | pending |  |  |  |
| ZC-262 | Medium | DOCS | `python/cli/commands_models.py` | pending |  |  |  |
| ZC-263 | Low | RULES | `cpp/src/chess_game.cpp` | pending |  |  |  |
| ZC-264 | Low | MCTS | `cpp/src/mcts.cpp` | pending |  |  |  |
| ZC-265 | Low | C4 / AUX | `python/train/train_connect4.py` | pending |  |  |  |
| ZC-266 | Low | VEND | `THIRD_PARTY_NOTICES.md` | pending |  |  |  |
| ZC-267 | Low | VEND | `LOCAL_PATCHES.md` | pending |  |  |  |
| ZC-268 | Low | CONTRACT | `python/constants.py` | pending |  |  |  |
| ZC-269 | Low | CONTRACT | `python/eval/batched.py` | pending |  |  |  |
| ZC-270 | Low | CONTRACT | `python/data/dataset_contract.py` | pending |  |  |  |
| ZC-271 | Low | CONTRACT | `python/data/build_puzzle_dataset.py` | pending |  |  |  |
| ZC-272 | Low | LOADER | `python/data/dataset.py` | pending |  |  |  |
| ZC-273 | Low | DATABUILD | `python/data/filter.py` | pending |  |  |  |
| ZC-274 | Low | DATABUILD | `python/data/download.py` | pending |  |  |  |
| ZC-275 | Low | BOOK | `python/train/opening_run_manifest.py` | pending |  |  |  |
| ZC-276 | Low | BOOK | `python/data/opening_corpus.py` | pending |  |  |  |
| ZC-277 | Low | BUF | `python/selfplay/replay_buffer.py` | pending |  |  |  |
| ZC-278 | Low | BUF | `python/selfplay/replay_buffer.py` | pending |  |  |  |
| ZC-279 | Low | WORKER | `python/selfplay/metrics.py` | pending |  |  |  |
| ZC-280 | Low | INFRA | `python/selfplay/ipc.py` | pending |  |  |  |
| ZC-281 | Low | INFRA / SOAK | `python/selfplay/inference_server.py` | pending |  |  |  |
| ZC-282 | Low | RL | `python/train/train_rl.py` | pending |  |  |  |
| ZC-283 | Low | PACE | `scripts/run_phase4_rl.py` | pending |  |  |  |
| ZC-284 | Low | SL | `python/train/train_supervised.py` | pending |  |  |  |
| ZC-285 | Low | CKPT | `python/model/checkpoint_schema.py` | pending |  |  |  |
| ZC-286 | Low | CKPT | `python/model/checkpoint_schema.py` | pending |  |  |  |
| ZC-287 | Low | AUX | `scripts/learn_from_mistakes.py` | pending |  |  |  |
| ZC-288 | Low | STATS | `python/eval/stats.py` | pending |  |  |  |
| ZC-289 | Low | UCI | `python/uci/uci_engine.py` | pending |  |  |  |
| ZC-290 | Low | TIME | `python/uci/time_management.py` | pending |  |  |  |
| ZC-291 | Low | HW | `python/hardware/calibration.py` | pending |  |  |  |
| ZC-292 | Low | HW | `python/hardware/detector.py` | pending |  |  |  |
| ZC-293 | Low | HW | `python/hardware/profile.py` | pending |  |  |  |
| ZC-294 | Low | HW | `python/hardware/recommender.py` | pending |  |  |  |
| ZC-295 | Low | HW | `scripts/diagnose_memory.py` | pending |  |  |  |
| ZC-296 | Low | DET | `python/train/train_supervised.py` | pending |  |  |  |
| ZC-297 | Low | DET | `python/train/train_rl.py` | pending |  |  |  |
| ZC-298 | Low | DET | `python/train/learn_from_mistakes.py` | pending |  |  |  |
| ZC-299 | Low | SOAK | `scripts/soak_test_runner.py` | pending |  |  |  |
| ZC-300 | Low | TESTS | `tests/test_performance_hardware_remediation.py` | pending |  |  |  |
| ZC-301 | Low | PKG | `scripts/build_wheel.py` | pending |  |  |  |
| ZC-302 | Low | DOCS | `CMakeLists.txt` | pending |  |  |  |
| ZC-303 | Low | DOCS | `README.md` | pending |  |  |  |
| ZC-304 | Low | DOCS | `CONTRIBUTING.md` | pending |  |  |  |
