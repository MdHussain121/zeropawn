# ZeroPawn — Subagent Audit Runbook

**Give this file to an agent and nothing else. It is self-contained.**

You are the **audit orchestrator**. Your job is to run 36 section audits using
subagents, merge their output into one clean de-duplicated report, and write that
report to `docs/zeropawn_audit_report.md`.

Do not ask the user questions. Do not modify source files. Do not fix anything.
This run produces exactly one new file: the report.

---

## 0. Non-negotiable rules

1. **Read-only.** No edits to source, tests, configs or data. The only file you
   create is `docs/zeropawn_audit_report.md`.
2. **Every finding carries a `file:line`.** A claim without a locus is deleted
   during consolidation, not softened.
3. **CONFIRMED means traced.** If you did not follow the code path end to end,
   the finding is `SUSPECTED`. Never upgrade a suspicion to a fact because it
   sounds plausible.
4. **Report what held, too.** A section that found nothing must say what it
   attacked and could not break. "Clean" with no evidence is treated as "not
   audited".
5. **No duplicates in the final report.** One entry per distinct defect. The
   merge protocol in §3 is mandatory, not advisory.
6. **Never propose weakening a validation, skipping a test, or broadening a
   tolerance to make something pass.** If correctness requires loosening a check,
   that is itself a finding and must be argued explicitly.
7. **Don't invent paths.** If a path listed for a section does not exist, record
   the section as `N/A — path missing` and continue.

---

## 1. Pre-flight (do this before dispatching anything)

| Step | Action |
|---|---|
| P1 | Confirm the repo root contains `cpp/`, `python/`, `scripts/`, `tests/`, `docs/` |
| P2 | Build the section registry by checking that each section's listed paths exist; note missing ones |
| P3 | Record `git rev-parse HEAD` and `git status --short` into the report header — the audit is pinned to a commit |
| P4 | Record `python --version`, `torch.__version__`, and whether CUDA is present |

Nothing else. No dependency installation, no builds, no test runs.

---

## 2. Shared audit contract (prepend to every section prompt)

> You are auditing one subsystem of ZeroPawn, a chess RL engine (C++ search core,
> PyTorch trainer, Python self-play). **Read-only: do not edit any file.**
> Ground every claim in `file:line` plus a concrete failing input, state, or
> interleaving. Emit findings in the exact record format below — the orchestrator
> merges them mechanically, so deviation costs you your findings.
> If the subsystem is clean, state what you tried to break and could not; that is
> a result. Do not restate the code; assume the reader knows it.
> Priority order: silent wrong results > crashes > leaks > performance > style.
> Never propose weakening a validation so a test passes.
> End with the three highest-value changes in this subsystem.

**Required output format — one block per finding, nothing else interleaved:**

```
### <PREFIX>-<NN>
- File: <path>
- Locus: <path:line> or <path:line-line>
- Invariant: <one sentence: what must always be true>
- Severity: Critical | High | Medium | Low
- Confidence: CONFIRMED | SUSPECTED
- Tag: silent-wrong-result | crash | leak | perf | style | hygiene
- Repro: <smallest input / state / interleaving that exposes it>
- Why tests miss it: <one sentence>
- Fix: <sketch, no code>
```

Then, after all findings for the section:

```
### <PREFIX>-CLEAN
- Attacked: <comma-separated list of things you tried to break>
- Held: <what survived, and why you believe it>

### <PREFIX>-TOP3
1. <highest-value change>
2. <second>
3. <third>
```

**Severity definitions** (identical for all 36 sections):

| Level | Meaning |
|---|---|
| **Critical** | Silently produces wrong training data, wrong labels, wrong game results, or corrupts an artifact. Would invalidate published conclusions. |
| **High** | Crashes, hangs, deadlocks, data loss, or a defect that fires on the default path in ordinary use. |
| **Medium** | Fires on a non-default but plausible configuration, degrades quality/performance measurably, or masks another bug. |
| **Low** | Edge case, diagnostics, hygiene, or a maintainability trap that will cause a future bug. |

**Section prefixes** (use these, not free-form IDs): `RULES, ENC, MCTS, C4, BIND, VEND, NET, CONTRACT, LOADER, DATABUILD, SF, TB, BOOK, BUF, WORKER, INFRA, RL, PACE, SL, CKPT, AUX, MATCH, STATS, PUZZLE, UCI, TIME, CLIFW, CLICMD, ART, HW, DET, SOAK, TESTS, HARNESS, PKG, DOCS`.

---

## 3. Consolidation protocol (the dedupe step — mandatory)

Run this **after every wave**, and once more over the whole set at the end.

### 3.1 Canonical key

Two findings are **the same defect** when all three match:

1. **File** — identical path.
2. **Locus overlap** — line ranges intersect, or both are single lines within 5
   lines of each other.
3. **Invariant class** — one of: `legality`, `state-consistency`, `numerical`,
   `lifetime`, `concurrency`, `contract-drift`, `provenance`, `determinism`,
   `measurability`, `hygiene`.

Same locus with different invariant classes = **two distinct findings**. Keep both.
This is the most common merge error: two agents reporting one `break` statement
for two unrelated consequences are not duplicates, but the same consequence
described twice is.

### 3.2 Merge rules

| Field | Rule |
|---|---|
| Severity | **maximum** across merged findings |
| Confidence | `CONFIRMED` if any source is confirmed; list which sources were only suspected |
| Repro | keep the shortest reproduction that actually demonstrates it |
| Fix | merge compatible fixes; if they conflict, list both and add a **Decisions** entry |
| Tag | most severe tag wins |
| Aliases | record every merged `<PREFIX>-<NN>` under the surviving entry |

### 3.3 Contradictions

If two agents describe the **same code** as behaving differently, do not pick a
winner by plausibility. Add it to **Part 4 — Contradictions & Unresolved** with
both claims, and name the single check that would settle it. Unresolved
contradictions must never appear in the main register as though settled.

### 3.4 What gets deleted, not merged

- Claims with no `file:line`.
- "Consider adding a test" without a named invariant.
- Style/formatting opinions.
- Findings about vendored code with no evidence that ZeroPawn's behaviour depends
  on it.
- Duplicate re-statements of an earlier finding in different words.

### 3.5 Final numbering

After merging, assign stable IDs `ZC-001`, `ZC-002`, … to survivors, ordered by
severity then by section prefix. Keep the original `<PREFIX>-<NN>` as an alias so
provenance survives the merge.

---

## 4. Dispatch plan

Subagents: **6 per wave, 6 waves, 36 sections.** If your environment cannot spawn
the number you want, use fewer per wave and more waves — the section list and
merge protocol do not change. **If section spawning is unavailable entirely**, run
the sections inline yourself, one at a time, still emitting the §2 record format;
the report is identical, only wall-clock time changes. Do not silently skip a
section because a subagent failed — mark it `BLOCKED` with the reason.

| Wave | Sections |
|---|---|
| 1 | 1–6 (native core) |
| 2 | 7–12 (model and data) |
| 3 | 13–18 (self-play and RL) |
| 4 | 19–24 (training and evaluation) |
| 5 | 25–30 (interface and operations) |
| 6 | 31–36 (cross-cutting and meta) |

Dispatch each subagent with: the §2 contract, then exactly one section prompt
from §5. Nothing else.

---

## 5. The 36 sections

| # | Section | Prefix | Wave | Owns |
|---|---|---|---|---|
| 1 | Chess rules & state machine | `RULES` | 1 | `cpp/src/chess_game.cpp`, `cpp/include/zeropawn/chess_game.hpp`, `cpp/vendor/chess-library/chess.hpp` |
| 2 | Board encoding & action space | `ENC` | 1 | `cpp/src/encoder.cpp`, `cpp/include/zeropawn/encoder.hpp`, `python/constants.py` |
| 3 | MCTS search engine | `MCTS` | 1 | `cpp/src/mcts.cpp`, `cpp/include/zeropawn/mcts.hpp`, `cpp/tests/test_main.cpp` |
| 4 | Connect4 engine | `C4` | 1 | `cpp/src/connect4.cpp`, `cpp/include/zeropawn/connect4.hpp`, `python/model/connect4_net.py`, `python/train/train_connect4.py` |
| 5 | pybind11 boundary | `BIND` | 1 | `cpp/src/bindings.cpp`, `python/chessrl_cpp.py`, `tests/test_native_boundary_safety.py`, `tests/test_subprocess_bridge.py` |
| 6 | Vendored dependencies | `VEND` | 1 | `cpp/vendor/chess-library/`, `tools/stockfish/src/` |
| 7 | Network architecture & heads | `NET` | 2 | `python/model/chess_net.py`, `tests/test_chess_net.py`, `tests/test_model_prediction_semantics.py` |
| 8 | Constants & schema contracts | `CONTRACT` | 2 | `python/constants.py`, `python/data/dataset_contract.py`, `python/data/dataset_validation.py`, `tests/test_shared_constants_parity_20261103.py` |
| 9 | Dataset loader & VRAM residency | `LOADER` | 2 | `python/data/dataset.py`, `tests/test_dataset_loader_immutability.py`, `tests/test_gpu_resident_masks.py` |
| 10 | Dataset builders & provenance | `DATABUILD` | 2 | `python/data/build_dataset.py`, `python/data/build_tactics.py`, `python/data/build_puzzle_dataset.py`, `python/data/build_opening_dataset.py`, `python/data/download.py`, `python/data/filter.py`, `python/data/fen_utils.py`, `python/data/eval_certification.py` |
| 11 | Stockfish labelling & soundness | `SF` | 2 | `python/data/stockfish_eval.py`, `python/data/stockfish_soundness.py`, `tests/test_stockfish_target.py`, `tests/test_stockfish_soundness.py` |
| 12 | Syzygy / tablebase integration | `TB` | 2 | `python/data/syzygy_dataset.py`, `python/selfplay/tb_adjudicate.py`, `tests/test_syzygy_rl_remapping.py`, `tests/test_syzygy_mapping_unification_20261103.py`, `scripts/download_syzygy.py` |
| 13 | Opening book & corpus | `BOOK` | 3 | `python/data/opening_book.py`, `python/data/opening_corpus.py`, `scripts/build_book.py`, `python/train/train_opening_policy.py`, `tests/test_opening_book_resume_provenance.py` |
| 14 | Replay buffer | `BUF` | 3 | `python/selfplay/replay_buffer.py`, `tests/test_replay_buffer.py`, `tests/test_replay_buffer_remediation.py`, `tests/test_buffer_restore_contract.py` |
| 15 | Self-play worker & game generation | `WORKER` | 3 | `python/selfplay/worker.py`, `python/selfplay/metrics.py`, `tests/test_worker.py`, `tests/test_worker_adjudication.py`, `tests/test_batched_selfplay.py` |
| 16 | Inference server & IPC | `INFRA` | 3 | `python/selfplay/inference_server.py`, `python/selfplay/ipc.py`, `python/selfplay/client.py`, `tests/test_inference_server.py`, `tests/test_inference_server_reload_safety.py`, `tests/test_max_wait_ms_contract.py` |
| 17 | RL trainer | `RL` | 3 | `python/train/train_rl.py`, `tests/test_rl_trainer.py`, `tests/test_rl_correctness_remediation_20261101.py`, `tests/test_rl_resume_and_pacing.py` |
| 18 | Pacing, promotion & run orchestration | `PACE` | 3 | `scripts/run_phase4_rl.py`, `tests/test_phase4_triggers.py`, `tests/test_phase4_fresh_start_handoff.py`, `tests/test_run_status_ledger.py` |
| 19 | Supervised trainer | `SL` | 4 | `python/train/train_supervised.py`, `tests/test_train_supervised.py`, `tests/test_sanity_supervised.py`, `tests/test_gradient_accumulation.py` |
| 20 | Checkpoint schema, registry & lineage | `CKPT` | 4 | `python/model/checkpoint_schema.py`, `python/model/checkpoint_registry.py`, `scripts/validate_checkpoints.py`, `tests/test_checkpoint_schema_and_modes.py`, `tests/test_checkpoint_provenance.py`, `tests/test_checkpoint_legacy_ledger_20261103.py` |
| 21 | Auxiliary trainers | `AUX` | 4 | `python/train/train_opening_policy.py`, `python/train/train_connect4.py`, `python/train/learn_from_mistakes.py`, `python/train/opening_run_manifest.py`, `scripts/learn_from_mistakes.py` |
| 22 | Match runner & baselines | `MATCH` | 4 | `python/eval/match_runner.py`, `python/eval/baselines.py`, `python/eval/batched.py`, `scripts/run_head_to_head.py`, `tests/test_match_runner.py`, `tests/test_baselines.py` |
| 23 | Statistics & SPRT | `STATS` | 4 | `python/eval/sprt.py`, `python/eval/stats.py`, `scripts/run_sprt.py`, `tests/test_sprt.py`, `tests/test_sprt_cap_semantics.py` |
| 24 | Puzzle evaluation & certification | `PUZZLE` | 4 | `python/eval/puzzles.py`, `python/data/eval_certification.py`, `scripts/check_puzzle_overlap.py`, `scripts/eval_puzzles_now.py`, `tests/test_puzzles.py`, `tests/test_puzzle_overlap_shards.py` |
| 25 | UCI engine | `UCI` | 5 | `python/uci/uci_engine.py`, `tests/test_uci_protocol.py`, `tests/test_uci_stall_safety.py`, `tests/test_uci_cold_start_readiness.py` |
| 26 | Time management | `TIME` | 5 | `python/uci/time_management.py`, `scripts/bench_uci_callback_ab.py`, `tests/test_time_management.py` |
| 27 | CLI framework | `CLIFW` | 5 | `python/cli/runner.py`, `python/cli/config.py`, `python/cli/discovery.py`, `python/cli/presets.py`, `python/cli/wizard.py`, `python/cli/ui.py`, `python/cli/output_context.py`, `python/cli/combinations.py`, `python/cli/main.py`, `tests/test_cli_universal.py`, `tests/test_config_precedence_matrix.py` |
| 28 | CLI command surface | `CLICMD` | 5 | `python/cli/commands_*.py` (24 modules), `python/cli/operations.py`, `python/cli/models.py`, `python/cli/common.py` |
| 29 | Artifact, run & quarantine governance | `ART` | 5 | `python/common/artifacts.py`, `python/common/quarantine.py`, `python/common/cleanup.py`, `python/common/resource_paths.py`, `python/common/env.py`, `python/common/progress.py`, `tests/test_artifact_governance.py`, `tests/test_quarantine_cleanup.py`, `tests/test_privacy_portable_paths.py` |
| 30 | Hardware detection & calibration | `HW` | 5 | `python/hardware/detector.py`, `python/hardware/calibration.py`, `python/hardware/profile.py`, `python/hardware/recommender.py`, `scripts/diagnose_memory.py`, `tests/test_hardware_profile.py` |
| 31 | Determinism & reproducibility | `DET` | 6 | `python/selfplay/*`, `python/train/*`, `tests/test_sampler_seed_propagation.py` |
| 32 | Long-run stability (soak) | `SOAK` | 6 | `scripts/soak_test_runner.py`, `scripts/profile_real_pacing.py`, process lifecycle in `python/selfplay/worker.py` / `python/selfplay/inference_server.py` |
| 33 | Test-suite integrity | `TESTS` | 6 | `tests/` (~150 files), `conftest.py`, `tests/reference/ref_mcts.py`, `tests/test_repository_test_layout.py` |
| 34 | Harness & script validity | `HARNESS` | 6 | `scripts/bench_*.py`, `profile_*.py`, `sweep_*.py`, `validate_*.py`, `verify_*.py`, `measure_*.py` (~40 files) |
| 35 | Build, packaging & entrypoints | `PKG` | 6 | `CMakeLists.txt`, `CMakePresets.json`, `setup.py`, `pyproject.toml`, `scripts/build_wheel.py`, `chessrl_cpp.py`, `python/chessrl_cpp.py`, `sitecustomize.py`, `zeropawn/`, `cli.py`, `chess.cmd`, `zeropawn.cmd` |
| 36 | Docs vs code, hygiene, supply chain | `DOCS` | 6 | `docs/`, `audit-reports/`, `README.md`, `SECURITY.md`, `THIRD_PARTY_NOTICES.md`, repo-root artifacts |

---

## 6. Section prompts

### 1 · RULES — Chess rules & state machine

> Audit the legality and state machine of the game itself, against the FIDE laws rather than against the vendored library. Attack: en-passant availability after a double push and its interaction with the halfmove clock and Zobrist key; castling rights through rook capture on the original square (including a promoted rook returning); underpromotion generating all four pieces with correct move indices; the exact terminal-condition ordering when a move both delivers mate and exhausts the fifty-move counter; threefold vs fivefold and the position-key composition (side to move, castling rights, ep square only when legally capturable); insufficient-material detection for KNN vs K+B vs K+N; and `apply_action`/`undo` asymmetry. Cross-check every rule against `python/data/fen_utils.py` and the Stockfish build in `tools/stockfish`. For each divergence give a legal FEN and the move sequence that exposes it.

### 2 · ENC — Board encoding & action space

> Audit the sole bridge between a position and 4,672 network outputs. Attack: `from_square*73+plane` round-trip for every legal move type; the capture-plane choice for a queen move that could also be a knight underpromotion; the 19-plane layout actually emitted (planes 0–11 pieces, 12–15 castling, 16 ep, 17 `halfMoveClock/100`, 18 repetition) versus what any doc claims; the absence of a side-to-move plane and the board-mirroring convention used to compensate; ep captured only when a pawn is adjacent; and the packed legal mask (584 B) agreeing bit-for-bit with `legal_actions()`. Any disagreement between mask, action index and plane set is Critical — it silently mislabels training data.

### 3 · MCTS — MCTS search engine

> Audit PUCT numerics under `total_values` accumulation (precision loss over 25k nodes), virtual-loss accounting on every early return, batched-path parity with serial at equal sims (node counts, visit distribution, best move), collision handling in the batched expansion loop, `cache_evict_lru` integrity under duplicate inserts, tree-reuse invalidation on transposition to a different history, the `max_nodes` reset path, terminal-node expansion at maximum depth, and `aggregate()` versus the inline aggregation it is documented to mirror. A prior pass already found a batch-truncating `break` in collision handling and a negative-virtual-loss path on exception; treat those as known and go past them. Prove divergence with a fixed seed and two configurations, not by inspection.

### 4 · C4 — Connect4 engine

> The second game is the control experiment for the chess pipeline; any asymmetry invalidates cross-game conclusions. Audit: win detection in all four directions at edges, draw on full board, column-overflow rejection, action-space size agreement with the network's head width, and whether the encoder reuses chess assumptions (plane count, action indexing) incorrectly. Then diff the *pipeline* — self-play, buffer, trainer, eval — against the chess path for accidental chess-specific constants.

### 5 · BIND — pybind11 boundary

> Every native/Python crossing is where silent corruption lives. Audit: GIL release/reacquire around long searches and the correctness of any Python callback invoked while released; exceptions from `abort_fn` or the evaluator crossing the boundary; int width on node counts, visit counts and action indices (int32 vs size_t truncation at 25k nodes / 4,672 actions); numpy buffer lifetime and contiguity on returned arrays (is any returned array a view into freed native memory?); negative-index and overflow handling on user-supplied action indices; and behaviour when the extension is rebuilt against a different ABI. For each exposed function, write its exact preconditions and which are unenforced.

### 6 · VEND — Vendored dependencies

> These are third-party but they decide legality and labels. Audit: which vendored version is actually compiled, whether the license/notice matches `THIRD_PARTY_NOTICES.md`, local patches to vendored files, Stockfish build flags and NNUE file provenance, and any place project code depends on undefined behaviour of the vendored library (e.g. relying on move-generation ordering). Verify no vendored file shadows a project file on the include path.

### 7 · NET — Network architecture & heads

> Audit the forward pass as a numerical object, not a shape diagram: WDL-to-value conversion (`wdl_logits_to_value`) and its consistency with the value used in search and in the training target; behaviour in `train()` vs `eval()` (BatchNorm running stats on tiny batches, and what the self-play server sees after a hot weight push); bf16 autocast boundaries and any operation that must stay fp32 (softmax denominator, log-softmax); policy logits over illegal actions and their effect on log-sum-exp; parameter initialisation and whether a warm-started trunk is silently re-initialised; and `load_state_dict` strictness across architecture sizes, including the `in_channels` blind spot in `_validate_arch`.

### 8 · CONTRACT — Constants & schema contracts

> The contract layer is where a single wrong integer corrupts months of training. Audit: every constant for a second hardcoded definition elsewhere (grep each numeric literal across C++ and Python); the magic `* 4  # float32 planes` in `dataset_contract.py` against the bf16 loader and any uint8 path; the version/generation stamp and whether a schema bump is enforced or merely written; validation that runs on load versus only on build; and what happens when a stale dataset meets a new build (does it fail loudly or train on garbage?). Produce a table of every on-disk field: dtype, width, units, and where it is validated.

### 9 · LOADER — Dataset loader & VRAM residency

> Audit residency as a correctness problem: the spill tier and whether a spilled row returns identical bytes to a resident one; mask streaming alignment with the plane stream across concatenated master/tactics segments (`_read_segments` boundary handling); `bytes_per_sample` arithmetic versus what is actually allocated; the budget/headroom rule under a low-VRAM condition; iteration determinism with a seed; whether any path mutates the source dataset tree (search for `r+`); and short/long reads at file end when shard size disagrees with metadata. Check train/val/test for position-level leakage.

### 10 · DATABUILD — Dataset builders & provenance

> Audit how labels enter the system: filter thresholds and whether they encode an evaluation leaking into the target; deduplication (transposition-level, not string-level) between train and val; outcome labelling from PGNs including resignations, adjudications and unfinished games; FEN parsing edge cases (fullmove 0, missing counters, illegal castling fields); and idempotent rebuilds (does a second run produce byte-identical shards?). Verify every shard carries provenance mapping back to source files and that no test set is reachable as a training input.

### 11 · SF — Stockfish labelling & soundness

> Audit the teacher. Attack: process lifecycle and deadlocks on a crashed Stockfish, timeout handling and partial `info` lines, UCI score parsing (`cp` vs `mate`, and the sign convention for the side to move), depth/time determinism across runs, soundness checks that could accept a blunder, tablebase-backed positions labelled by a weak search, and result caching keyed on FEN without the move counters. Quantify how many labels would flip under a deeper search — sample it, don't guess.

### 12 · TB — Syzygy / tablebase integration

> Audit the oracle: the 5-class→3-class remap (`remap_syzygy_outcomes`) including cursed/blessed wins, whether DTZ/DTM is used where WDL semantics were assumed, probe failure vs "unknown" conflation, file discovery across partial table sets, and adjudication in self-play games (does a tablebase win get recorded as a resignation, a draw, or terminal?). Check the 255-sentinel path for "unavailable" against `OUTCOME_UNAVAILABLE` everywhere it is consumed, including the WDL `ignore_index`.

### 13 · BOOK — Opening book & corpus

> Audit the opening layer for reproducibility and bias: book sampling distribution and whether it is seeded per game, resume/provenance of a partially built book, corpus deduplication, the opening-policy trainer's objective versus the main policy, and whether book moves are recorded as search-free targets that later enter the RL buffer (that would teach the model to imitate the book). Check that eval openings are disjoint from training openings.

### 14 · BUF — Replay buffer

> Audit storage physics and sampling semantics: ring-pointer arithmetic under wraparound while readers sample (torn-record risk), the fp32 plane/visit layout and the 23,561-byte GPU-cache record, GPU-cache coherence when a slot is overwritten in the ring (can a stale cached row survive?), the staleness filter's distributional bias (which position types get dropped over a long run — rare endgames?), `max_reuse_ratio` pacing and starvation, human-data mixing and whether it changes the policy target's meaning, and restore/checkpoint exactness after a mid-write crash. Every sampling statistic must be reproducible from a seed.

### 15 · WORKER — Self-play worker & game generation

> Audit the loop that manufactures all training data: temperature schedule and the exact ply at which π switches to argmax; the playout-cap split (25% full / 75% fast) and whether the flag survives into the buffer; Dirichlet noise applied once at the root and never re-applied on reuse; resignation threshold calibration and its false-positive rate; draw adjudication and insufficient-material termination; per-game seed derivation; and error paths that discard a finished game instead of storing it. Verify the stored π sums to 1 and that stored values are mover-relative for every terminal type.

### 16 · INFRA — Inference server & IPC

> Audit the concurrency core. Attack: batched-request fairness and starvation under `max_wait_ms`; torn reads on shared-memory slots; weight hot-push atomicity (can a batch be evaluated half with old weights and half with new, and what does the reload-safety check actually guarantee?); queue unboundedness; worker death mid-request; shutdown ordering; and fd/thread leaks across a 72-hour run. Model the interleavings explicitly and name the one that produces wrong data rather than a crash.

### 17 · RL — RL trainer

> Audit learning dynamics: the policy CE restricted to `is_full_search` rows (is the 75% value-only split teaching the policy nothing?); `policy_target_temp=0.5` sharpening already-normalised visits; the entropy bonus acting on a visited-only mask; gradient accumulation with per-microbatch loss scaling; scheduler stepping by successful steps only; resume gates (`classify_optimizer_state`) and what happens when the buffer and weights disagree after restore; and the weight-push failure path leaving the trainer ahead of the arena. Prove each with a two-step trace.

### 18 · PACE — Pacing, promotion & run orchestration

> Audit the outer loop: promotion criteria (puzzle score, Elo CI, minimum games) and whether they can be passed by noise; compute gates that block progress silently; fresh-start handoff state; the run-status ledger's honesty versus what actually happened; checkpoint directory races when a run is restarted; and whether a crashed run leaves a state the next run misreads as progress.

### 19 · SL — Supervised trainer

> Audit label/target algebra: label smoothing 0.05 over 4,672 actions (does it leak mass onto illegal moves?); wdl weighting; masked loss normalisation; the `in_channels` validation gap; adaptive micro-batching changing the effective batch and therefore the LR; AdamW weight decay applied to BatchNorm and bias parameters; warm-start semantics from a different architecture; and early-stopping/val metrics that can reward the wrong thing. Verify the val split is never shuffled into training and that `drop_last` doesn't bias class balance.

### 20 · CKPT — Checkpoint schema, registry & lineage

> Audit identity and trust: what a checkpoint asserts about its architecture, dataset and code version, and which assertions are verified on load versus trusted; partial-write atomicity and fsync discipline; the legacy ledger migration; registry pointer updates under concurrent writers; and whether two different checkpoints can share an identity. Then check that every provenance field is populated in a real run rather than defaulted.

### 21 · AUX — Auxiliary trainers

> These are the least-exercised trainers and the most likely to rot. Audit each for objective correctness against its stated purpose, whether it shares the main trainer's guards (NaN skip, grad clipping, resume gates) or has silently diverged, manifest completeness, and whether the "learn from mistakes" path can introduce evaluation leakage (training on positions it was scored on).

### 22 · MATCH — Match runner & baselines

> Audit measurement validity: colour balance and opening pairing (same openings for both sides), time-control enforcement and forfeit-on-timeout, draws adjudicated by the runner versus by the engine, engine crashes counted as losses, UCI option leakage between games in a reused process, and whether `baselines.py` compares against a fixed reference or a moving target. A runner that is 2% biased makes every promotion decision unsound.

### 23 · STATS — Statistics & SPRT

> Audit the maths: the SPRT likelihood ratio with draws (pentanomial vs trinomial), the H0/H1 Elo bounds and their translation into score bounds, CI construction (normal approximation at a few hundred games), the effect of early stopping on reported Elo, and the cap semantics when `--max-games` truncates mid-hypothesis. State, for a realistic 400-game match, the Elo difference the procedure can actually resolve.

### 24 · PUZZLE — Puzzle evaluation & certification

> Audit the headline metric: puzzle selection and difficulty calibration, leakage between puzzle corpus and training data (hash-level, including transpositions), the solving protocol (move count, time/sim budget, why a puzzle counts as solved), and whether `eval_certification.py` certifies the set or merely records it. Quantify how much of the reported puzzle score could be produced by the position appearing in training.

### 25 · UCI — UCI engine

> Audit protocol honesty: `info depth/nodes/nps/score` reporting truthful values, `go infinite`/`stop`/`ponderhit` ordering, `position … moves` reconstruction against a fresh board, option bounds (Simulations 10–10,000) versus what the search honours, `setoption` before `isready`, GUI disconnect handling, and whether board-state divergence can silently persist across `position` commands. Any misreport makes downstream match results meaningless.

### 26 · TIME — Time management

> Audit clock safety: increment handling, moves-to-go, overhead margin versus measured abort latency (the wall-clock abort poll bounds this — verify the relationship numerically), sudden-death, and interaction with variable sim cost. Produce the worst-case time overrun as a function of position and hardware.

### 27 · CLIFW — CLI framework

> Audit configuration resolution: the precedence chain (flag > env > config file > preset > default) implemented in one place or many, and any pair of call sites that disagree; preset application order; derived defaults that override an explicit user value; interactive-vs-headless divergence (`wizard.py` vs flags); and error messages that name the wrong layer. A precedence bug silently runs a different experiment than the user asked for.

### 28 · CLICMD — CLI command surface

> Audit each command as a contract: does it validate inputs before mutating disk, exit non-zero on partial failure, and does `--dry-run` genuinely not write? Do paired commands agree (what `data build` writes is what `train supervised` expects)? Look specifically for commands that accept a flag and silently ignore it — that class is invisible until someone trusts the flag. Cross-reference `tests/test_cli_argument_combinations.py`.

### 29 · ART — Artifact, run & quarantine governance

> Audit the safety rails: path resolution under a moved/copied project (absolute paths embedded in artifacts), quarantine semantics (is a quarantined file excluded from *every* consumer?), cleanup that can delete a referenced checkpoint or an in-use dataset, and progress reporting that survives a broken pipe. Verify no artifact records a machine-specific path that breaks portability.

### 30 · HW — Hardware detection & calibration

> Audit the adaptive layer, since it silently changes batch size, workers and budgets on every machine: VRAM/RAM detection on Windows vs Linux and under shared GPUs, calibration maths and its failure mode when it under-reports, the recommender's defaults versus the documented ones, and the profile cache going stale after a driver or hardware change. Every auto-tuned value must be logged with the reason it was chosen.

### 31 · DET — Determinism & reproducibility

> Audit every source of nondeterminism: `torch` global seeds, DataLoader worker seeds, CUDA nondeterministic kernels and atomics, cuDNN benchmarking, thread-count-dependent floating-point reduction order, Python hash randomisation, `random` vs `numpy` vs `torch` generators used inconsistently, and filesystem ordering in discovery. Then answer: given a seed and a commit, are two self-play games bit-identical? If not, name every step where divergence begins.

### 32 · SOAK — Long-run stability

> Audit for hour-72 behaviour rather than minute-1: memory growth in each process (RSS and VRAM), file-handle and thread accumulation, log and event-file growth, threadpool latency drift, weight-reload cadence effects, buffer fragmentation, and gradual divergence between engine-side and trainer-side counters. For each leak class name the instrument that would detect it and whether that instrument exists.

### 33 · TESTS — Test-suite integrity

> Audit the tests as an artifact: which are tautological (assert a mock was called rather than a property holds), which assert implementation detail that would break on a correct refactor, which skip silently, and which cover a subsystem only via tests written against the same misunderstanding as the code. Compare `tests/reference/ref_mcts.py` against the real engine — if the reference drifted, every parity test is worthless. Produce a coverage-gap table by module, not a percentage.

### 34 · HARNESS — Harness & script validity

> Audit the measurement tools, since every performance claim rests on them: warm-up handling, timer placement (excluding/including sync), sample counts and reported statistics (mean vs median under a skewed distribution), whether a sweep varies one variable, whether `verify_parity.py` and `check_terminal_parity.py` compare against an independent implementation or against the code under test, and whether any script silently falls back to CPU and reports it as a GPU number.

### 35 · PKG — Build, packaging & entrypoints

> Audit the boundary between source and installed artifact: the CMake preset matrix and which one the wheel actually builds, extension ABI compatibility, `sitecustomize.py` monkeypatching in a clean environment, the compat shim in `chessrl_cpp.py` versus the real package, duplicated entrypoints disagreeing on `sys.path`, and whether an installed wheel can find `cpp/vendor`. Verify a fresh `pip install .` in an empty venv would produce a working `zeropawn --version` (reason about it; do not install).

### 36 · DOCS — Docs vs code, hygiene, supply chain

> Audit drift and surface area: every claim in `README.md` and `docs/*contract*.md` checked against current code (this project already has one stale plane list and one stale MAC figure — assume more), whether `docs/` still describes removed options, `.gitignore` gaps (the repo root holds ~11 `events.out.tfevents.*` files plus `build/`, `build_zeropawn/`, `*.egg-info/`, `__pycache__/`, `tmp/`), download paths that fetch and execute remote content, `pickle`/`torch.load` without `weights_only`, subprocess with `shell=True`, and path traversal in dataset/model names.

---

## 7. Report template

Write exactly this structure to `docs/zeropawn_audit_report.md`.

### Header

```
# ZeroPawn — Consolidated Subagent Audit
Commit: <sha> | Branch: <branch> | Date: <date>
Environment: Python <ver>, torch <ver>, CUDA <yes/no>
Sections run: <n>/36  |  Sections blocked: <n>  |  Findings: <n> (Critical <n>, High <n>, Medium <n>, Low <n>)
```

### Part 0 — How to read this

Severity table from §2, confidence definitions, and the note that every finding is
tied to a locus in the pinned commit.

### Part 1 — Executive summary

- The 10 findings with the highest expected value (impact ÷ effort), as a table:
  `ID | Finding | Severity | Confidence | Effort | Section`.
- A short prose paragraph: what would have to be true for this repo's published
  numbers to be wrong. Name the two or three findings that threaten them.
- **Three changes to make this week**, each one sentence with its `ZC-` ID.

### Part 2 — Consolidated register (deduped)

`ZC-ID | Finding | Severity | Confidence | Tag | File:line | Section | Aliases`

One row per distinct defect, ordered by severity. No duplicates, no style items.

### Part 3 — Findings in detail

Grouped by severity (Critical → Low). Per finding:

```
### ZC-0NN — <title>
- **Severity** Critical | **Confidence** CONFIRMED | **Section** MCTS
- **Locus** `path:line`
- **Invariant** …
- **Reproduction** …
- **Why tests miss it** …
- **Fix** …
- **Merged from** MCTS-04, BIND-02
```

### Part 4 — Contradictions & unresolved

Two agents disagreeing, each with both claims and the single decisive check.

### Part 5 — Verified clean

Per section: what was attacked, what held. This is evidence of coverage, not filler.

### Part 6 — Coverage matrix

`# | Section | Prefix | Status (audited / blocked / N/A) | Findings | Top-3 recorded`

### Part 7 — Cross-cutting themes

The value the per-section runs cannot produce alone: defects that recur across
sections (e.g. the same missing validation in four trainers; the same
"flag accepted and ignored" pattern in several commands; the same hardcoded
width in both language boundaries). Each theme: name, the sections it spans, and
the single systematic fix.

### Part 8 — Remediation roadmap

Ordered: what to fix before trusting any published number, what to fix before
long runs, what can wait. One line each with `ZC-` IDs.

### Appendix A — Method

Dispatch plan used, whether subagents or inline, merge protocol applied, and any
section that deviated.

### Appendix B — Reproduction commands

Only commands actually used in this audit. No derived or invented ones.

---

## 8. Definition of done — self-check before you finish

Answer each; if any is "no", fix it before writing the file.

| Check | |
|---|---|
| Every one of the 36 sections has a status in Part 6 | |
| Every `ZC-` row cites `file:line` from the pinned commit | |
| No two rows in Part 2 share a canonical key (§3.1) | |
| Every source `<PREFIX>-NN` appears as an alias exactly once | |
| Every CONFIRMED has a reproduction that would actually demonstrate it | |
| Part 4 contains every disagreement and no settled finding | |
| Part 5 names what was attacked, not just "no issues found" | |
| Part 7 contains at least one theme, or states why none recur | |
| No severity was raised because an agent changed the word "may" to "does" | |
| Nothing in the report proposes weakening a check to make a test pass | |
| The only file created is `docs/zeropawn_audit_report.md` | |

**Report length is not a goal.** A 400-line report with 30 confirmed defects
beats a 2,000-line one with 120 unverified observations. If a section produced
only suspicions, say so in one line and move on.
