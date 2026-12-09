# ZeroPawn Open-Source Adoption Tracker

**Branch:** `adoption/opensource-port` (worktree `.worktrees/adoption`) · **Started:** 2026-12-04
**Sources:** `zeropawn_adoption_analysis.md`, the *ZeroPawn Adoption Report* artifact, and the vendored
`lc0/` + `stockfish/` + `cosette_research/` trees (read as reference only).

## Rules of this adoption

1. **Reimplement, never port.** lc0 and Stockfish are GPL-3.0; ZeroPawn is MIT. No lc0/Stockfish source
   enters `cpp/` or `python/`. Published algorithms and numeric defaults are facts and may be used.
2. **Every item lands with a check.** A tick means the code builds and a test or a direct smoke check
   exercises the behaviour — never that playing strength improved. Strength needs SPRT, which was not run.
3. **No silent no-ops.** If a command, option or flag cannot be honoured, it says so.
4. **Fail closed.** Missing mask / checkpoint / book → explicit error or documented refusal.

Status: `[x]` done + verified · `[~]` done with a stated gap · `[ ]` NOT DONE · `[-]` deliberately deferred

---

## Status at a glance

| # | Item | Status |
|---|---|---|
| ADP-01 | Registry declares 32 planes | **[x]** |
| ADP-02 | Stale 19-plane references swept | **[x]** |
| ADP-03 | 5-epoch artifact registered + designated | **[x]** |
| ADP-04 | Numeric option types + MultiPV/ShowWDL/MoveOverhead | **[x]** |
| ADP-05 | Real `info` accounting (wdl/nps/time/multipv/seldepth) | **[x]** |
| ADP-06 | Ponder move emitted | **[x]** |
| ADP-07 | `go searchmoves` / `go depth` honoured; `go mate` announced | **[x]** |
| ADP-08 | Polyglot `.bin` book support | **[x]** |
| ADP-09 | Declarative MCTS knobs | **[x]** (see the note on the four retired knobs) |
| ADP-10 | True legal mask + masked RL policy loss | **[x]** |
| ADP-11 | Adaptive `c_puct(N)` + root PUCT + FPU strategies | **[x]** |
| ADP-12 | MLH `M` term in selection | **[x]** |
| ADP-13 | MLH end-to-end | **[x]** |
| ADP-14 | Replay record v3 fields | **[x]** |
| ADP-15 | Self-play subtree reuse | **[x]** |
| ADP-16 | Sparse top-K policy cache | **[x]** |
| ADP-17 | Buffer rescorer | **[x]** |
| ADP-18 | SPSA tuner | **[x]** |

**All 18 items are implemented and exercised, or explicitly deferred with a reason (the six categories
at the end). Nothing is left pending, and nothing was dropped silently.**

---

## Phase 0 — Governance and unblock

### [x] ADP-01 — Registry declares the real architecture
`docs/checkpoint_registry.json` `in_channels` 19 → **32**; `python/model/checkpoint_registry.py` comment corrected.

### [x] ADP-02 — Stale 19-plane references swept
`commands_build.py` now prints the real `(NUM_PLANES, 8, 8)` instead of a hardcoded `(19, 8, 8)`;
`eval_callbacks.py` uses plane **30** (verified against `cpp/src/encoder.cpp`: 28 ep, 29 halfmove,
30 repetition, 31 history mask); plus `commands_match.py`, `commands_models.py`, `uci_engine.py`,
`selfplay/worker.py`, `selfplay/replay_buffer.py`, `data/build_dataset.py`, `data/build_puzzle_dataset.py`,
`data/build_tactics.py`. `data/fen_utils.py` keeps its deliberate 19|32 dual-format support.

### [x] ADP-03 — A present artifact is registered and designated
`ckpt-12-supervised_scaled_5ep_20261204`: `models/checkpoints_scaled_5ep/best_model.pt`,
SHA-256 `92f88d75…0ff9`, 52,342,535 B, **step 33304 / epoch 4** (best-val save; the disk header beats the
run manifest's final step 41,630), 12×128, 32 planes, 4,393,289 params, `verified`,
`designated_warm_start: true`; `ckpt-10` (absent) un-designated so the resolver works again.

---

## Phase 1 — UCI protocol honesty

### [x] ADP-04 — Numeric option types
`CP_UCT`/`FPU` are `type double`; added `Move Overhead`, `MultiPV`, `UCI_ShowWDL`, `DirichletAlpha/Weight`,
`VirtualLoss`, `AdaptiveCPuct`, `CPuctBase/Factor`, `RootOwnCPuct`, `CPuctAtRoot`, `FPUStrategy`, `FPUValue`.

### [x] ADP-05 — Real `info` accounting
Real tree depth (`SearchResult.max_depth_reached`), `seldepth`, `multipv`, `nodes`, `nps`, `time`,
per-move `score cp` from that move's own Q (`action_values`), and `score wdl` from the model's WDL head —
omitted entirely when no model is loaded rather than invented.

### [x] ADP-06 — Ponder move
`bestmove <m> ponder <m2>` from `SearchResult.second_best_action`, omitted when there is no runner-up.

### [x] ADP-07 — `go searchmoves` / `go depth` / `go mate`
Root restriction via `MCTS::filter_root_moves` (illegal entries reported; empty filter announced);
`depth` caps tree depth; `mate` emits `info string mate: unsupported by MCTS ...` instead of silence.

### [x] ADP-08 — Polyglot `.bin` books
`python/data/opening_book.py` reads `.bin` via `chess.polyglot.MemoryMappedReader`. Two real bugs found by
testing: `weighted_choice` raises `IndexError` on a miss (now caught), and an armed-but-missing book file
was silent (now a warning + `available == False`).

### [x] ADP-09 — Declarative MCTS knobs
All four previously hardcoded UCI knobs round-trip into `MCTSConfig`. `python/cli/config.py` already
declares `mcts.c_puct`, `mcts.search_mode`, `mcts.batch_size`, `mcts.reuse_tree`; `mcts.reuse_tree` is now
**actually consumed** by self-play (ADP-15) instead of being declared-and-ignored.

> **Deliberate decision, not an omission:** the four fields removed under audit S3-03
> (`mcts.dirichlet_alpha`, `mcts.dirichlet_weight`, `mcts.virtual_loss`, `mcts.fpu_reduction`) are NOT
> re-added. They had no parser flag and no consumer, so re-declaring them would recreate exactly the silent
> no-op that S3-03 removed. Making them real needs new CLI flags plus launcher plumbing — a separate,
> testable change; it is not pretended to work here.

---

## Phase 2 — Correctness

### [x] ADP-10 — True legal mask and masked policy loss
**Storage.** `ReplayBuffer` gains two *additive sidecar shards* that are deliberately kept out of
`self.paths` (the six core shards keep their exact flush/generation contract; older buffers still load):

* `masks.bin` — packed uint8, `ceil(num_actions/8)` = 584 B/row;
* `extras.bin` — float32 `(capacity, 5)`, the record-v3 columns below.

`add_positions` assembles both, and they follow the ring/truncation writes. `_sidecar_rows()` unpacks masks
and reports **per-row exactness**: an all-zero packed row means "no mask recorded" (a real position always
has ≥1 legal move), never "everything is legal".

**Sampling.** `sample_batch_tensors` now returns `legal_mask_exact`, `record_extras`, `root_q` and
`plies_left`. In the default `ring_uniform` policy both storage tiers are addressed by **ring index**, so a
cache-resident row gets its exact mask too. The `cache_uniform`/cache-only path has no ring index and
therefore reports `legal_mask_exact == False` with the visits-derived mask (documented, not silent).

**Loss.** `exact_masked_log_softmax` renormalises the policy over legal actions **only for exact rows**;
inexact rows keep the historical full-vocabulary normalisation, because renormalising over "moves we
happened to visit" would invent a rule the data does not support. Zero-legal rows fall back instead of
producing `-inf`.

**Also fixed:** `python/data/dataset.py` no longer substitutes `torch.ones(NUM_ACTIONS)` for a missing mask —
it raises.

### [x] ADP-14 — Replay record v3
Five columns per row, in storage order: `root_q`, `best_q`, `played_q`, `plies_left`, `orig_q`. The self-play
worker now records the **exact** legal set (from `game.legal_actions()`, never from visits), the searched
root Q, and `plies_left = game_length - 1 - ply`. Unknown plies-left is the explicit sentinel `-1`, not a
plausible training target. `best_q`/`played_q` stay NaN until a rescorer can supply them honestly.

---

## Phase 3 — Search quality

### [x] ADP-11 — Adaptive PUCT, root PUCT, FPU strategies
`c(N) = c_puct + cpuct_factor·ln((N + cpuct_base)/cpuct_base)`, root override, and three FPU strategies
(`reduction` / `absolute` / `relative`), with lc0's published defaults (1.745 / 38739 / 3.894 / 0.330).
**All flags default off**, so historical behaviour is unchanged unless opted in.

### [x] ADP-15 — Self-play subtree reuse
The C++ core already had `reuse_tree` + `advance_root(...)` (default off) but self-play never called
`advance_root`, so disabling it was the only thing that worked. `SelfPlayGame._advance_trees()` now advances
both MCTS instances (noise / no-noise) after every applied move, and `reuse_tree` is on by default in
self-play (settable off per instance for parity baselines).
**Smoke:** startpos search → `apply_action` → `advance_root` returns `True` → next search reports
`retained_visits = 4`; with `reuse_tree = False` it reports `0`.
**Caveat:** the legacy `search_batched` entry point refuses `reuse_tree=true` (it builds a fresh root per
call), so self-play disables reuse in `batched` search mode rather than failing at runtime.

### [x] ADP-13 — MLH end-to-end
`moves_left_loss` = smooth-L1 on `log(1 + moves left)` scaled by lc0's published `mlh_max_effect` (0.0345),
skipping the `-1` unknown sentinel.

* **RL:** wired behind `mlh_weight`, consuming the net's existing `moves_left` head through
  `forward_with_aux` only when enabled; the target comes from record v3's `plies_left` column.
* **Streaming builder:** the `build_binary_dataset` `.part` pipeline writes `plies_left.bin` alongside the
  other streams and records `dtype_plies_left`, so a corpus built either way is trainable; a resumed build
  overwrites stale `.part` streams instead of appending to them.
* **Supervised:** the builder now computes `plies_left = (stored plies) - 1 - ply` per game inside
  `process_pgn_game` and writes `plies_left.bin` (int16) next to `plies.bin` on every split, with the dtype
  recorded in `metadata.json`. `BinaryChessDataset` loads it when present and emits a `plies_left` key;
  datasets built before this change simply do not carry the key (never zeros). The SL step consumes it when
  `mlh_weight > 0` (default `1.0` as of 2026-12-06 via `--mlh-weight` / `ZEROPAWN_MLH_WEIGHT`), taking the aux head from the same forward pass instead of a second one.

**Proven on real generator output:** `tests/test_supervised_plies_left.py` pushes a 6-ply PGN through the
real `process_pgn_game` replay/encoder, saves with the real `save_dataset_split`, and reads back through
`BinaryChessDataset` — asserting `[5,4,3,2,1,0]` on disk and in the sample, that a dataset without the file
still loads, and that no row carries the `-1` sentinel.

## Phase 4 — Tooling

### [x] ADP-17 — Buffer rescorer
`scripts/rescore_buffer.py`: re-evaluates stored planes with the current net, writes `root_q` and preserves
the production-time Q in `orig_q`; `--write-visits` replaces the policy target, renormalised over the row's
exact legal mask. Dry run by default. It refuses to invent `best_q`/`played_q` (planes alone cannot say which
root action was best or played). `--self-test` builds a real buffer, proves the dry run writes nothing, then
writes and checks renormalisation.

### [x] ADP-18 — SPSA tuner
`scripts/spsa_tune.py`: Spall's 2-evaluation SPSA with per-iteration `a_k`/`c_k` schedules, box projection,
maximise/minimise, and an objective that is any command printing one number (or JSON with `score`/`elo`/
`value`). `--self-test` recovers the centre of a shifted quadratic to <0.25 and proves the objective falls
monotonically to ~1e-4.

---

## Search-quality completion

### [x] ADP-12 — MLH `M` term in selection
`EvalOut {policy, value, moves_left}` replaces the `(policy, value)` pair in `Evaluator` and
`BatchEvaluator`; the bindings accept a **2- or 3-element** tuple, so every existing evaluator keeps working
unchanged. `Node::moves_left` carries the value, `CachedEval` stores it, and `select_action` applies

```
Q_eff = Q + mlh_weight * m / (1 + N)
```

when `mlh_weight != 0`, using `m` as the model's moves-left signal (trained on `log1p(plies)`, so it is not
logged twice). **Default 0 keeps selection bit-identical.** The term is threaded through every path that
evaluates: serial `create_node`, cache hits, the internal-batched candidates, and the root priors pass.
`mlh_weight` is reachable from UCI (`MLHWeight`, which also makes the UCI evaluator pay for
`forward_with_aux` only when enabled) and on `MCTSConfig` for the Python launchers.

The **self-play inference protocol** carries it too: `SharedMemoryPool` has a `moves_left` channel, the
server writes it only for callers that ask (the aux head is not evaluated otherwise), `ShmInferenceClient`
and `DirectInferenceClient` return it when `return_moves_left=True`, the worker turns it into the third
evaluator element, and `SelfPlayWorker(mlh_weight=...)` opts a run in. At the default 0 the response is the
historical 3-tuple, and a pool without the channel is treated as "no moves-left peer".

A training run reaches the weight exactly like the other MCTS/self-play knobs: the `--mlh-weight` CLI flag
(declared as `selfplay.mlh_weight` in the config field table) → `Phase4Orchestrator.mlh_weight` →
`SelfPlayWorker(mlh_weight=…)` → every game's `mcts_config.mlh_weight`. Absent or 0 is the historical
behaviour: no third element, no aux forward, no selection term.
**Evidence:** `tests/test_mlh_selection_and_sparse_cache.py` — a 3-tuple evaluator changes the visit
distribution, a 2-tuple at weight 0 is bit-identical, the search shifts towards higher-`m` children (using a
probe value the test derives independently from the same child states), a 2-tuple is still accepted with the
term on, and a non-finite `m` is rejected at the binding.

### [x] ADP-16 — Sparse top-K policy cache
`MCTSConfig.nn_cache_topk` (0 = full policy, the default). `CachedEval` stores either the full vector or
`top_idx`/`top_prob`; `cached_policy_full()` rebuilds a zero-padded vector on every consumer (serial
`create_node`, batched candidates, root pass, internal-batched path); `cache_policy_floats()` exposes real
telemetry. Truncation is safe because the search only reads legal children and K is chosen ≥ the branching
factor.
**Evidence:** with `topk=32` on chess the search result is identical to `topk=0` (same best action, same
visit vector) while the cache stores >10× fewer floats (measured ~70×), with the same number of entries.

---

## Deliberately deferred

- [-] **DEF-01** Parallel MCTS / DAG layout — XL rewrite; throughput is bound by the Python eval boundary.
- [-] **DEF-02** Out-of-order evaluation — needs a callback-overhead profile; touches search correctness.
- [-] **DEF-03** Syzygy DTZ root probe — αβ-shaped; a root **WDL** short-circuit is the MCTS-native form.
- [-] **DEF-04** Attention body / canonicalized 104-plane input — new weight format + full retrain.
- [-] **DEF-05** Chess960 / FRC — encoder + action space + rules.
- [-] **DEF-06** The αβ category list: null-move, LMR, LMP, futility, razoring, IIR, probcut, singular/check
  extensions, IID, aspiration windows, PVS, lazy SMP, history/killer ordering, SEE-as-ordering, magic
  bitboards, NNUE, hand-crafted eval fallback, WDL calibration, `UCI_Elo` by degrading eval terms.
  No MCTS counterpart exists; adopting them would be cargo-culting, not adoption.

---

## Verification log (this pass)

| Check | Command | Result |
|---|---|---|
| Record-v3 / mask buffer contract | `pytest tests/test_buffer_record_v3.py` | **5 passed** |
| Masked policy softmax + MLH loss | `pytest tests/test_mlh_and_masked_policy.py` | **7 passed** |
| Rescorer + SPSA (+ both self-tests) | `pytest tests/test_rescorer_and_spsa.py` | **11 passed** |
| Buffer / record / mask / restore suites | `pytest tests/test_replay_buffer*.py tests/test_buffer_record_v3.py tests/test_buffer_restore_contract.py tests/test_legal_mask_loss.py tests/test_gpu_resident_masks.py` | **77 passed** |
| Worker suite | `pytest tests/test_worker.py` | **5 passed** |
| Self-play + search remediation | `pytest tests/test_search_quality_remediation.py tests/test_selfplay_replay_remediation.py tests/test_worker_adjudication.py tests/test_worker_hooks.py tests/test_selfplay*.py` | **59 passed, 2 skipped** |
| Tree reuse smoke | `zeropawn_cpp` script: search → apply → `advance_root` → search | `advance_ok=True`, `retained_visits=4`; disabled → `0` |
| SPSA convergence self-test | `python scripts/spsa_tune.py --self-test` | cpuct 1.7358 (target 1.745), fpu 0.3320 (target 0.33); objective 1.999 → 8.9e-5 |
| Rescorer self-test | `python scripts/rescore_buffer.py --self-test` | dry run wrote nothing; write pass set `root_q=0.5` and renormalised visits |
| Full affected set (dataset, UCI, MCTS, search, self-play, worker, launcher, buffer, record-v3, masks, MLH, sparse cache, inference protocol, streaming builder, tools) | `pytest` over 32 suite files | **307 passed, 8 skipped, exit 0** |
| MLH selection term (ADP-12) | `pytest tests/test_mlh_selection_and_sparse_cache.py` | **7 passed** |
| Supervised `plies_left` emission (ADP-13) | `pytest tests/test_supervised_plies_left.py` | **4 passed** (real PGN → real builder → real loader) |
| UCI `MLHWeight` plumbing | `pytest tests/test_uci_adoption.py` | **10 passed** |
| Native rebuild with the new evaluator ABI | `cmake --build build/temp…/Release/zeropawn_cpp --config Release --target zeropawn_cpp` | **EXIT=0** (loaded module: `build/cpp/zeropawn_cpp.cp312-win_amd64.pyd`) |
| Moves-left over the inference protocol (ADP-12) | `pytest tests/test_mlh_protocol_and_streaming_dataset.py` | **6 passed** (real pool/queues + real C++ search, no-channel peer, server aux on/off) |
| Streaming builder emits `plies_left` (ADP-13) | same file | **2 passed** (real generator output, and a resumed build over stale `.part` files) |
| `--mlh-weight` reaches the search (ADP-12) | `pytest tests/test_launcher_mlh_weight.py` | **4 passed** (real `train` parser → real worker/games with a real `InferenceServer`; default 0.0 keeps search bit-identical) |
| Lint | `ruff check` on all changed Python | **clean** |
| Native extension | `python -c "import zeropawn_cpp"` | `…/.worktrees/adoption/build/cpp/zeropawn_cpp.cp312-win_amd64.pyd` (this pass changed **no C++**, so no rebuild was needed; the earlier rebuild is the one under test) |

### Defects the suites caught (fixed, not suppressed)

1. **Unbound sidecar slice** when a sample is entirely cache-resident (`ring_sp_indices` empty) — the
   sidecars are now read once, under the lock, for all sampled ring indices.
2. **Windows mmap/rename conflict** — in-memory buffers keep the sidecars as plain arrays (a rename over a
   still-mapped file is refused), and a same-size sidecar is reused instead of truncated, matching how the
   six core shards behave when a second buffer is opened over a live directory.
3. **`search_batched` rejects `reuse_tree=true`** — the legacy batched path builds a fresh root per call, so
   self-play keeps reuse off in batched mode instead of failing.
4. **Helper attached to the wrong class** — `_advance_trees` is now a module-level function taking the game
   runner, so both call sites work regardless of class layout.
5. **Test-side**: record fixtures must use `game_id > 0` (0 is the "no game" sentinel), and sampling is
   uniform *with replacement*, so the mask tests assert per-row mask/extras pairing instead of a permutation.

Earlier-pass evidence (unchanged by this one): registry `0 failures`; UCI suites (incl. `tests/test_uci_adoption.py` 9 tests);
Polyglot 5 tests; dataset/mask/replay 25 tests; MCTS + search correctness 116 tests; `ruff` clean; native build EXIT=0.

## Known limits

* **No SPRT, no Elo claim.** Search defaults did not change (adaptive PUCT/FPU stay off); no strength
  measurement was run, so none is claimed.
* **`ctest` registers no native tests** in the build directory, so the C++ side is verified through the
  Python suites plus direct smoke scripts.
* The `cache_uniform` sampling policy and cache-only sampling cannot supply exact masks (no ring index);
  they report `legal_mask_exact == False` rather than guessing.
* `models/` in this worktree is a local copy (gitignored); the branch itself only changes the registry.
* No full supervised training run was performed, so the SL MLH loss is verified as code + dataset contract,
  not by a training curve.
* `--mlh-weight` is inert with a checkpoint that has no aux moves-left head: the term consumes the model's
  signal as-is, so a net trained without that head contributes nothing even at a non-zero weight.
* The self-play protocol's moves-left channel is new shared memory; a pool created by an older build has no
  such segment, so those peers are supported logically (no channel → no value), not by downgrading the
  segment layout in place. Restart both sides when mixing builds.
