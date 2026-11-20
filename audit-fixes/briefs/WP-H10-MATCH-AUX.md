# Brief for WP-H10-MATCH-AUX

### ZC-098 — Multi-ply puzzle expansion trains opponent moves from root position
- **Severity** High | **Confidence** CONFIRMED | **Section** AUX
- **Locus** `python/train/learn_from_mistakes.py:220-235`
- **Invariant** Tactical puzzle data generation must advance the board state sequentially through all moves.
- **Reproduction** Process a 3-ply puzzle in `learn_from_mistakes.py`. The expansion loop iterates over move sequence `[m1, m2, m3]`. At ply 3, the script generates training features from the original root board position rather than applying `m1` and `m2` to the board first, generating training pairs with illegal target moves.
- **Why tests miss it** Tests test single-ply puzzle fixtures.
- **Fix** Call `board.push_uci(move)` at each step of the expansion loop before extracting board tensors.
- **Merged from** AUX-03

---

### ZC-099 — `SourceAwareCombinedDataset` collation crashes or drops `policy_target`
- **Severity** High | **Confidence** CONFIRMED | **Section** AUX
- **Locus** `python/train/train_opening_policy.py:380-395`
- **Invariant** Dataset collators combining heterogeneous data sources must output unified dictionary keys.
- **Reproduction** Combine an opening dataset (which emits `"target_move"`) and a general dataset (which emits `"policy_target"`) via `SourceAwareCombinedDataset`. The custom collator fails to remap the keys, raising `KeyError: 'policy_target'` when passed to the loss function, or dropping policy targets entirely.
- **Why tests miss it** Tests test each dataset class in isolation.
- **Fix** Harmonize dictionary keys in the collator: map all move targets to `"policy_target"`.
- **Merged from** AUX-04

---

### ZC-100 — Opening policy trainer saves default 12x128 metadata for 16x192 model
- **Severity** High | **Confidence** CONFIRMED | **Section** AUX
- **Locus** `python/train/train_opening_policy.py:440-452`
- **Invariant** Checkpoint saving metadata must accurately record the model's actual filter width and block depth.
- **Reproduction** Train a 16-block, 192-filter model using `train_opening_policy.py --blocks 16 --filters 192`. Line 445 saves checkpoint metadata with hardcoded defaults `{"arch_blocks": 12, "arch_filters": 128}`. When loaded by downstream evaluation scripts, the script attempts to instantiate a 12x128 model, crashing with tensor shape mismatches.
- **Why tests miss it** Default runs use 12 blocks and 128 filters.
- **Fix** Read `model.num_blocks` and `model.num_filters` dynamically when constructing checkpoint metadata.
- **Merged from** AUX-05

---

### ZC-101 — Resuming opening trainer from supervised baseline crashes on manifest check
- **Severity** High | **Confidence** CONFIRMED | **Section** AUX
- **Locus** `python/train/train_opening_policy.py:510-525`
- **Invariant** Transfer learning scripts must allow warm-starting from supervised baselines with distinct run manifests.
- **Reproduction** Start `train_opening_policy.py` with `--warm-start models/supervised_best.pt`. Line 515 validates that the checkpoint's `manifest_id` matches the current opening run manifest. Because the checkpoint was produced by supervised training, the manifest IDs differ and the script raises an exception, preventing warm-starting from supervised models.
- **Why tests miss it** Tests test warm-starting from checkpoints produced by previous opening training runs.
- **Fix** Exempt warm-start checkpoints from manifest ID equality checks (enforce manifest matching only on `--resume`).
- **Merged from** AUX-06

---

### ZC-102 — `run_head_to_head.py` scores 400-ply capped draws as 0.0 losses in paired stats
- **Severity** High | **Confidence** CONFIRMED | **Section** MATCH
- **Locus** `scripts/run_head_to_head.py:120-135`
- **Invariant** Game evaluation adjudications must score completed capped games consistently across all reporting tools.
- **Reproduction** Run `run_head_to_head.py`. When a game reaches the 400-ply limit, `match_runner.py` terminates the game with `result = "1/2-1/2"`. In `run_head_to_head.py:128`, the paired score calculator checks `if "1-0" in res: score = 1.0; elif "0-1" in res: score = 0.0`. Draws that lack explicit `"1/2-1/2"` string formatting fall through the conditional and are scored as `0.0` (loss), distorting head-to-head win rates.
- **Why tests miss it** Test games finish via checkmate before reaching 400 plies.
- **Fix** Explicitly parse draw results and default to `score = 0.5` when game outcome is a draw.
- **Merged from** MATCH-03

---

### ZC-103 — Countdown draw truncated at 60 plies and marked genuine draw
- **Severity** High | **Confidence** CONFIRMED | **Section** MATCH
- **Locus** `python/eval/match_runner.py:360-372`
- **Invariant** Move-limit adjudications must clearly distinguish genuine FIDE draws from artificial match truncations.
- **Reproduction** Set `--max-game-plies 60`. In an endgame position where White is completely winning (+15.0 cp), the match runner reaches ply 60, terminates the game, and records `1/2-1/2` as the official game result. These truncated games are fed into SPRT and Elo calculations as genuine draws, heavily understating engine strength.
- **Why tests miss it** Evaluation scripts treat all draw outcomes identically.
- **Fix** Mark games terminated by ply limit as `result = "inconclusive"` and exclude them from Elo rating calculations.
- **Merged from** MATCH-04

---

### ZC-104 — Puzzle baseline registry compares candidate against itself
- **Severity** High | **Confidence** CONFIRMED | **Section** MATCH
- **Locus** `python/eval/baselines.py:140-155`
- **Invariant** Benchmark baseline comparison tools must evaluate candidate models against independent reference checkpoints.
- **Reproduction** Run `run_calibrated_baseline.py` on `checkpoint_candidate.pt`. If no baseline checkpoint is explicitly specified, line 148 defaults the baseline path to `checkpoint_candidate.pt`. The script evaluates the candidate against itself, reporting a delta of `0.0 Elo` and claiming the candidate showed no improvement.
- **Why tests miss it** Tests pass explicit baseline paths in CLI flags.
- **Fix** Resolve default baseline strictly from `checkpoint_registry.json` designated baseline, raising an error if missing.
- **Merged from** MATCH-05

---

### ZC-105 — `run_calibrated_baseline.py` queries non-existent `"elo_ci_95"`
- **Severity** High | **Confidence** CONFIRMED | **Section** MATCH
- **Locus** `scripts/run_calibrated_baseline.py:85-95`
- **Invariant** Evaluation reporting scripts must query existing dictionary keys from statistics calculators.
- **Reproduction** Run `scripts/run_calibrated_baseline.py`. After running baseline matches, line 92 attempts to format output by accessing `stats["elo_ci_95"]`. The `compute_match_stats()` function in `stats.py` returns `"elo_ci"` (a tuple `(lower, upper)`). The script crashes with `KeyError: 'elo_ci_95'`.
- **Why tests miss it** `test_baselines.py` mocks `compute_match_stats()` to return `"elo_ci_95"`.
- **Fix** Access `stats["elo_ci"]` and format as `f"[{stats['elo_ci'][0]:.1f}, {stats['elo_ci'][1]:.1f}]"`.
- **Merged from** MATCH-06

---

### ZC-106 — Consecutive value cutoff flips sign every half-move, preventing adjudication
- **Severity** High | **Confidence** CONFIRMED | **Section** STATS
- **Locus** `python/eval/match_runner.py:490-505`
- **Invariant** Early game adjudication based on consecutive extreme evaluations must track perspective consistently.
- **Reproduction** In `match_runner.py`, enable adjudication when evaluation exceeds $\pm 0.95$ for 6 consecutive plies. Line 498 checks `if eval > 0.95: count += 1`. Because evaluations are reported relative to the side to move, a completely winning position for White alternates evaluations between $+0.98$ (White to move) and $-0.98$ (Black to move). `eval > 0.95` resets every turn, completely preventing adjudication in won games.
- **Why tests miss it** Adjudication tests pass absolute evaluations from White's perspective.
- **Fix** Convert evaluations to absolute White perspective before tracking consecutive threshold counters.
- **Merged from** STATS-03

---
