# Brief for WP-H03-LOADER

### ZC-058 — No cross-split deduplication in `build_puzzle_dataset.py`
- **Severity** High | **Confidence** CONFIRMED | **Section** LOADER
- **Locus** `python/data/build_puzzle_dataset.py:120-132`
- **Invariant** Dataset generation scripts splitting data into train/val/test partitions must enforce zero cross-partition leakage.
- **Reproduction** Run `build_puzzle_dataset.py` on a puzzle corpus. The script assigns rows to train and val based on line hashing without tracking seen position FENs. Puzzles with identical board positions but different move continuations are assigned to both splits, leaking evaluation positions into training.
- **Why tests miss it** Tests check split size ratios rather than position uniqueness across splits.
- **Fix** Deduplicate positions across splits by tracking a set of seen canonical position hashes during partitioning.
- **Merged from** LOADER-03

---

### ZC-059 — Tactics detection by `outcome == 255` misclassifies checkmate puzzles
- **Severity** High | **Confidence** CONFIRMED | **Section** LOADER
- **Locus** `python/data/dataset.py:285-296`
- **Invariant** Checkmate puzzle samples must not be conflated with unlabelled or sentinel outcome records.
- **Reproduction** In `dataset.py`, line 288 detects tactical puzzles by checking `if outcome == 255`. Real checkmate tactics have decisive win outcomes (`1` or `0`). As a result, genuine checkmate puzzles are ignored by the tactics loader while corrupted or sentinel records are loaded as puzzles.
- **Why tests miss it** Test fixtures manually inject dummy records with `outcome = 255`.
- **Fix** Use an explicit `dataset_type` or `is_tactics` boolean flag in `meta.json` instead of heuristic outcome matching.
- **Merged from** LOADER-04

---

### ZC-060 — `outcomes_m` UnboundLocalError when `value_targets.bin` exists
- **Severity** High | **Confidence** CONFIRMED | **Section** LOADER
- **Locus** `python/data/dataset.py:340-348`
- **Invariant** Dataset loading branching must define all referenced variables across all storage format paths.
- **Reproduction** Load a dataset that contains `value_targets.bin` but omits `outcomes.bin`. Line 345 checks `if outcomes_m is not None`. Because `outcomes_m` was only instantiated in the `if not has_value_targets` branch, Python raises `UnboundLocalError: local variable 'outcomes_m' referenced before assignment`.
- **Why tests miss it** Test datasets always provide both `outcomes.bin` and `value_targets.bin` simultaneously.
- **Fix** Initialize `outcomes_m = None` before the conditional loading block.
- **Merged from** LOADER-05

---

### ZC-061 — Low VRAM headroom calculation crashes with CUDA OOM
- **Severity** High | **Confidence** CONFIRMED | **Section** LOADER
- **Locus** `python/data/dataset.py:410-422`
- **Invariant** GPU resident dataset loaders must reserve sufficient VRAM headroom for PyTorch model activations and gradients.
- **Reproduction** Run `GpuResidentDataLoader` on an 8 GB GPU with a 5 GB dataset. The loader computes headroom as `total_vram - dataset_size` (8GB - 5GB = 3GB) without accounting for PyTorch CUDA context overhead (~1GB) and backward pass activation buffers (~3GB). The trainer crashes with `torch.cuda.OutOfMemoryError` on the first backward pass.
- **Why tests miss it** Tests run with small toy datasets (<50 MB) on 16+ GB GPUs.
- **Fix** Require at least `max(4.0, 2.5 * model_vram_requirement)` GB of free VRAM headroom before enabling GPU residency.
- **Merged from** LOADER-06

---

### ZC-062 — Opening dataset beyond ply 10 assigns dummy draw target with unmasked loss
- **Severity** High | **Confidence** CONFIRMED | **Section** DATABUILD
- **Locus** `python/data/build_opening_dataset.py:240-252`
- **Invariant** Synthetic opening position datasets must not assign arbitrary value targets to uncompleted games.
- **Reproduction** Generate opening data using `build_opening_dataset.py`. For moves beyond ply 10 where game results are omitted in the source EPD, the builder writes `value_target = 0.0`. When trained, the model learns that reaching ply 11 guarantees a draw, penalizing ambitious opening continuations.
- **Why tests miss it** Dataset validation tests check that values are within $[-1.0, 1.0]$.
- **Fix** Mask value loss on synthetic opening samples by setting target to `NaN` and using masked loss, or use opening books solely for policy training.
- **Merged from** DATABUILD-03

---
