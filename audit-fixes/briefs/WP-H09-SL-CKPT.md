# Brief for WP-H09-SL-CKPT

### ZC-092 — Validation loss evaluates with label smoothing, penalizing confident models
- **Severity** High | **Confidence** CONFIRMED | **Section** SL
- **Locus** `python/train/train_supervised.py:490-502`
- **Invariant** Validation loss must measure true cross-entropy against ground-truth labels without label smoothing.
- **Reproduction** Run `train_supervised.py` with `--label-smoothing 0.10`. Line 495 computes validation loss using the exact same smoothed cross-entropy loss function used in training. A model that outputs high confidence (0.99) on the correct move is penalized more heavily than an unconfident model, distorting validation loss curves.
- **Why tests miss it** Tests assert that validation loss is a positive float.
- **Fix** Use standard un-smoothed `F.cross_entropy` for all validation evaluations.
- **Merged from** SL-02

---

### ZC-093 — AdamW applies weight decay to BatchNorm affine weights and biases
- **Severity** High | **Confidence** CONFIRMED | **Section** SL
- **Locus** `python/train/train_supervised.py:560-575`
- **Invariant** Weight decay in neural network optimizers must be excluded from BatchNorm scales and biases.
- **Reproduction** Inspect optimizer parameter group creation in `train_supervised.py`. Lines 565-570 pass `model.parameters()` directly to `torch.optim.AdamW(..., weight_decay=1e-4)`. BatchNorm scale parameters ($\gamma$) and biases ($\beta$) are subjected to weight decay, causing $\gamma \to 0$ over long runs and destroying signal propagation.
- **Why tests miss it** Short runs (<5 epochs) do not run long enough for weight decay to degrade BatchNorm scales.
- **Fix** Separate parameters into two groups: apply weight decay only to 2D/4D convolution and linear weights, setting `weight_decay=0.0` for 1D parameters and biases.
- **Merged from** SL-03

---

### ZC-094 — `evaluate()` returns dict without `"total_loss"` on 0 samples, crashing trainer
- **Severity** High | **Confidence** CONFIRMED | **Section** SL
- **Locus** `python/train/train_supervised.py:640-652`
- **Invariant** Evaluation functions must return consistent dictionary schemas across all data split sizes.
- **Reproduction** Call `evaluate()` on an empty validation loader. Line 648 returns `{"samples": 0}` without defining `"total_loss"`, `"policy_loss"`, or `"value_loss"`. The training loop attempts to access `val_metrics["total_loss"]` for logging and early stopping, crashing with `KeyError: 'total_loss'`.
- **Why tests miss it** Validation datasets always have samples in test suites.
- **Fix** Return all standard keys populated with `0.0` (or `float('nan')`) when sample count is zero.
- **Merged from** SL-04

---

### ZC-095 — Checkpoint loaders accept copies of quarantined/disqualified artifacts
- **Severity** High | **Confidence** CONFIRMED | **Section** CKPT / ART
- **Locus** `python/model/checkpoint_schema.py:210-225`
- **Invariant** Checkpoint loaders must reject artifacts whose cryptographic digest matches quarantined or disqualified checkpoints.
- **Reproduction** Copy a quarantined checkpoint file `quarantine/bad_ckpt.pt` to `models/custom.pt`. Call `load_checkpoint("models/custom.pt")`. The loader checks the file path against `quarantine/`, but fails to compute the file's SHA-256 hash against the list of known disqualified hashes in `quarantine_ledger.json`. The disqualified checkpoint is successfully loaded and used in production.
- **Why tests miss it** Tests verify quarantine rejection by passing paths directly inside the `quarantine/` folder.
- **Fix** Compute SHA-256 upon loading and assert `file_sha not in quarantine_manager.disqualified_hashes`.
- **Merged from** CKPT-03, ART-06

---

### ZC-096 — Registry upsert matches on content hash alone and lacks process locking
- **Severity** High | **Confidence** CONFIRMED | **Section** CKPT
- **Locus** `python/model/checkpoint_registry.py:280-295`
- **Invariant** Registry modifications must be guarded by cross-process file locks to prevent torn JSON writes.
- **Reproduction** Run two concurrent training processes or an evaluation runner alongside training. Both processes attempt to register checkpoints simultaneously. Neither process acquires an OS file lock on `checkpoint_registry.json`. Concurrent read-modify-write operations overwrite registry entries and produce corrupted, truncated JSON files.
- **Why tests miss it** Tests run in a single process without concurrency.
- **Fix** Use `filelock.FileLock("checkpoint_registry.json.lock")` around all registry read and write operations.
- **Merged from** CKPT-04

---

### ZC-097 — `_atomic_torch_save` opens file read-only, causing `os.fsync` to fail silently
- **Severity** High | **Confidence** CONFIRMED | **Section** CKPT
- **Locus** `python/common/artifacts.py:115-128`
- **Invariant** Atomic file saves must flush and sync file descriptors to disk before renaming.
- **Reproduction** In `_atomic_torch_save`, line 120 calls `torch.save(obj, tmp_path)`. To flush data, line 122 executes `with open(tmp_path, "r") as f: os.fsync(f.fileno())`. Opening a file with mode `"r"` and calling `os.fsync()` fails on Windows and macOS with `OSError: [Errno 9] Bad file descriptor` or `[Errno 22] Invalid argument`, bypassing disk synchronization.
- **Why tests miss it** Linux kernels permit `fsync` on read-only descriptors, masking the bug on POSIX CI runners.
- **Fix** Open with mode `"a"` or `"r+"` when calling `os.fsync`, or use an explicit file descriptor during write.
- **Merged from** CKPT-05

---
