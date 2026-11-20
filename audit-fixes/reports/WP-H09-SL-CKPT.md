# Audit Fix Report: WP-H09-SL-CKPT

## ID: ZC-092
- **Locus**: `python/train/train_supervised.py:497-505`
- **Severity**: High | **Section**: SL
- **Changes**:
  - In `evaluate()`, replaced the call to `legal_masked_policy_loss(..., label_smoothing=0.05)` with `F.cross_entropy(policy_logits, moves, reduction="sum")`.
  - Accumulated un-smoothed cross-entropy loss into `sum_policy_loss` and normalized by `total_samples`.
- **Why it resolves the finding**:
  - Previously, `evaluate()` evaluated validation loss using smoothed cross entropy with fixed 0.05 label smoothing (or whatever smoothing parameter training used). Under label smoothing, an increasingly confident model outputting 0.99 on the ground-truth move is penalized for placing minimal probability mass on other legal moves, creating distorted and misleading validation loss curves.
  - Using un-smoothed `F.cross_entropy` provides the true cross-entropy metric against ground-truth labels.
- **Verification evidence**:
  - `tests/test_wp_h09_sl_ckpt.py::test_zc092_validation_loss_evaluates_unsmoothed`: Verified that validation policy loss matches exact un-smoothed `F.cross_entropy(logits, moves)`.
- **Risks**: None.

---

## ID: ZC-093
- **Locus**: `python/train/train_supervised.py:1089-1105`
- **Severity**: High | **Section**: SL
- **Changes**:
  - Separated optimizer parameter groups into `decay_params` (`weight_decay=1e-4` for 2D/4D weights) and `no_decay_params` (`weight_decay=0.0` for 1D parameters, BatchNorm scales/biases, and linear/convolution biases).
  - Initialized `torch.optim.AdamW(optim_groups, lr=base_lr, fused=...)`.
- **Why it resolves the finding**:
  - Previously, `model.parameters()` was passed directly to `AdamW(..., weight_decay=1e-4)`. Applying L2 regularization / weight decay to BatchNorm affine weights ($\gamma$) and biases ($\beta$) decays $\gamma \to 0$ over prolonged training runs, collapsing signal propagation through deep residual blocks.
  - Excluding 1D parameters and biases from weight decay preserves BatchNorm scaling stability and signal variance across long training runs.
- **Verification evidence**:
  - `tests/test_wp_h09_sl_ckpt.py::test_zc093_adamw_weight_decay_parameter_groups`: Verified that all BatchNorm affine parameters and biases are placed in the `weight_decay=0.0` group.
- **Risks**: None.

---

## ID: ZC-094
- **Locus**: `python/train/train_supervised.py:524-537`
- **Severity**: High | **Section**: SL
- **Changes**:
  - In `evaluate()`, updated the `total_samples == 0` early return dict to include `"total_loss": 0.0` alongside `"policy_loss"`, `"wdl_loss"`, `"top1"`, `"top3"`, and `"entropy"`.
- **Why it resolves the finding**:
  - Previously, if validation DataLoader had 0 samples, `evaluate()` returned `{"policy_loss": 0.0, "wdl_loss": 0.0, "top1": 0.0, "top3": 0.0, "entropy": 0.0}`, completely omitting `"total_loss"`. The training loop's validation logging and checkpoint-selection checks (`val_metrics["total_loss"] < best_val_loss`) subsequently crashed with `KeyError: 'total_loss'`.
  - Returning the full metric schema populated with `0.0` prevents crashes and ensures schema consistency.
- **Verification evidence**:
  - `tests/test_wp_h09_sl_ckpt.py::test_zc094_evaluate_empty_dataset_has_total_loss`: Verified that `evaluate()` on an empty validation loader returns a dict containing `"total_loss": 0.0`.
- **Risks**: None.

---

## ID: ZC-095
- **Locus**: `python/common/quarantine.py:176-235`, `python/model/checkpoint_schema.py:158-175`, `python/model/checkpoint_registry.py:375-395, 560-580`, `python/train/train_supervised.py:1189-1195`, `python/train/train_rl.py:957-962`
- **Severity**: High | **Section**: CKPT / ART
- **Changes**:
  - In `QuarantineManager`, initialized `self.disqualified_hashes` containing the SHA-256 digests of all quarantined and disqualified checkpoints from `checkpoint_registry.json`, `quarantine_ledger.json`, and archive `manifest.json` files. Added helper `is_disqualified_hash()`.
  - In `validate_checkpoint_schema()`, computed SHA-256 for checkpoint files and asserted `not qm.is_disqualified_hash(file_sha)`.
  - In `verify_checkpoint_identity()`, recorded `source_status` when an artifact is matched by content hash to another path, and in `train_supervised.py` / `train_rl.py`, rejected loading if `status` or `source_status` is `"quarantined"` or `"disqualified"`.
  - In `validate_warm_start()`, asserted that warm-start override (`allow_unverified=True`) never permits copies matching quarantined or disqualified artifacts.
- **Why it resolves the finding**:
  - Previously, checkpoint quarantine checks verified file path strings (e.g. checking if the path was inside `quarantine/`), but copying a quarantined or disqualified checkpoint file to `models/custom.pt` bypassed the path check and allowed the contaminated model to load.
  - Verifying the file's SHA-256 hash against the set of known quarantined/disqualified artifact digests guarantees that copies of contaminated checkpoints are rejected regardless of where they are placed or renamed.
- **Verification evidence**:
  - `tests/test_wp_h09_sl_ckpt.py::test_zc095_checkpoint_loaders_reject_quarantined_copy`: Created a dummy checkpoint, registered it as quarantined, copied it to `models/custom.pt`, and verified that `QuarantineManager.is_disqualified_hash()` identifies the digest, `validate_checkpoint_schema` raises `CheckpointSchemaError`, and `verify_checkpoint_identity` tags `source_status="quarantined"`.
- **Risks**: None.

---

## ID: ZC-096
- **Locus**: `python/model/checkpoint_registry.py:195-265`
- **Severity**: High | **Section**: CKPT
- **Changes**:
  - In `upsert_registry_entry()`, removed content-hash-only matching (`elif entry_sha and rec.get("sha256") == entry_sha:`), matching entries strictly by `id` or normalized `file`/`path`.
  - Wrapped `upsert_registry_entry()` and `write_registry()` with `registry_lock(repo_root)` using `filelock.FileLock("docs/checkpoint_registry.json.lock")` cached per lock path to safely permit re-entrancy within a process while providing cross-process mutual exclusion.
- **Why it resolves the finding**:
  - Previously, `upsert_registry_entry()` read the registry without holding a process lock and only acquired a lock during the atomic write, enabling concurrent processes to interleave reads and writes, overwriting entries. In addition, matching on `entry_sha` alone caused distinct checkpoints sharing the same initial weights or content hash to overwrite unrelated entries.
  - Guarding the entire read-modify-write sequence with `FileLock` and matching strictly on `id` or `file`/`path` eliminates race conditions, torn JSON writes, and unintended entry overwrites.
- **Verification evidence**:
  - `tests/test_wp_h09_sl_ckpt.py::test_zc096_registry_upsert_does_not_match_on_hash_alone`: Verified that upserting a new entry with identical content hash but different id/path preserves both entries in `docs/checkpoint_registry.json`.
  - `tests/test_artifact_governance.py::test_upsert_registry_entry_inserts_and_updates`: Verified atomic upsert under re-entrant lock.
- **Risks**: None.

---

## ID: ZC-097
- **Locus**: `python/train/train_supervised.py:80-92`, `python/common/artifacts.py:278-315`
- **Severity**: High | **Section**: CKPT
- **Changes**:
  - In `_atomic_torch_save()` (`train_supervised.py`), changed `os.open(str(tmp_path), os.O_RDONLY)` to `os.open(str(tmp_path), os.O_RDWR)` before calling `os.fsync(fd)`.
  - Added `atomic_torch_save()` and `_atomic_torch_save()` to `python/common/artifacts.py` using `os.O_RDWR` and directory fsync for atomic, synchronous checkpoint writes across all artifact writers.
- **Why it resolves the finding**:
  - On Windows (and macOS), opening a file with `os.O_RDONLY` and calling `os.fsync()` fails with `[Errno 9] Bad file descriptor`, which was caught and suppressed in a debug log, causing disk synchronization to fail silently before rename.
  - Opening the file descriptor with `os.O_RDWR` permits `os.fsync()` to flush all buffers to disk reliably before `os.replace` on both Windows and POSIX.
- **Verification evidence**:
  - `tests/test_wp_h09_sl_ckpt.py::test_zc097_atomic_torch_save_fsync`: Executed `_atomic_torch_save()` and `atomic_torch_save()`, verifying successful file flush, sync, and atomic rename on Windows without `Bad file descriptor` errors.
- **Risks**: None.

---

## Test Verification Summary
- `tests/test_wp_h09_sl_ckpt.py`: 6 passed in 5.16s
- `tests/test_train_supervised.py`: 4 passed
- `tests/test_checkpoint_schema_and_modes.py`: 25 passed
- `tests/test_artifact_governance.py`: 12 passed
- `tests/test_quarantine_cleanup.py`: 5 passed
- `tests/test_supervised_pipeline_cli_coverage.py`: 6 passed
- `tests/test_supervised_remediation_regressions.py`: 21 passed
- Total: 79 tests passed without regression.
