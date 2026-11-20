# Brief for WP-M12-CLICMD-ART

## ZC-232
- **Title**: `zeropawn eval reliability` falls back to hardcoded legacy paths
- **Location**: ``python/cli/commands_eval.py:280-295``
- **Subsystem**: CLICMD
- **Details & Fix**: `zeropawn eval reliability` falls back to hardcoded legacy paths. *Fix*: Resolve baseline weights from `checkpoint_registry.json`.

## ZC-233
- **Title**: KeyboardInterrupt in `commands_train.py` returns exit code 0 instead of 130
- **Location**: ``python/cli/commands_train.py:350-362``
- **Subsystem**: CLICMD
- **Details & Fix**: KeyboardInterrupt in `commands_train.py` returns exit code 0 instead of 130. *Fix*: Re-raise or exit with code 130.

## ZC-234
- **Title**: `zeropawn cleanup dry-run` creates `reports/` and writes report files
- **Location**: ``python/cli/commands_cleanup.py:85-98``
- **Subsystem**: CLICMD
- **Details & Fix**: `zeropawn cleanup dry-run` creates `reports/` and writes report files. *Fix*: Do not create directories or write files during dry-run.

## ZC-235
- **Title**: `QuarantineManager` verifies missing legacy baseline instead of current
- **Location**: ``python/common/quarantine.py:380-392``
- **Subsystem**: ART
- **Details & Fix**: `QuarantineManager` verifies missing legacy baseline instead of current designated baseline. *Fix*: Update baseline path in quarantine manager.

## ZC-237
- **Title**: `cleanup_buffer` deletes `meta.json` from active in-use buffers
- **Location**: ``python/common/cleanup.py:280-292``
- **Subsystem**: ART
- **Details & Fix**: `cleanup_buffer` deletes `meta.json` from active in-use buffers. *Fix*: Check for active process locks before deleting buffer metadata.
