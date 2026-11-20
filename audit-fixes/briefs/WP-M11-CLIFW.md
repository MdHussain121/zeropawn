# Brief for WP-M11-CLIFW

## ZC-227
- **Title**: `_is_explicitly_supplied` checks alias against canonical keys
- **Location**: ``python/cli/config.py:280-295``
- **Subsystem**: CLIFW
- **Details & Fix**: `_is_explicitly_supplied` checks alias against canonical keys. *Fix*: Check both alias and canonical keys.

## ZC-228
- **Title**: Wizard token builder drops negation flags for `default=True` options
- **Location**: ``python/cli/wizard.py:140-155``
- **Subsystem**: CLIFW
- **Details & Fix**: Wizard token builder drops negation flags for `default=True` options. *Fix*: Emit `--no-<flag>` when option is deselected.

## ZC-229
- **Title**: Invalid env var falls back to default, clobbering lower config file setting
- **Location**: ``python/cli/config.py:430-445``
- **Subsystem**: CLIFW
- **Details & Fix**: Invalid env var falls back to default, clobbering lower config file setting. *Fix*: Fall back to config file tier before defaulting.

## ZC-230
- **Title**: `resolve_configuration` with Namespace drops values when `raw_argv` is None
- **Location**: ``python/cli/config.py:510-522``
- **Subsystem**: CLIFW
- **Details & Fix**: `resolve_configuration` with Namespace drops values when `raw_argv` is None. *Fix*: Preserve Namespace keys when `raw_argv` is None.

## ZC-231
- **Title**: `SubprocessOutputBridge` stream reader closes log before stderr thread finishes
- **Location**: ``python/cli/output_context.py:180-195``
- **Subsystem**: CLIFW
- **Details & Fix**: `SubprocessOutputBridge` stream reader closes log file before stderr thread finishes. *Fix*: Join stderr reader thread before closing log file.

## ZC-262
- **Title**: `commands_models.py` lacks `safe_resolve` on custom download destination
- **Location**: ``python/cli/commands_models.py:586-589``
- **Subsystem**: DOCS
- **Details & Fix**: `commands_models.py` lacks `safe_resolve` on custom download destination. *Fix*: Validate custom path within approved directories.
