# WP-M11-CLIFW Audit Remediation Report

## Package Summary
- **Work Package**: WP-M11-CLIFW
- **Subsystem**: CLIFW (CLI Framework), DOCS
- **Issues Remediated**:
  - **ZC-227** (CLIFW-04): `_is_explicitly_supplied` checks alias against canonical keys
  - **ZC-228** (CLIFW-07): Wizard token builder drops negation flags for `default=True` options
  - **ZC-229** (CLIFW-08): Invalid env var falls back to default, clobbering lower config file setting
  - **ZC-230** (CLIFW-09): `resolve_configuration` with Namespace drops values when `raw_argv` is None
  - **ZC-231** (CLIFW-10): `SubprocessOutputBridge` stream reader closes log before stderr thread finishes
  - **ZC-262** (DOCS-09): `commands_models.py` lacks `safe_resolve` on custom download destination
- **Files Touched**:
  - `python/cli/config.py`
  - `python/cli/wizard.py`
  - `python/cli/output_context.py`
  - `python/cli/commands_models.py`
  - `tests/test_wp_m11_remediation.py`

---

## Detailed Issue Analysis & Remediation

### ZC-227: `_is_explicitly_supplied` checks alias against canonical keys
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: CLIFW (CLIFW-04)
- **Locus**: `python/cli/config.py:1015-1025, 1335-1395`
- **Root Cause**: Configuration provenance checks looking up explicit supply by alias failed when matching against canonical keys in registry dictionaries or `_explicit_args` sets (and conversely, querying canonical keys failed when callers stored aliases). Because canonical keys contain domain dots (e.g. `training.batch_size`) while CLI destination names are flattened aliases (`batch_size`), naive membership checks failed to match.
- **Fix**:
  - Added `is_explicitly_supplied(self, key_or_alias: str) -> bool` method to `ResolvedConfiguration` that resolves both canonical keys and aliases through `get_record(key_or_alias)` and verifies `rec.source == "cli"`.
  - Added module-level helper `_is_explicitly_supplied(key_or_alias, explicit_keys=..., cli_args=..., raw_argv=..., resolved=..., default_val=...)` in `python/cli/config.py` (and aliased `is_explicitly_supplied`). It maps any key or alias to both canonical (`cf.key`) and alias (`cf.alias`) representations, checking both against `explicit_keys` collections, namespace `_explicit_args`, raw argv tokens (`--<alias>` and `--<canon_key>`), `ResolvedConfiguration` records, and fallback namespace attributes.
- **Verification Evidence**:
  - `tests/test_wp_m11_remediation.py::TestZC227ExplicitlySuppliedAliasAndCanonical` passes with 5 comprehensive tests:
    - `test_explicit_keys_collection_by_alias_and_canonical`
    - `test_namespace_explicit_args_by_alias_and_canonical`
    - `test_raw_argv_tokens_by_alias_and_canonical`
    - `test_resolved_config_provenance_by_alias_and_canonical`
    - `test_cli_args_attribute_fallback`
- **Risks**: None.

---

### ZC-228: Wizard token builder drops negation flags for `default=True` options
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: CLIFW (CLIFW-07)
- **Locus**: `python/cli/wizard.py:77-83, 305-312, 495-540`
- **Root Cause**: In `build_preset_tokens()` and the interactive preview/execution token builder in `run_configuration_wizard()`, boolean options were checked with `if val: arg_list.append(a.flag)`. When an option defaulted to `True` (such as `--verify` or `--weights-only`) and the user deselected it (`val = False`), `val != a.default` evaluated to `True`, but `if val:` evaluated to `False`. As a result, no token was emitted, causing the command to silently revert to `True` default at execution time.
- **Fix**:
  - In `build_preset_tokens()` and `run_configuration_wizard()`: when `a.type == "bool"` and `not val`, emit the negation flag `--no-<flag>` (or strip leading `no-` if the positive flag was inverted).
  - In `enter_custom_arguments_mode()`: added `neg_to_arg` mapping to recognize `--no-<flag>` tokens and set the boolean parameter to `False`.
- **Verification Evidence**:
  - `tests/test_wp_m11_remediation.py::TestZC228WizardNegationFlags` passes with 4 tests:
    - `test_build_preset_tokens_emits_no_flag_for_default_true`
    - `test_build_preset_tokens_omits_flag_when_default_true_kept`
    - `test_build_preset_tokens_emits_positive_flag_for_default_false`
    - `test_edit_arguments_dialog_parses_negation_flags`
- **Risks**: None.

---

### ZC-229: Invalid env var falls back to default, clobbering lower config file setting
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: CLIFW (CLIFW-08)
- **Locus**: `python/cli/config.py:1135-1160, 1590-1610`
- **Root Cause**: In `resolve_configuration()`, `_coerce_tier_value()` was called unconditionally on environment variables. On validation failure (e.g. non-integer passed to `ZEROPAWN_EVAL_GAMES`), `_coerce_tier_value()` emitted a warning and returned `cf.default`. In `resolve_configuration()`, this returned default replaced `effective_val`, setting `source = "env"` and `is_override = True`, clobbering lower-tier settings from configuration files (`zeropawn.json` / `configs/config.json`) or presets.
- **Fix**:
  - Updated `_coerce_tier_value()` to accept an optional `fallback` parameter (defaulting to sentinel `_USE_DEFAULT`).
  - In `resolve_configuration()` Tier 2 evaluation, validated `env_val` via `cf.validate(env_val)`. If validation fails, `emit_config_warning()` emits the standard CFG-01 warning naming the field and invalid value, but does not overwrite `effective_val`, `source`, or `is_override`. This preserves lower-tier settings (from config file or preset) before falling back to default.
- **Verification Evidence**:
  - `tests/test_wp_m11_remediation.py::TestZC229InvalidEnvVarFallback` passes with 3 tests:
    - `test_invalid_env_var_preserves_config_file_setting`
    - `test_invalid_env_var_without_config_file_falls_back_to_default`
    - `test_invalid_env_var_preserves_preset_setting`
- **Risks**: None.

---

### ZC-230: `resolve_configuration` with Namespace drops values when `raw_argv` is None
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: CLIFW (CLIFW-09)
- **Locus**: `python/cli/config.py:1640-1655`
- **Root Cause**: In `resolve_configuration()`, Tier 1 detection was guarded by `if explicit_flags:` (which required parsed argv tokens from `raw_argv` or `_raw_argv`), followed by `elif not is_cli_namespace and cli_dict:`. When `cli_args` was an `argparse.Namespace` constructed programmatically or in test harnesses and `raw_argv` was `None`, `explicit_flags` was empty and `not is_cli_namespace` was `False`. Consequently, Tier 1 was skipped entirely, silently dropping all values on the Namespace.
- **Fix**:
  - Changed condition to `elif raw_argv is None and cli_dict:`, covering both dictionaries and Namespaces when `raw_argv` is `None`.
  - When `cli_args` is a Namespace with `_explicit_args`, filters by explicit attributes; otherwise preserves non-default/explicit candidate attributes from `cli_dict`.
  - Preserves intended behavior when `raw_argv=[]` (explicitly empty CLI argument list from a command line): in that case `raw_argv is not None`, so parser defaults do not overwrite lower config file tiers.
- **Verification Evidence**:
  - `tests/test_wp_m11_remediation.py::TestZC230NamespacePreservedWhenRawArgvNone` passes with 3 tests:
    - `test_namespace_values_preserved_when_raw_argv_is_none`
    - `test_dict_and_namespace_parity_when_raw_argv_is_none`
    - `test_explicitly_empty_raw_argv_does_not_override_lower_tiers`
- **Risks**: None.

---

### ZC-231: `SubprocessOutputBridge` stream reader closes log before stderr thread finishes
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: CLIFW (CLIFW-10)
- **Locus**: `python/cli/output_context.py:410-530`
- **Root Cause**: In `SubprocessOutputBridge`, `_stream_reader()` was executed concurrently on two threads (`stdout_thread` and `stderr_thread`), both writing to a shared log file `log_fp`. `_stream_reader()` contained `finally: if log_fp: log_fp.close()`. When stdout completed before stderr (common when child processes write error messages or shutdown diagnostics), the stdout thread closed `log_fp` while `stderr_thread` was still running. Subsequent writes by the stderr thread raised `ValueError: I/O operation on closed file` or dropped stderr logs.
- **Fix**:
  - Removed `log_fp.close()` from `_stream_reader()`, leaving log file lifecycle strictly with the parent bridge runner.
  - Guarded log writes with thread lock and `if not log_fp.closed:`.
  - In `SubprocessOutputBridge.run()`, ensured in `finally:` that both `stdout_thread` and `stderr_thread` are joined before `log_fp.close()` is called (even during timeouts or cancellation exceptions).
- **Verification Evidence**:
  - `tests/test_wp_m11_remediation.py::TestZC231SubprocessOutputBridgeStderrThreadJoin` passes with 2 tests:
    - `test_stderr_reader_completes_before_log_closed` (verifies all stdout and delayed stderr lines are captured in log file)
    - `test_threads_joined_on_exception_and_log_closed_cleanly` (verifies threads terminate and join cleanly on timeout without closed-file exceptions)
- **Risks**: None.

---

### ZC-262: `commands_models.py` lacks `safe_resolve` on custom download destination
- **Severity**: Medium
- **Confidence**: CONFIRMED
- **Status**: FIXED
- **Subsystem**: DOCS (DOCS-09)
- **Locus**: `python/cli/commands_models.py:14, 590-600`
- **Root Cause**: In `run_models_download()`, custom download destination passed via `--output` was resolved via raw `Path(custom_output).resolve()` without validating that the path remained within allowed repository or system directories. Path traversal tokens (e.g. `../../outside.pt`) or NUL bytes were accepted without check.
- **Fix**:
  - Imported `safe_resolve` from `python.cli.common`.
  - Wrapped `custom_output` resolution in `safe_resolve(custom_output)`.
  - On `(ValueError, OSError)` indicating path traversal or NUL byte injection, outputs diagnostic message and returns exit code 1.
- **Verification Evidence**:
  - `tests/test_wp_m11_remediation.py::TestZC262ModelsDownloadSafeResolve` passes with 3 tests:
    - `test_escaping_path_rejected`
    - `test_nul_byte_path_rejected`
    - `test_valid_custom_destination_accepted`
- **Risks**: None.

---

## Verification & Test Results
- **Pytest**: `python -m pytest tests/test_wp_m11_remediation.py -v`
  - 20 passed in 3.39s (100% pass rate).
- **Linter**: `ruff check python/cli/ tests/test_wp_m11_remediation.py`
  - All checks passed (zero warnings or errors).
- **Regressions**: Existing suites `tests/test_output_context.py` and `tests/test_model_acquisition.py` pass cleanly.
