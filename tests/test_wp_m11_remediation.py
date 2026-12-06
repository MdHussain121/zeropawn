"""Comprehensive regression test suite for WP-M11-CLIFW remediation.

Tests remediations for:
- ZC-227: `_is_explicitly_supplied` checks alias against canonical keys
- ZC-228: Wizard token builder drops negation flags for `default=True` options
- ZC-229: Invalid env var falls back to default, clobbering lower config file setting
- ZC-230: `resolve_configuration` with Namespace drops values when `raw_argv` is None
- ZC-231: `SubprocessOutputBridge` stream reader closes log before stderr thread finishes
- ZC-262: `commands_models.py` lacks `safe_resolve` on custom download destination
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from python.cli.commands_models import run_models_download
from python.cli.config import (
    CONFIG_REGISTRY,
    _is_explicitly_supplied,
    is_explicitly_supplied,
    resolve_configuration,
)
from python.cli.operations import OpArgument, OperationDef, get_operation_by_id
from python.cli.output_context import (
    OutputContext,
    OutputMode,
    SubprocessOutputBridge,
)
from python.cli.wizard import build_preset_tokens, enter_custom_arguments_mode


# ==============================================================================
# ZC-227: _is_explicitly_supplied checks alias against canonical keys
# ==============================================================================
class TestZC227ExplicitlySuppliedAliasAndCanonical:
    """ZC-227: Verify _is_explicitly_supplied checks both alias and canonical keys."""

    def test_explicit_keys_collection_by_alias_and_canonical(self):
        # 1. Provide canonical key in explicit set, query by alias
        explicit_set = {"training.batch_size"}
        assert _is_explicitly_supplied("batch_size", explicit_keys=explicit_set) is True
        assert _is_explicitly_supplied("training.batch_size", explicit_keys=explicit_set) is True
        assert is_explicitly_supplied("batch_size", explicit_keys=explicit_set) is True

        # 2. Provide alias in explicit set, query by canonical key
        explicit_set_alias = {"batch_size"}
        assert _is_explicitly_supplied("training.batch_size", explicit_keys=explicit_set_alias) is True
        assert _is_explicitly_supplied("batch_size", explicit_keys=explicit_set_alias) is True

        # 3. Neither present
        assert _is_explicitly_supplied("training.max_hours", explicit_keys=explicit_set_alias) is False
        assert _is_explicitly_supplied("max_hours", explicit_keys=explicit_set_alias) is False

    def test_namespace_explicit_args_by_alias_and_canonical(self):
        # Namespace tracking _explicit_args
        ns = argparse.Namespace(batch_size=1024)
        setattr(ns, "_explicit_args", {"batch_size"})

        assert _is_explicitly_supplied("batch_size", cli_args=ns) is True
        assert _is_explicitly_supplied("training.batch_size", cli_args=ns) is True

        # When _explicit_args has canonical key
        ns_canon = argparse.Namespace(training_batch_size=1024)
        setattr(ns_canon, "_explicit_args", {"training.batch_size"})
        assert _is_explicitly_supplied("batch_size", cli_args=ns_canon) is True
        assert _is_explicitly_supplied("training.batch_size", cli_args=ns_canon) is True

    def test_raw_argv_tokens_by_alias_and_canonical(self):
        argv = ["train", "--batch-size=256"]
        assert _is_explicitly_supplied("batch_size", raw_argv=argv) is True
        assert _is_explicitly_supplied("training.batch_size", raw_argv=argv) is True

        # Canonical dash format in raw argv
        argv_canon = ["train", "--training-batch-size=256"]
        assert _is_explicitly_supplied("batch_size", raw_argv=argv_canon) is True
        assert _is_explicitly_supplied("training.batch_size", raw_argv=argv_canon) is True

    def test_resolved_config_provenance_by_alias_and_canonical(self):
        resolved = resolve_configuration(cli_args={"batch_size": 256})
        # Check method on ResolvedConfiguration
        assert resolved.is_explicitly_supplied("batch_size") is True
        assert resolved.is_explicitly_supplied("training.batch_size") is True

        # Check function passing resolved config
        assert _is_explicitly_supplied("batch_size", resolved=resolved) is True
        assert _is_explicitly_supplied("training.batch_size", resolved=resolved) is True

    def test_cli_args_attribute_fallback(self):
        # When checking a raw namespace with values differing from default
        ns = argparse.Namespace(max_hours=10.0)
        assert _is_explicitly_supplied("max_hours", cli_args=ns, default_val=72.0) is True
        assert _is_explicitly_supplied("training.max_hours", cli_args=ns, default_val=72.0) is True

        # Matching default
        ns_def = argparse.Namespace(max_hours=72.0)
        assert _is_explicitly_supplied("max_hours", cli_args=ns_def, default_val=72.0) is False
        assert _is_explicitly_supplied("training.max_hours", cli_args=ns_def, default_val=72.0) is False


# ==============================================================================
# ZC-228: Wizard token builder drops negation flags for default=True options
# ==============================================================================
class TestZC228WizardNegationFlags:
    """ZC-228: Verify wizard token builder emits --no-<flag> when default=True options are deselected."""

    def test_build_preset_tokens_emits_no_flag_for_default_true(self):
        op = get_operation_by_id("train_verify")
        assert op is not None
        # Verify argument has default=True
        verify_arg = next(a for a in op.arguments if a.name == "verify")
        assert verify_arg.default is True
        assert verify_arg.flag == "--verify"

        # Deselect: set verify to False
        params = {"verify": False}
        tokens, note = build_preset_tokens(op, params, selected_model=None)
        assert "--no-verify" in tokens
        assert "--verify" not in tokens

    def test_build_preset_tokens_omits_flag_when_default_true_kept(self):
        # S03-F03 remediation note: models_export.weights_only previously
        # carried a registry default of True while its parser flag is
        # store_true (parser default False) — that inverted default was
        # corrected to False, so this default=True ZC-228 pin moved to
        # data_relabel.policy_targets (whose parser declares default=True
        # explicitly).
        op = get_operation_by_id("data_relabel")
        assert op is not None
        # policy_targets has default=True, required=False
        arg = next(a for a in op.arguments if a.name == "policy_targets")
        assert arg.default is True
        assert arg.required is False

        # When kept at default True, neither --policy-targets nor
        # --no-policy-targets is emitted
        params = {"policy_targets": True}
        tokens, note = build_preset_tokens(op, params, selected_model=None)
        assert "--no-policy-targets" not in tokens
        assert "--policy-targets" not in tokens

        # When deselected (False), --no-policy-targets is emitted
        params_desel = {"policy_targets": False}
        tokens_desel, _ = build_preset_tokens(op, params_desel, selected_model=None)
        assert "--no-policy-targets" in tokens_desel

    def test_build_preset_tokens_emits_positive_flag_for_default_false(self):
        op = get_operation_by_id("data_download")
        assert op is not None
        info_arg = next(a for a in op.arguments if a.name == "info")
        assert info_arg.default is False

        # Set to True
        params = {"info": True}
        tokens, note = build_preset_tokens(op, params, selected_model=None)
        assert "--info" in tokens
        assert "--no-info" not in tokens

    def test_edit_arguments_dialog_parses_negation_flags(self, monkeypatch):
        op = get_operation_by_id("train_verify")
        assert op is not None
        current_params = {"verify": True}

        # Simulate user typing "--no-verify"
        monkeypatch.setattr("python.cli.wizard.console.input", lambda *args, **kwargs: "--no-verify")
        monkeypatch.setattr("python.cli.wizard.wait_for_enter", lambda *args, **kwargs: None)

        updated = enter_custom_arguments_mode(op, current_params)
        assert updated is not None
        assert updated["verify"] is False


# ==============================================================================
# ZC-229: Invalid env var falls back to default, clobbering lower config file setting
# ==============================================================================
class TestZC229InvalidEnvVarFallback:
    """ZC-229: Verify invalid env var falls back to config file setting before defaulting."""

    def test_invalid_env_var_preserves_config_file_setting(self, tmp_path, monkeypatch, capfd):
        # Create a config file with a valid custom setting
        cfg_file = tmp_path / "zeropawn_custom.json"
        cfg_file.write_text(json.dumps({"eval.games": 35}), encoding="utf-8")

        # Set an invalid environment variable
        monkeypatch.setenv("ZEROPAWN_EVAL_GAMES", "not_a_valid_integer")

        resolved = resolve_configuration(
            command_name="match",
            config_path=cfg_file,
            raw_argv=["match", "run"],
        )

        rec = resolved.get_record("eval.games")
        assert rec is not None
        # Must preserve the config file setting 35, NOT clobber to default 100
        assert rec.effective_value == 35
        assert rec.source == "config_file"
        assert rec.is_override is True

        err = capfd.readouterr().err
        assert "eval.games" in err
        assert "not_a_valid_integer" in err

    def test_invalid_env_var_without_config_file_falls_back_to_default(self, tmp_path, monkeypatch, capfd):
        # Empty config file
        cfg_file = tmp_path / "empty.json"
        cfg_file.write_text(json.dumps({}), encoding="utf-8")

        monkeypatch.setenv("ZEROPAWN_EVAL_GAMES", "corrupted_val")

        resolved = resolve_configuration(
            command_name="match",
            config_path=cfg_file,
            raw_argv=["match", "run"],
        )

        rec = resolved.get_record("eval.games")
        assert rec is not None
        assert rec.effective_value == CONFIG_REGISTRY["eval.games"].default
        assert rec.source == "default"
        assert rec.is_override is False

        err = capfd.readouterr().err
        assert "eval.games" in err
        assert "corrupted_val" in err

    def test_invalid_env_var_preserves_preset_setting(self, tmp_path, monkeypatch, capfd):
        cfg_file = tmp_path / "empty.json"
        cfg_file.write_text(json.dumps({}), encoding="utf-8")

        preset = {"parameters": {"eval.games": 42}}
        monkeypatch.setenv("ZEROPAWN_EVAL_GAMES", "garbage_input")

        resolved = resolve_configuration(
            command_name="match",
            preset_dict=preset,
            config_path=cfg_file,
            raw_argv=["match", "run"],
        )

        rec = resolved.get_record("eval.games")
        assert rec is not None
        assert rec.effective_value == 42
        assert rec.source == "preset"


# ==============================================================================
# ZC-230: resolve_configuration with Namespace drops values when raw_argv is None
# ==============================================================================
class TestZC230NamespacePreservedWhenRawArgvNone:
    """ZC-230: Verify resolve_configuration preserves Namespace keys when raw_argv is None."""

    def test_namespace_values_preserved_when_raw_argv_is_none(self):
        ns = argparse.Namespace(batch_size=256, lr=0.0005)
        resolved = resolve_configuration(cli_args=ns, raw_argv=None)

        rec_batch = resolved.get_record("training.batch_size")
        assert rec_batch is not None
        assert rec_batch.effective_value == 256
        assert rec_batch.source == "cli"
        assert rec_batch.is_override is True

        rec_lr = resolved.get_record("training.lr")
        assert rec_lr is not None
        assert rec_lr.effective_value == 0.0005
        assert rec_lr.source == "cli"

    def test_dict_and_namespace_parity_when_raw_argv_is_none(self):
        ns = argparse.Namespace(max_hours=12.5)
        resolved_ns = resolve_configuration(cli_args=ns, raw_argv=None)

        dct = {"max_hours": 12.5}
        resolved_dct = resolve_configuration(cli_args=dct, raw_argv=None)

        assert resolved_ns.get("max_hours") == resolved_dct.get("max_hours") == 12.5
        assert resolved_ns.get_record("max_hours").source == resolved_dct.get_record("max_hours").source == "cli"

    def test_explicitly_empty_raw_argv_does_not_override_lower_tiers(self, tmp_path):
        # When raw_argv is passed as an empty list [], it means CLI had no flags passed.
        # Parser defaults on the namespace should not override config file values.
        cfg_file = tmp_path / "cfg.json"
        cfg_file.write_text(json.dumps({"training.batch_size": 1024}), encoding="utf-8")

        ns = argparse.Namespace(batch_size=512)  # default parser value
        resolved = resolve_configuration(cli_args=ns, raw_argv=[], config_path=cfg_file)

        rec = resolved.get_record("training.batch_size")
        assert rec.effective_value == 1024
        assert rec.source == "config_file"


# ==============================================================================
# ZC-231: SubprocessOutputBridge stream reader closes log before stderr finishes
# ==============================================================================
class TestZC231SubprocessOutputBridgeStderrThreadJoin:
    """ZC-231: Verify SubprocessOutputBridge joins stderr reader thread before closing log file."""

    def test_stderr_reader_completes_before_log_closed(self, tmp_path):
        log_file = tmp_path / "bridge.log"
        output_ctx = OutputContext(mode=OutputMode.PLAIN)

        # Run a python command that outputs to both stdout and stderr with deliberate timing:
        # stdout finishes quickly, stderr writes slightly later.
        python_code = (
            "import sys, time; "
            "sys.stdout.write('stdout_line_1\\n'); sys.stdout.flush(); "
            "time.sleep(0.05); "
            "sys.stderr.write('stderr_line_1\\n'); sys.stderr.flush(); "
            "time.sleep(0.05); "
            "sys.stderr.write('stderr_line_2\\n'); sys.stderr.flush()"
        )
        cmd = [sys.executable, "-c", python_code]

        bridge = SubprocessOutputBridge(
            cmd=cmd,
            op_name="test_bridge",
            output_context=output_ctx,
            log_path=log_file,
        )

        exit_code = bridge.run(timeout=5.0)
        assert exit_code == 0

        # Verify the log file received ALL stdout and stderr lines
        assert log_file.is_file()
        log_content = log_file.read_text(encoding="utf-8")
        assert "stdout_line_1" in log_content
        assert "stderr_line_1" in log_content
        assert "stderr_line_2" in log_content

    def test_threads_joined_on_exception_and_log_closed_cleanly(self, tmp_path):
        log_file = tmp_path / "bridge_exc.log"
        output_ctx = OutputContext(mode=OutputMode.PLAIN)

        # A process that sleeps indefinitely so run() raises TimeoutExpired
        python_code = "import sys, time; sys.stderr.write('before_timeout\\n'); sys.stderr.flush(); time.sleep(10)"
        cmd = [sys.executable, "-c", python_code]

        bridge = SubprocessOutputBridge(
            cmd=cmd,
            op_name="test_timeout",
            output_context=output_ctx,
            log_path=log_file,
        )

        with pytest.raises(Exception):
            bridge.run(timeout=0.2)

        # Ensure threads were joined and file closed without errors
        assert bridge.stderr_thread is not None
        assert not bridge.stderr_thread.is_alive()
        assert bridge.stdout_thread is not None
        assert not bridge.stdout_thread.is_alive()

        assert log_file.is_file()
        assert "before_timeout" in log_file.read_text(encoding="utf-8")


# ==============================================================================
# ZC-262: commands_models.py lacks safe_resolve on custom download destination
# ==============================================================================
class TestZC262ModelsDownloadSafeResolve:
    """ZC-262: Verify commands_models.py rejects custom output paths escaping allowed directories."""

    def test_escaping_path_rejected(self, capsys):
        args = argparse.Namespace(
            model="finetuned",
            output="../../escaped_model.pt",
            verify_only=False,
            url=None,
            allow_superseded=False,
        )
        ret = run_models_download(args)
        assert ret == 1

        captured = capsys.readouterr()
        # Verify safe_resolve rejected the escaping path
        assert "Invalid download destination" in captured.out or "escapes allowed" in captured.out

    def test_nul_byte_path_rejected(self, capsys):
        args = argparse.Namespace(
            model="finetuned",
            output="checkpoints/model\x00bad.pt",
            verify_only=False,
            url=None,
            allow_superseded=False,
        )
        ret = run_models_download(args)
        assert ret == 1

        captured = capsys.readouterr()
        assert "Invalid download destination" in captured.out or "NUL byte" in captured.out

    def test_valid_custom_destination_accepted(self, tmp_path, monkeypatch, capsys):
        """A custom destination inside the temp dir passes safe_resolve (ZC-262)
        and the verify path runs against the file at that destination.

        (Audit 2026-11-28 W10 §d NBT-2: this test previously asserted nothing.)
        """
        import hashlib

        content = b"ZeroPawn custom-destination probe checkpoint"
        valid_dest = tmp_path / "my_custom_model.pt"
        valid_dest.write_bytes(content)
        expected_sha = hashlib.sha256(content).hexdigest().upper()

        # Deterministic single-entry catalog: no network, no release artifacts.
        fake_spec = {
            "name": "Probe Model",
            "filename": "probe_model.pt",
            "sha256": expected_sha,
            "lineage_note": "test probe",
            "registry_id": "probe",
            "registry_status": "verified",
            "designated": True,
        }
        monkeypatch.setattr(
            "python.cli.commands_models.build_model_catalog",
            lambda: {"finetuned": fake_spec},
        )

        args = argparse.Namespace(
            model="finetuned",
            output=str(valid_dest),
            verify_only=True,  # verify_only verifies the local file, no download
            url=None,
            allow_superseded=False,
        )

        ret = run_models_download(args)
        assert ret == 0

        captured = capsys.readouterr()
        # The rich console wraps long lines, so compare whitespace-stripped text.
        flat = "".join(captured.out.split())
        assert "Invaliddownloaddestination" not in flat
        assert valid_dest.name in flat, "verify must run against the custom destination"
        assert "ChecksumVerified" in flat
        assert expected_sha in flat
