"""WP3 regression tests (S03-F01): device:"auto" must resolve, not raise.

The CONFIG_REGISTRY declares system.device / system.train_device /
system.infer_device with ``choices=["auto","cuda","cpu"]`` and
``default="auto"``, and ``propagate_resolved_to_args`` writes an env /
config-file / preset "auto" verbatim onto ``args.device``. But
``resolve_device()`` — the field's own declared runtime_dest — raised
``ValueError`` for "auto", so persisting the DOCUMENTED DEFAULT choice via
``zeropawn config set device auto``, a preset, or ``ZEROPAWN_DEVICE=auto``
broke every consuming command (match / puzzles / search / uci).
"""

from __future__ import annotations

import pytest

from python.cli.common import resolve_device
from python.cli.config import CONFIG_REGISTRY, propagate_resolved_to_args, resolve_configuration
from python.cli.main import build_parser


def test_registry_declares_auto_default_and_choices():
    for key in ("system.device", "system.train_device", "system.infer_device"):
        cf = CONFIG_REGISTRY[key]
        assert cf.default == "auto"
        assert "auto" in cf.choices


def test_resolve_device_accepts_auto_as_probe():
    # "auto" is the documented default choice: it must take the auto-probe
    # path (cuda-if-available), not raise.
    assert resolve_device("auto") in ("cuda", "cpu")
    assert resolve_device("  AUTO  ") in ("cuda", "cpu")
    assert resolve_device("") in ("cuda", "cpu")
    assert resolve_device(None) in ("cuda", "cpu")


def test_resolve_device_still_rejects_unknown_values():
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_resolve_device_still_honours_explicit_cpu():
    assert resolve_device("cpu") == "cpu"


def test_propagated_env_auto_resolves_for_consuming_commands(monkeypatch):
    """End-to-end over the real 5-tier machinery: ZEROPAWN_DEVICE=auto lands
    on args.device via env-tier propagation, then the match/puzzles/search
    call pattern ``resolve_device(args.device)`` must succeed (pre-fix it
    raised "Invalid --device 'auto'")."""
    monkeypatch.setenv("ZEROPAWN_DEVICE", "auto")

    parser = build_parser()
    argv = ["match"]
    args = parser.parse_args(argv)
    assert hasattr(args, "device"), "match parser must expose --device"

    resolved = resolve_configuration(
        command_name="match",
        cli_args=args,
        config_path=None,
        raw_argv=argv,
    )
    propagate_resolved_to_args(resolved, args, parser=parser)
    assert args.device == "auto"

    # The exact consuming-command code path (commands_match.py / commands_puzzles.py).
    device = resolve_device(args.device)
    assert device in ("cuda", "cpu")
