"""WP4 regression tests: S03-F11 / S03-F14 / S04-F15 / S04-F17.

* S03-F11 — operation-registry "first existing data file" defaults must be
  resolved against REPO_ROOT at call time, never against the process CWD at
  import time.
* S03-F14 — get_available_checkpoints must read checkpoint scalars through the
  mmap-backed metadata peek instead of torch.load-ing every full state dict.
* S04-F15 — discover_checkpoints must apply the same quarantined/
  disqualified screen as common.get_available_checkpoints (ZC-010).
* S04-F17 — models listing/inspection must not repeatedly deserialize full
  checkpoints: discovery uses the metadata peek, and inspect/compare load each
  file exactly once.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from python.model.checkpoint_loader import peek_checkpoint_metadata  # noqa: E402


def _tiny_ckpt(path: Path, **scalars) -> Path:
    from python.model.chess_net import ChessNet

    net = ChessNet(num_blocks=2, num_filters=16)
    payload = {k: v.clone() for k, v in net.state_dict().items()}
    payload.update(scalars)
    torch.save(payload, path)
    return path


# ───────────────────────────── S03-F11 ─────────────────────────────


class TestS03F11CwdIndependentDefaults:
    def test_helpers_resolve_against_repo_root_from_foreign_cwd(self, tmp_path, monkeypatch):
        """A data/puzzles tree in the CWD must not leak into the resolved
        defaults; resolution is anchored to REPO_ROOT."""
        (tmp_path / "data" / "puzzles").mkdir(parents=True)
        (tmp_path / "data" / "puzzles" / "foreign.csv").write_text("x", encoding="utf-8")
        monkeypatch.chdir(tmp_path)

        from python.cli.operations import (
            default_build_input_pgn,
            default_filter_input_pgn,
            default_tactics_csv,
        )

        assert "foreign" not in default_tactics_csv()
        assert default_tactics_csv().startswith("data/puzzles/") or default_tactics_csv() == (
            "data/puzzles/lichess_puzzles_10000_1600_2800.csv"
        )
        # the PGN helpers return repo-relative spellings, never CWD-absolute ones
        assert not Path(default_filter_input_pgn()).is_absolute()
        assert not Path(default_build_input_pgn()).is_absolute()

    def test_subprocess_from_foreign_cwd_gets_repo_anchored_defaults(self, tmp_path):
        """Full-fidelity reproduction: a fresh interpreter started in a foreign
        CWD must not pick the foreign CWD's data files as registry defaults."""
        (tmp_path / "data" / "puzzles").mkdir(parents=True)
        (tmp_path / "data" / "puzzles" / "foreign.csv").write_text("x", encoding="utf-8")
        repo_root = Path(__file__).resolve().parents[1]
        code = (
            "import sys; sys.path.insert(0, r'%s'); "
            "from python.cli.operations import default_tactics_csv, default_filter_input_pgn; "
            "print(default_tactics_csv()); print(default_filter_input_pgn())" % repo_root
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        assert "foreign" not in proc.stdout

    def test_enrichment_applies_computed_defaults(self):
        from python.cli.operations import (
            OPERATIONS_REGISTRY,
            default_filter_input_pgn,
            enrich_operations_registry_from_parser,
        )

        enrich_operations_registry_from_parser()
        op = next(o for o in OPERATIONS_REGISTRY if o.id == "data_filter")
        arg = next(a for a in op.arguments if a.name == "input")
        assert arg.default == default_filter_input_pgn()


# ───────────────────────────── S03-F14 ─────────────────────────────


class TestS03F14MetadataPeek:
    def test_peek_reads_scalars_without_full_tensor_materialization(self, tmp_path):
        ckpt = _tiny_ckpt(tmp_path / "c.pt", step=7, num_blocks=2, num_filters=16)
        meta = peek_checkpoint_metadata(ckpt, keys=("step", "num_blocks", "num_filters"))
        assert meta == {"step": 7, "num_blocks": 2, "num_filters": 16}

    def test_peek_returns_empty_dict_for_dict_without_scalars(self, tmp_path):
        from python.model.chess_net import ChessNet

        net = ChessNet(num_blocks=2, num_filters=16)
        torch.save(net.state_dict(), tmp_path / "bare.pt")
        meta = peek_checkpoint_metadata(tmp_path / "bare.pt", keys=("step",))
        assert meta == {}

    def test_peek_returns_none_for_unreadable_file(self, tmp_path):
        bad = tmp_path / "corrupt.pt"
        bad.write_bytes(b"not a torch archive at all")
        assert peek_checkpoint_metadata(bad, keys=("step",)) is None

    def test_get_available_checkpoints_uses_mmap_backed_peek(self, tmp_path, monkeypatch):
        """The listing scan must go through peek_checkpoint_metadata (mmap
        scalars), not a full torch.load per discovered .pt (S03-F14)."""
        import python.cli.common as common_mod

        scan_dir = tmp_path / "scan"
        scan_dir.mkdir()
        _tiny_ckpt(scan_dir / "m.pt", step=7, num_blocks=2, num_filters=16)

        monkeypatch.setattr(common_mod, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            common_mod, "checkpoint_scan_dirs", lambda root: [scan_dir], raising=False
        )
        # no quarantine infrastructure in the sandbox: everything is clean
        from python.common import quarantine as q

        monkeypatch.setattr(
            q, "is_checkpoint_disqualified", lambda *a, **k: False, raising=False
        )

        full_loads = []
        real_load = torch.load

        def spy_load(*args, **kwargs):
            full_loads.append(kwargs.get("mmap", False))
            return real_load(*args, **kwargs)

        monkeypatch.setattr(torch, "load", spy_load)

        rows = common_mod.get_available_checkpoints()
        assert len(rows) == 1
        assert rows[0]["step"] == 7
        assert rows[0]["num_blocks"] == 2 and rows[0]["num_filters"] == 16
        # every torch.load issued by the scan requested mmap (no full reads)
        assert full_loads and all(full_loads), full_loads


# ───────────────────────────── S04-F15 ─────────────────────────────


class TestS04F15DiscoveryQuarantineScreen:
    def test_discover_checkpoints_hides_quarantined_artifacts(self, tmp_path, monkeypatch):
        import python.cli.models as models_mod

        scan_dir = tmp_path / "scan"
        scan_dir.mkdir()
        _tiny_ckpt(scan_dir / "good.pt", step=5)
        _tiny_ckpt(scan_dir / "bad.pt", step=6)

        monkeypatch.setattr(models_mod, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            models_mod, "get_checkpoint_directories", lambda: [scan_dir], raising=False
        )
        from python.common import quarantine as q

        def fake_disqualified(p, repo_root=None):
            return p.name == "bad.pt"

        monkeypatch.setattr(
            q, "is_checkpoint_disqualified", fake_disqualified, raising=False
        )

        rows = models_mod.discover_checkpoints()
        names = [r["name"] for r in rows]
        assert "good.pt" in names
        assert "bad.pt" not in names


# ───────────────────────────── S04-F17 ─────────────────────────────


class TestS04F17SingleLoad:
    def test_discover_checkpoints_does_not_fully_load_checkpoints(self, tmp_path, monkeypatch):
        import python.cli.models as models_mod

        scan_dir = tmp_path / "scan"
        scan_dir.mkdir()
        _tiny_ckpt(scan_dir / "m.pt", step=5, num_blocks=2, num_filters=16)

        monkeypatch.setattr(models_mod, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(
            models_mod, "get_checkpoint_directories", lambda: [scan_dir], raising=False
        )
        from python.common import quarantine as q

        monkeypatch.setattr(
            q, "is_checkpoint_disqualified", lambda *a, **k: False, raising=False
        )

        full_loads = []
        real_load = torch.load

        def spy_load(*args, **kwargs):
            full_loads.append(kwargs.get("mmap", False))
            return real_load(*args, **kwargs)

        monkeypatch.setattr(torch, "load", spy_load)

        rows = models_mod.discover_checkpoints()
        assert len(rows) == 1
        assert rows[0]["step"] == 5
        assert rows[0]["is_valid"] is True
        assert full_loads and all(full_loads), full_loads

    def test_inspect_model_loads_file_exactly_once(self, tmp_path, monkeypatch, capsys):
        import python.cli.models as models_mod

        ckpt = _tiny_ckpt(tmp_path / "m.pt", step=3)
        calls = []
        real_load = torch.load

        def counting_load(*args, **kwargs):
            calls.append(args)
            return real_load(*args, **kwargs)

        monkeypatch.setattr(torch, "load", counting_load)
        rc = models_mod.inspect_model(ckpt)
        assert rc == 0
        assert len(calls) == 1, f"expected exactly one torch.load, got {len(calls)}"

    def test_compare_models_loads_each_file_exactly_once(self, tmp_path, monkeypatch):
        import python.cli.models as models_mod

        a = _tiny_ckpt(tmp_path / "a.pt", step=3)
        b = _tiny_ckpt(tmp_path / "b.pt", step=9)
        calls = []
        real_load = torch.load

        def counting_load(*args, **kwargs):
            calls.append(Path(str(args[0])).name)
            return real_load(*args, **kwargs)

        monkeypatch.setattr(torch, "load", counting_load)
        rc = models_mod.compare_models(a, b)
        assert rc == 0
        assert sorted(calls) == ["a.pt", "b.pt"], calls

    def test_inspect_model_rejects_missing_and_invalid(self, tmp_path):
        import python.cli.models as models_mod

        assert models_mod.inspect_model(tmp_path / "missing.pt") == 1
        bad = tmp_path / "bad.txt"
        bad.write_text("x", encoding="utf-8")
        assert models_mod.inspect_model(bad) == 1
