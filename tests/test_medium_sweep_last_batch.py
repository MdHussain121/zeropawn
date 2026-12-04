"""Medium sweep (final batch): ZC-106 and ZC-130 regressions."""

from __future__ import annotations

import argparse

from python.hardware.recommender import recommend_configuration
from python.hardware.detector import HardwareInfo


def _cpu_only_hw(cores: int) -> HardwareInfo:
    return HardwareInfo(
        os_name="Linux",
        os_release="6.8.0",
        os_arch="x86_64",
        python_version="3.12.0",
        pytorch_version="2.13.0+cpu",
        cuda_available=False,
        cuda_runtime_version=None,
        gpu_count=0,
        gpu_name="None",
        gpu_compute_capability=None,
        gpu_total_vram_mb=0.0,
        gpu_free_vram_mb=0.0,
        cpu_physical_cores=cores,
        cpu_logical_threads=cores * 2,
        cpu_is_hybrid=False,
        cpu_p_cores=cores,
        cpu_e_cores=0,
        system_total_ram_gb=16.0,
        system_available_ram_gb=10.0,
        native_cpp_available=True,
    )


def test_zc130_single_physical_core_does_not_get_two_workers():
    rec = recommend_configuration(_cpu_only_hw(1))
    assert rec.concurrency == 1  # old floor: 2 workers on one core


def test_zc130_multi_core_cpu_still_scales():
    rec = recommend_configuration(_cpu_only_hw(8))
    assert rec.concurrency == 7


def test_zc106_data_relabel_forwards_hash_mb(tmp_path, monkeypatch):
    import python.cli.commands_data as cd
    import python.data.stockfish_eval as se

    captured: dict[str, object] = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(se, "generate_value_targets_for_dataset", fake_generate)

    args = argparse.Namespace(
        data_dir=str(tmp_path),
        max_samples=None,
        blend_weight=0.5,
        stockfish=None,
        nodes=1000,
        threads=1,
        multipv=1,
        no_wdl=False,
        policy_targets=False,
        policy_temperature=100.0,
        hash_mb=256,
    )
    assert cd.run_data_relabel(args) == 0
    assert captured["hash_mb"] == 256
