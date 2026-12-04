"""Hardware detection and system capability discovery for ZeroPawn."""

from __future__ import annotations

import dataclasses
from pathlib import Path
import platform
import re
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import psutil


@dataclasses.dataclass
class HardwareInfo:
    """Structured hardware and environment information."""

    os_name: str
    os_release: str
    os_arch: str
    python_version: str
    pytorch_version: str
    cuda_available: bool
    cuda_runtime_version: Optional[str] = None
    cuda_driver_version: Optional[str] = None
    gpu_count: int = 0
    gpu_name: str = "None"
    gpu_compute_capability: Optional[Tuple[int, int]] = None
    gpu_total_vram_mb: float = 0.0
    gpu_free_vram_mb: float = 0.0
    gpu_power_draw_w: Optional[float] = None
    gpu_temp_c: Optional[float] = None
    gpu_throttle_reasons: Optional[str] = None
    cpu_physical_cores: int = 1
    cpu_logical_threads: int = 1
    cpu_is_hybrid: bool = False
    cpu_p_cores: Optional[int] = None
    cpu_e_cores: Optional[int] = None
    system_total_ram_gb: float = 0.0
    system_available_ram_gb: float = 0.0
    native_cpp_available: bool = False
    native_cpp_version: str = "N/A"
    native_cpp_path: str = "N/A"

    @property
    def bf16_supported(self) -> bool:
        if not self.cuda_available or not self.gpu_compute_capability:
            return False
        return self.gpu_compute_capability[0] >= 8

    @property
    def fp16_supported(self) -> bool:
        if not self.cuda_available or not self.gpu_compute_capability:
            return False
        return (self.gpu_compute_capability[0] > 5) or (
            self.gpu_compute_capability[0] == 5 and self.gpu_compute_capability[1] >= 3
        )

    @property
    def is_16gb_ram_tier(self) -> bool:
        """Check if system total RAM qualifies for the 16GB RAM tier (>= 14.5 GB accounting for BIOS reservation, ZC-292)."""
        return self.system_total_ram_gb >= 14.5

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["bf16_supported"] = self.bf16_supported
        d["fp16_supported"] = self.fp16_supported
        return d

    def summary_table(self) -> List[Tuple[str, str]]:
        """Return list of (key, value) pairs for display."""
        rows = [
            ("Operating System", f"{self.os_name} {self.os_release} ({self.os_arch})"),
            ("Python Runtime", self.python_version),
            (
                "PyTorch Version",
                f"{self.pytorch_version} (CUDA runtime: {self.cuda_runtime_version or 'N/A'})",
            ),
            ("CUDA Status", "Available" if self.cuda_available else "Not Available"),
        ]
        if self.cuda_available and self.gpu_count > 0:
            cc = (
                f"sm_{self.gpu_compute_capability[0]}{self.gpu_compute_capability[1]}"
                if self.gpu_compute_capability
                else "N/A"
            )
            rows.append(("GPU Device", f"{self.gpu_name} ({cc})"))
            rows.append(
                (
                    "VRAM Total / Free",
                    f"{self.gpu_total_vram_mb:.0f} MB / {self.gpu_free_vram_mb:.0f} MB",
                )
            )
            if self.gpu_temp_c is not None or self.gpu_power_draw_w is not None:
                # Either telemetry value can be None on a driver that reports only
                # one of them; formatting None used to raise TypeError (ZC-192).
                _temp = f"{self.gpu_temp_c:.1f}°C" if self.gpu_temp_c is not None else "n/a"
                _power = (
                    f"{self.gpu_power_draw_w:.1f}W"
                    if self.gpu_power_draw_w is not None
                    else "n/a"
                )
                rows.append(("GPU Telemetry", f"Temp: {_temp} | Power: {_power}"))
            if self.gpu_throttle_reasons and self.gpu_throttle_reasons != "None":
                rows.append(("GPU Throttle Flags", self.gpu_throttle_reasons))
        else:
            rows.append(("GPU Device", "CPU-only execution"))

        cpu_desc = (
            f"{self.cpu_physical_cores} Physical Cores, {self.cpu_logical_threads} Logical Threads"
        )
        if self.cpu_is_hybrid and self.cpu_p_cores and self.cpu_e_cores:
            cpu_desc += f" (Hybrid Intel: {self.cpu_p_cores} P-cores + {self.cpu_e_cores} E-cores)"
        rows.append(("CPU Topology", cpu_desc))
        rows.append(
            (
                "System RAM",
                f"{self.system_available_ram_gb:.1f} GB available / {self.system_total_ram_gb:.1f} GB total",
            )
        )
        rows.append(
            (
                "Native C++ (zeropawn_cpp)",
                f"Active v{self.native_cpp_version}"
                if self.native_cpp_available
                else "Unavailable",
            )
        )
        return rows


def _parse_cpulist_count(cpulist_str: str) -> int:
    """Parse a Linux cpulist string (e.g. '0-3,6,8-11') into a core count."""
    count = 0
    for part in cpulist_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            try:
                start, end = part.split("-", 1)
                count += int(end) - int(start) + 1
            except ValueError:
                count += 1
        else:
            count += 1
    return count


def _detect_windows_core_efficiency() -> Optional[Tuple[int, int]]:
    """Query Win32 GetLogicalProcessorInformationEx for P-core and E-core counts.

    Handles Alder Lake, Raptor Lake, and Arrow Lake (where P-cores lack Hyper-Threading
    so physical cores == logical threads, which defeats simple thread-ratio heuristics).
    Also guards asymmetric VM cores where all virtual cores share the same EfficiencyClass.
    """
    if platform.system() != "Windows":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        relation_processor_core = 0
        kernel32 = ctypes.windll.kernel32
        if not hasattr(kernel32, "GetLogicalProcessorInformationEx"):
            return None

        size = wintypes.DWORD(0)
        kernel32.GetLogicalProcessorInformationEx(
            relation_processor_core, None, ctypes.byref(size)
        )
        if size.value == 0:
            return None

        buf = (ctypes.c_byte * size.value)()
        if not kernel32.GetLogicalProcessorInformationEx(
            relation_processor_core, buf, ctypes.byref(size)
        ):
            return None

        offset = 0
        p_count = 0
        e_count = 0
        while offset < size.value:
            rel = wintypes.DWORD.from_buffer_copy(buf, offset).value
            entry_size = wintypes.DWORD.from_buffer_copy(buf, offset + 4).value
            if entry_size == 0:
                break
            if rel == relation_processor_core:
                eff_class = ctypes.c_uint8.from_buffer_copy(buf, offset + 9).value
                if eff_class > 0:
                    p_count += 1
                else:
                    e_count += 1
            offset += entry_size

        if p_count > 0 and e_count > 0:
            return (p_count, e_count)
        return None
    except Exception:
        return None


def _detect_linux_core_efficiency() -> Optional[Tuple[int, int]]:
    """Query Linux sysfs topology or lscpu / cpuinfo for P-core and E-core counts.

    Accurately decomposes Arrow Lake and other hybrid layouts while rejecting
    asymmetric cloud/VM vCPUs where the hypervisor flag is present without hybrid_cpu.
    """
    if platform.system() != "Linux":
        return None
    try:
        cpuinfo_path = Path("/proc/cpuinfo")
        flags: set[str] = set()
        if cpuinfo_path.is_file():
            text = cpuinfo_path.read_text(encoding="utf-8", errors="ignore")
            flags_match = re.search(r"^flags\s*:\s*(.*)$", text, re.MULTILINE)
            if flags_match:
                flags = set(flags_match.group(1).split())
                # Asymmetric VM cores: hypervisor flag present without hybrid_cpu
                if "hypervisor" in flags and "hybrid_cpu" not in flags:
                    return None

        # 1. /sys/devices/system/cpu/types (Linux kernel 6.x+ hybrid interface)
        types_dir = Path("/sys/devices/system/cpu/types")
        if types_dir.is_dir():
            p_count = 0
            e_count = 0
            for type_entry in types_dir.iterdir():
                if type_entry.is_dir():
                    cpus_file = type_entry / "cpus"
                    if cpus_file.is_file():
                        cnt = _parse_cpulist_count(cpus_file.read_text().strip())
                        if "core" in type_entry.name.lower():
                            p_count += cnt
                        elif "atom" in type_entry.name.lower():
                            e_count += cnt
            if p_count > 0 and e_count > 0:
                return (p_count, e_count)

        # 2. /sys/devices/system/cpu/cpu*/topology/core_type
        core_types: Dict[str, set] = {}
        for ct_file in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/core_type"):
            try:
                ctype = ct_file.read_text().strip().lower()
                cid_file = ct_file.parent / "core_id"
                cid = cid_file.read_text().strip() if cid_file.is_file() else ct_file.parent.parent.name
                core_types.setdefault(ctype, set()).add(cid)
            except Exception:
                pass
        if "core" in core_types and "atom" in core_types:
            p_c = len(core_types["core"])
            e_c = len(core_types["atom"])
            if p_c > 0 and e_c > 0:
                return (p_c, e_c)

        # 3. Frequency tiering when hybrid_cpu flag is explicitly present
        if "hybrid_cpu" in flags:
            freq_to_cores: Dict[int, set] = {}
            for freq_file in Path("/sys/devices/system/cpu").glob(
                "cpu[0-9]*/cpufreq/cpuinfo_max_freq"
            ):
                try:
                    freq = int(freq_file.read_text().strip())
                    cid_file = freq_file.parent.parent / "topology" / "core_id"
                    cid = cid_file.read_text().strip() if cid_file.is_file() else freq_file.parent.parent.name
                    freq_to_cores.setdefault(freq, set()).add(cid)
                except Exception:
                    pass
            if len(freq_to_cores) == 2:
                sorted_freqs = sorted(freq_to_cores.keys(), reverse=True)
                p_c = len(freq_to_cores[sorted_freqs[0]])
                e_c = len(freq_to_cores[sorted_freqs[1]])
                if p_c > 0 and e_c > 0:
                    return (p_c, e_c)

        return None
    except Exception:
        return None


def _detect_cpu_topology() -> Tuple[int, int, bool, Optional[int], Optional[int]]:
    """Detect CPU physical cores, logical threads, and hybrid P/E topology (ZC-238)."""
    physical = psutil.cpu_count(logical=False) or 1
    logical = psutil.cpu_count(logical=True) or 1
    is_hybrid = False
    p_cores = None
    e_cores = None

    # 1. Win32 GetLogicalProcessorInformationEx (Arrow Lake & Alder/Raptor Lake, rejects VMs)
    win_eff = _detect_windows_core_efficiency()
    if win_eff is not None:
        p_cores, e_cores = win_eff
        return physical, logical, True, p_cores, e_cores

    # 2. Linux sysfs / cpuinfo topology (Arrow Lake & Alder/Raptor Lake, rejects VMs)
    linux_eff = _detect_linux_core_efficiency()
    if linux_eff is not None:
        p_cores, e_cores = linux_eff
        return physical, logical, True, p_cores, e_cores

    # 3. Fallback heuristic: check for GenuineIntel and reject virtual machines
    is_intel = False
    is_vm = False
    try:
        proc_str = platform.processor().lower()
        if "intel" in proc_str or "genuineintel" in proc_str:
            is_intel = True
        if any(vm_tag in proc_str for vm_tag in ("qemu", "kvm", "virtual", "vmware", "hyper-v")):
            is_vm = True
    except Exception:
        pass

    if is_intel and not is_vm and physical < logical < 2 * physical:
        calc_p = logical - physical
        calc_e = 2 * physical - logical
        if calc_p > 0 and calc_e > 0:
            is_hybrid = True
            p_cores = calc_p
            e_cores = calc_e

    return physical, logical, is_hybrid, p_cores, e_cores


def _query_nvidia_smi() -> Dict[str, Any]:
    """Query nvidia-smi for power, temperature, clocks, throttle flags, and driver version (ZC-293)."""
    res = {
        "power_w": None,
        "temp_c": None,
        "throttle": "None",
        "driver_version": None,
    }
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=power.draw,temperature.gpu,driver_version",
            "--format=csv,noheader,nounits",
        ]
        out = subprocess.check_output(
            cmd, stderr=subprocess.DEVNULL, encoding="utf-8", timeout=2
        ).strip()
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        if lines:
            parts = [p.strip() for p in lines[0].split(",")]
            if len(parts) >= 2:
                try:
                    p_val = float(parts[0])
                    # On laptop GPUs or certain tools, power.draw can report milliwatts when idle (e.g. 5000 mW = 5.0W).
                    # Values <= 1000 are already in Watts (e.g. 250W under load for an RTX 4090, ZC-131).
                    if p_val > 1000.0:
                        p_val = p_val / 1000.0
                    res["power_w"] = p_val
                    res["temp_c"] = float(parts[1])
                except ValueError:
                    pass
            if len(parts) >= 3:
                res["driver_version"] = parts[2].strip()
    except Exception:
        pass

    try:
        cmd = ["nvidia-smi", "-q", "-d", "PERFORMANCE"]
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, encoding="utf-8", timeout=2)
        reasons = []
        in_reasons = False
        for line in out.splitlines():
            line_str = line.strip()
            if "Clocks Event Reasons" in line_str and "Counters" not in line_str:
                in_reasons = True
                continue
            if in_reasons:
                if "Counters" in line_str or ":" not in line_str:
                    break
                k, v = [x.strip() for x in line_str.split(":", 1)]
                if v == "Active" and k != "Idle":
                    reasons.append(k)
        if reasons:
            res["throttle"] = ", ".join(reasons)
    except Exception:
        pass

    return res


def detect_hardware() -> HardwareInfo:
    """Discover real system hardware and runtime capabilities."""
    os_name = platform.system()
    os_release = platform.release()
    os_arch = platform.machine()
    python_ver = platform.python_version()

    import torch

    pytorch_ver = torch.__version__
    cuda_runtime = torch.version.cuda if hasattr(torch.version, "cuda") else None
    cuda_avail = bool(torch.cuda.is_available())

    gpu_count = 0
    gpu_name = "None"
    gpu_capability = None
    total_vram_mb = 0.0
    free_vram_mb = 0.0

    if cuda_avail:
        try:
            gpu_count = torch.cuda.device_count()
            if gpu_count > 0:
                gpu_name = torch.cuda.get_device_name(0)
                gpu_capability = torch.cuda.get_device_capability(0)
                free_bytes, total_bytes = torch.cuda.mem_get_info(0)
                total_vram_mb = total_bytes / (1024.0 * 1024.0)
                free_vram_mb = free_bytes / (1024.0 * 1024.0)
        except Exception:
            cuda_avail = False

    smi_info = (
        _query_nvidia_smi() if cuda_avail else {"power_w": None, "temp_c": None, "throttle": "None"}
    )
    physical_cores, logical_threads, is_hybrid, p_cores, e_cores = _detect_cpu_topology()

    vm = psutil.virtual_memory()
    total_ram_gb = vm.total / (1024.0**3)
    avail_ram_gb = vm.available / (1024.0**3)

    # Native C++ module check
    native_cpp_avail = False
    native_cpp_ver = "N/A"
    native_cpp_path = "N/A"
    try:
        import python  # noqa: F401  (ensures zeropawn_cpp + DLL paths)
        import zeropawn_cpp

        native_cpp_avail = True
        native_cpp_ver = getattr(zeropawn_cpp, "version", lambda: "0.1.0-phase1")()
        native_cpp_path = getattr(zeropawn_cpp, "__file__", "loaded")
    except Exception:
        pass

    return HardwareInfo(
        os_name=os_name,
        os_release=os_release,
        os_arch=os_arch,
        python_version=python_ver,
        pytorch_version=pytorch_ver,
        cuda_available=cuda_avail,
        cuda_runtime_version=cuda_runtime,
        cuda_driver_version=smi_info.get("driver_version") if cuda_avail else None,
        gpu_count=gpu_count,
        gpu_name=gpu_name,
        gpu_compute_capability=gpu_capability,
        gpu_total_vram_mb=total_vram_mb,
        gpu_free_vram_mb=free_vram_mb,
        gpu_power_draw_w=smi_info["power_w"],
        gpu_temp_c=smi_info["temp_c"],
        gpu_throttle_reasons=smi_info["throttle"],
        cpu_physical_cores=physical_cores,
        cpu_logical_threads=logical_threads,
        cpu_is_hybrid=is_hybrid,
        cpu_p_cores=p_cores,
        cpu_e_cores=e_cores,
        system_total_ram_gb=total_ram_gb,
        system_available_ram_gb=avail_ram_gb,
        native_cpp_available=native_cpp_avail,
        native_cpp_version=native_cpp_ver,
        native_cpp_path=native_cpp_path,
    )
