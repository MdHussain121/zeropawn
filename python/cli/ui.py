"""Rich-powered presentation, live monitoring, hardware telemetry, and UI contract for ZeroPawn."""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import psutil
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# Shared console
console = Console(highlight=False)
err_console = Console(stderr=True, highlight=False)

# Theme color constants
COLOR_BORDER = "bright_blue"


def is_interactive() -> bool:
    """Return True if stdout and stdin are interactive terminals.

    NO_COLOR is deliberately NOT part of interactivity (S06-F03): it is a
    color-policy request, not a "do not prompt me" request. Folding it in here
    bypassed the destructive-quarantine confirmation for users with NO_COLOR=1
    set in an interactive terminal.
    """
    try:
        return sys.stdout.isatty() and sys.stdin.isatty()
    except Exception:
        return False


def get_hardware_metrics() -> Dict[str, Any]:
    """Sample real-time hardware telemetry (CPU, RAM, GPU, VRAM).

    Returns measured values or honest 'N/A' strings when unavailable.
    Never fabricates metrics.
    """
    metrics: Dict[str, Any] = {
        "cpu_percent": "N/A",
        "ram_used_gb": "N/A",
        "ram_total_gb": "N/A",
        "ram_percent": "N/A",
        "gpu_name": "N/A (CPU-only)",
        "gpu_util": "N/A",
        "vram_used_mb": "N/A",
        "vram_total_mb": "N/A",
        "vram_percent": "N/A",
    }

    try:
        cpu = psutil.cpu_percent(interval=None)
        metrics["cpu_percent"] = f"{cpu:.1f}%"
    except Exception:
        pass

    try:
        mem = psutil.virtual_memory()
        metrics["ram_used_gb"] = f"{mem.used / (1024**3):.1f} GB"
        metrics["ram_total_gb"] = f"{mem.total / (1024**3):.1f} GB"
        metrics["ram_percent"] = f"{mem.percent:.1f}%"
    except Exception:
        pass

    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            dev_idx = 0
            dev_name = torch.cuda.get_device_name(dev_idx)
            metrics["gpu_name"] = dev_name
            total_vram = torch.cuda.get_device_properties(dev_idx).total_memory / (1024**2)
            alloc_vram = torch.cuda.memory_allocated(dev_idx) / (1024**2)
            metrics["vram_used_mb"] = f"{alloc_vram:.0f} MB"
            metrics["vram_total_mb"] = f"{total_vram:.0f} MB"
            metrics["vram_percent"] = (
                f"{(alloc_vram / total_vram * 100):.1f}%" if total_vram > 0 else "0.0%"
            )
            # If py3nvml or similar is not present, mark gpu compute util as active if tensors in memory
            metrics["gpu_util"] = "Active" if alloc_vram > 10 else "Idle"
        else:
            metrics["gpu_name"] = "CPU (No CUDA device)"
    except Exception:
        pass

    return metrics


def render_hardware_panel() -> Panel:
    """Render a compact hardware telemetry status panel."""
    hw = get_hardware_metrics()
    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_column(justify="left")
    grid.add_column(justify="left")
    grid.add_column(justify="left")

    cpu_text = f"[bold cyan]CPU:[/bold cyan] {hw['cpu_percent']}"
    ram_text = f"[bold cyan]RAM:[/bold cyan] {hw['ram_used_gb']} / {hw['ram_total_gb']} ({hw['ram_percent']})"
    gpu_text = f"[bold cyan]GPU:[/bold cyan] {hw['gpu_name']} | [bold cyan]VRAM:[/bold cyan] {hw['vram_used_mb']} / {hw['vram_total_mb']}"

    grid.add_row(cpu_text, ram_text, gpu_text)

    try:
        from python.hardware.profile import load_profile

        prof = load_profile()
        if prof and getattr(prof, "workloads", None):
            uci_b = prof.workloads.get("uci", {}).get("batch_size", 24)
            puz_b = prof.workloads.get("puzzles", {}).get("batch_size", 32)
            match_b = prof.workloads.get("match", {}).get("batch_size", 48)
            self_b = prof.workloads.get("selfplay", {}).get("batch_size", 64)
            c1 = f"[bold cyan]Autotuned Targets:[/] UCI [green]B={uci_b}[/green] | Puzzles [green]B={puz_b}[/green]"
            c2 = f"Match [green]B={match_b}[/green] | SelfPlay [green]B={self_b}[/green]"
            c3 = f"[dim]Profile: {prof.fingerprint}[/dim]"
            grid.add_row(c1, c2, c3)
    except Exception:
        pass

    return Panel(
        grid,
        title="[bold bright_blue]Hardware Telemetry[/bold bright_blue]",
        border_style=COLOR_BORDER,
        box=box.ROUNDED,
        padding=(0, 1),
    )


def print_app_banner(subtitle: str = "Deep Reinforcement Learning Chess Engine") -> None:
    """Render the application header banner."""
    content = Text()
    content.append("ZEROPAWN CONTROL CENTER\n", style="bold bright_cyan")
    content.append(subtitle, style="dim white")
    console.print(
        Panel(
            content,
            box=box.ROUNDED,
            border_style=COLOR_BORDER,
            title="[bold magenta] ZeroPawn [/bold magenta]",
            title_align="center",
            padding=(0, 2),
        )
    )


def render_operation_header(
    op_name: str,
    description: str,
    parameters: Optional[Dict[str, Any]] = None,
    model_path: Optional[str] = None,
    device: Optional[str] = None,
    seed: Optional[Any] = None,
) -> None:
    """Pre-run output contract: Display selected operation and effective configuration."""
    title_text = Text()
    title_text.append(f"OPERATION: {op_name.upper()}\n", style="bold bright_cyan")
    title_text.append(f"{description}\n\n", style="italic white")

    meta_parts = []
    if model_path:
        meta_parts.append(f"[bold cyan]Model:[/bold cyan] {model_path}")
    if device:
        meta_parts.append(f"[bold cyan]Device:[/bold cyan] {device}")
    if seed is not None:
        meta_parts.append(f"[bold cyan]Seed:[/bold cyan] {seed}")
    meta_parts.append(
        f"[bold cyan]Time:[/bold cyan] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    title_text.append(" | ".join(meta_parts))

    console.print(
        Panel(
            title_text,
            title="[bold green]Preparing Execution[/bold green]",
            border_style="green",
            box=box.ROUNDED,
            padding=(1, 2),
        )
    )

    if parameters:
        table = Table(
            title="Effective Configuration Parameters",
            box=box.ROUNDED,
            border_style=COLOR_BORDER,
            header_style="bold cyan",
            show_header=True,
            padding=(0, 2),
        )
        table.add_column("Parameter", style="bright_white")
        table.add_column("Value", style="yellow")
        table.add_column("Type", style="dim")

        for k, v in sorted(parameters.items()):
            table.add_row(str(k), str(v), type(v).__name__)
        console.print(table)


def render_operation_summary(
    op_name: str,
    status: str,  # SUCCESS, FAILED, CANCELLED
    duration_sec: float,
    metrics: Optional[Dict[str, Any]] = None,
    artifacts: Optional[Sequence[Union[str, Path, Tuple[str, int]]]] = None,
    warnings_count: int = 0,
    exit_code: int = 0,
    next_step_hint: Optional[str] = None,
) -> None:
    """Post-run output contract: Display final results, duration, metrics, and generated artifacts."""
    status_color = (
        "bold green"
        if status.upper() == "SUCCESS"
        else ("bold yellow" if status.upper() == "CANCELLED" else "bold red")
    )

    header = Text()
    header.append(f"EXECUTION SUMMARY: {op_name.upper()}\n", style="bold bright_cyan")
    header.append("Status: ", style="bold white")
    header.append(f"{status.upper()}  ", style=status_color)
    header.append(
        f"|  Duration: {duration_sec:.2f}s  |  Warnings: {warnings_count}  |  Exit Code: {exit_code}",
        style="white",
    )

    console.print(
        Panel(
            header,
            border_style="green"
            if status.upper() == "SUCCESS"
            else ("yellow" if status.upper() == "CANCELLED" else "red"),
            box=box.ROUNDED,
            padding=(1, 2),
        )
    )

    if metrics and isinstance(metrics, dict):
        table = Table(
            title="Measured Results & Metrics",
            box=box.ROUNDED,
            border_style=COLOR_BORDER,
            header_style="bold cyan",
            padding=(0, 2),
        )
        table.add_column("Metric", style="bright_white")
        table.add_column("Measured Value", style="bold yellow")
        for k, v in metrics.items():
            table.add_row(str(k), str(v))
        console.print(table)

    if artifacts:
        art_table = Table(
            title="Generated Checkpoints & Output Artifacts",
            box=box.ROUNDED,
            border_style=COLOR_BORDER,
            header_style="bold cyan",
            padding=(0, 2),
        )
        art_table.add_column("Artifact Path", style="bright_white")
        art_table.add_column("Size", style="dim")

        for art in artifacts:
            if isinstance(art, tuple):
                p_str, size_bytes = art[0], art[1]
                size_str = f"{size_bytes / (1024**2):.2f} MB" if size_bytes >= 0 else "N/A"
                art_table.add_row(str(p_str), size_str)
            else:
                p = Path(art)
                if p.is_file():
                    sz = p.stat().st_size
                    sz_str = (
                        f"{sz / (1024**2):.2f} MB" if sz > 1024 * 1024 else f"{sz / 1024:.1f} KB"
                    )
                    art_table.add_row(str(p), sz_str)
                else:
                    art_table.add_row(str(p), "Directory / Created")
        console.print(art_table)

    if next_step_hint:
        console.print(
            Panel(
                f"[bold cyan]Recommended Next Action:[/bold cyan] {next_step_hint}",
                box=box.ROUNDED,
                border_style="dim",
            )
        )
