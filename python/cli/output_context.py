"""Unified output architecture for ZeroPawn.

Provides three explicit output modes:
1. RICH: Full Rich terminal UI when invoked from the main interactive CLI.
2. PLAIN: Clean, cp437-safe plain-text output when subordinate scripts or components
   are run standalone.
3. PROTOCOL: Strict machine-readable protocol streams (UCI, JSON, subprocess comms),
   guaranteeing zero ANSI escapes or decor on stdout.
"""

from __future__ import annotations

import collections
import contextvars
import enum
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


class OutputMode(str, enum.Enum):
    """Execution output presentation modes."""

    RICH = "rich"
    PLAIN = "plain"
    PROTOCOL = "protocol"


# Context variable for the active thread / async context
_current_output_context: contextvars.ContextVar[Optional["OutputContext"]] = contextvars.ContextVar(
    "_current_output_context", default=None
)


class OutputContext:
    """Manages output formatting and dispatch according to the active mode."""

    def __init__(
        self,
        mode: Optional[OutputMode | str] = None,
        console: Optional[Console] = None,
        err_console: Optional[Console] = None,
    ) -> None:
        if mode is None:
            # Detect from environment or default to PLAIN for standalone scripts
            from python.common.env import get_env

            env_mode = (get_env("OUTPUT_MODE", "") or "").lower().strip()
            if env_mode == "rich":
                self.mode = OutputMode.RICH
            elif env_mode == "protocol":
                self.mode = OutputMode.PROTOCOL
            else:
                self.mode = OutputMode.PLAIN
        elif isinstance(mode, str):
            self.mode = OutputMode(mode.lower().strip())
        else:
            self.mode = mode

        def _raise_broken_pipe() -> None:
            raise BrokenPipeError("Broken pipe")

        if console is None:
            self.console = Console(highlight=False)
            self.console.on_broken_pipe = _raise_broken_pipe
        else:
            self.console = console
        if err_console is None:
            self.err_console = Console(stderr=True, highlight=False)
            self.err_console.on_broken_pipe = _raise_broken_pipe
        else:
            self.err_console = err_console
        self._lock = threading.Lock()

    @classmethod
    def get_current(cls) -> "OutputContext":
        """Get the current active output context, or initialize a default one."""
        ctx = _current_output_context.get()
        if ctx is None:
            ctx = cls()
            _current_output_context.set(ctx)
        return ctx

    @classmethod
    def set_current(cls, ctx: "OutputContext") -> None:
        """Set the active output context."""
        _current_output_context.set(ctx)

    def is_rich(self) -> bool:
        if self.mode == OutputMode.PROTOCOL or self.mode == OutputMode.PLAIN:
            return False
        from python.common.env import get_env

        if get_env("OUTPUT_MODE") == "plain":
            return False
        if get_env("FORCE_RICH") == "1" or get_env("OUTPUT_MODE") == "rich":
            return True
        return self.mode == OutputMode.RICH and sys.stdout.isatty()

    def is_protocol(self) -> bool:
        return self.mode == OutputMode.PROTOCOL

    def is_plain(self) -> bool:
        return not self.is_rich() and not self.is_protocol()

    def emit_line(self, line: str, is_stderr: bool = False) -> None:
        """Emit a single line respecting output mode."""
        with self._lock:
            if self.mode == OutputMode.PROTOCOL:
                target = sys.stderr if is_stderr else sys.stdout
                target.write(line + "\n")
                target.flush()
            elif self.is_rich():
                con = self.err_console if is_stderr else self.console
                con.print(line)
            else:
                target = sys.stderr if is_stderr else sys.stdout
                target.write(line + "\n")
                target.flush()

    def _try_render_rich_report(self, text: str) -> bool:
        """Attempt to parse structured report text into Rich elements. Returns True if rendered."""
        stripped = text.strip()
        lines = [l.strip() for l in stripped.splitlines() if l.strip()]
        if not lines:
            return False

        # 1. Operation Banner (=== OPERATION: ... ===)
        if len(lines) >= 3 and lines[0].startswith("===") and lines[-1].startswith("==="):
            op_title = lines[1].replace("OPERATION:", "").strip()
            subtitle = lines[2].strip() if len(lines) > 3 and not lines[2].startswith("===") else ""
            content = Text()
            content.append(f"OPERATION: {op_title.upper()}\n", style="bold bright_cyan")
            if subtitle:
                content.append(subtitle, style="dim white")
            self.console.print(
                Panel(
                    content,
                    title="[bold magenta] ZeroPawn [/bold magenta]",
                    border_style="bright_blue",
                    box=box.ROUNDED,
                    padding=(0, 2),
                )
            )
            return True

        # 2. Run Identity Header (START: ..., GIT: ...)
        if any(l.startswith("START:") for l in lines) and any(l.startswith("GIT:") for l in lines):
            grid = Table.grid(padding=(0, 2))
            grid.add_column(style="bold cyan", justify="right")
            grid.add_column(style="white")
            for l in lines:
                if l.startswith("---"):
                    continue
                if ":" in l:
                    k, v = l.split(":", 1)
                    grid.add_row(k.strip() + ":", v.strip())
            self.console.print(
                Panel(
                    grid,
                    title="[bold green]Run Identity[/bold green]",
                    border_style="green",
                    box=box.ROUNDED,
                    padding=(0, 1),
                )
            )
            return True

        # 3. Parameters Table (PARAMETERS (name = value [source]): ...)
        if lines[0].startswith("PARAMETERS"):
            table = Table(
                title="Effective Configuration Parameters",
                box=box.ROUNDED,
                border_style="bright_blue",
                header_style="bold cyan",
                padding=(0, 2),
            )
            table.add_column("Parameter", style="bright_white")
            table.add_column("Value", style="bold yellow")
            table.add_column("Source", style="dim")
            for l in lines[1:]:
                if not l or l.startswith("---"):
                    continue
                if "=" in l:
                    k_part, rest = l.split("=", 1)
                    name = k_part.strip()
                    val = rest.strip()
                    source = "default"
                    if val.endswith("]") and "[" in val:
                        val_part, src_part = val.rsplit("[", 1)
                        val = val_part.strip()
                        source = src_part.rstrip("]").strip()
                    table.add_row(name, val, source)
            self.console.print(table)
            return True

        # 4. Results Table (RESULTS: ...)
        if lines[0] == "RESULTS:":
            table = Table(
                title="Measured Results & Metrics",
                box=box.ROUNDED,
                border_style="bright_blue",
                header_style="bold cyan",
                padding=(0, 2),
            )
            table.add_column("Metric", style="bright_white")
            table.add_column("Measured Value", style="bold yellow")
            for l in lines[1:]:
                if not l or l.startswith("---"):
                    continue
                if ":" in l:
                    k, v = l.split(":", 1)
                    table.add_row(k.strip(), v.strip())
            self.console.print(table)
            return True

        # 5. Artifacts List (ARTIFACTS (path, size_bytes, sha256): ...)
        if lines[0].startswith("ARTIFACTS"):
            table = Table(
                title="Generated Checkpoints & Output Artifacts",
                box=box.ROUNDED,
                border_style="bright_blue",
                header_style="bold cyan",
                padding=(0, 2),
            )
            table.add_column("Artifact Path", style="bright_white")
            table.add_column("Size", style="dim")
            table.add_column("SHA-256", style="dim cyan")
            for l in lines[1:]:
                parts = l.split()
                if len(parts) >= 3:
                    p, sz, sha = parts[0], parts[1], parts[2]
                    try:
                        sz_int = int(sz)
                        sz_str = f"{sz_int / (1024**2):.2f} MB" if sz_int >= 0 else "N/A"
                    except ValueError:
                        sz_str = sz
                    table.add_row(p, sz_str, sha)
                elif len(parts) == 2:
                    table.add_row(parts[0], parts[1], "-")
                elif l and not l.startswith("---"):
                    table.add_row(l, "-", "-")
            self.console.print(table)
            return True

        # 6. Summary Block (STATUS: ... DURATION: ...)
        for l in lines:
            if l.startswith("STATUS:"):
                parts = l.split()
                st, dur, warn, ex = "UNKNOWN", "0s", "0", "0"
                for i, p in enumerate(parts):
                    if p == "STATUS:" and i + 1 < len(parts):
                        st = parts[i + 1]
                    elif p == "DURATION:" and i + 1 < len(parts):
                        dur = parts[i + 1]
                    elif p == "WARNINGS:" and i + 1 < len(parts):
                        warn = parts[i + 1]
                    elif p == "EXIT:" and i + 1 < len(parts):
                        ex = parts[i + 1]
                st_color = (
                    "bold green"
                    if st == "SUCCESS"
                    else ("bold yellow" if st == "INTERRUPTED" else "bold red")
                )
                border = (
                    "green" if st == "SUCCESS" else ("yellow" if st == "INTERRUPTED" else "red")
                )
                header = Text()
                header.append("EXECUTION STATUS: ", style="bold white")
                header.append(f"{st}  ", style=st_color)
                header.append(
                    f"|  Duration: {dur}  |  Warnings: {warn}  |  Exit Code: {ex}", style="white"
                )
                self.console.print(
                    Panel(
                        header,
                        title="[bold green]Execution Summary[/bold green]",
                        border_style=border,
                        box=box.ROUNDED,
                        padding=(0, 2),
                    )
                )
                return True

        # 7. Key=Value Progress Line ([HH:MM:SS] k1=v1 k2=v2 ...)
        if stripped.startswith("[") and "]" in stripped and "=" in stripped:
            ts_part, rest = stripped.split("]", 1)
            t = Text()
            t.append(ts_part + "] ", style="bold cyan")
            for part in rest.strip().split(" "):
                if "=" in part:
                    k, v = part.split("=", 1)
                    t.append(k, style="dim white")
                    t.append("=", style="dim")
                    t.append(v, style="bold yellow")
                else:
                    t.append(part, style="white")
                t.append(" ")
            self.console.print(t)
            return True

        return False

    def render_report(self, text: str) -> None:
        """Render a report block emitted by python.common.progress."""
        with self._lock:
            if self.is_rich():
                rendered = self._try_render_rich_report(text)
                if not rendered:
                    self.console.print(text)
            elif self.mode == OutputMode.PROTOCOL:
                sys.stderr.write(text + "\n")
                sys.stderr.flush()
            else:
                sys.stdout.write(text + "\n")
                sys.stdout.flush()

    def render_error(self, text: str) -> None:
        """Render an error block emitted by python.common.progress."""
        with self._lock:
            if self.is_rich():
                self.err_console.print(
                    Panel(
                        Text(text, style="bold red"),
                        title="[bold red]Error[/bold red]",
                        border_style="red",
                        box=box.ROUNDED,
                    )
                )
            else:
                sys.stderr.write(text + "\n")
                sys.stderr.flush()

    def render_header(
        self,
        op_name: str,
        description: str,
        parameters: Optional[Dict[str, Any]] = None,
        model_path: Optional[str] = None,
    ) -> None:
        """Render standard operation header."""
        if self.mode == OutputMode.RICH:
            from python.cli.ui import render_operation_header

            render_operation_header(op_name, description, parameters, model_path)
        elif self.mode == OutputMode.PLAIN:
            from python.common.progress import banner, header_block, parameters_table, run_context

            ctx = run_context(op_name)
            sys.stdout.write(banner(op_name) + "\n")
            sys.stdout.write(
                header_block(
                    ctx["start"],
                    ctx["command"],
                    ctx["workdir"],
                    ctx["commit"],
                    "none",
                    model_path or "none",
                    "auto",
                    "none",
                )
                + "\n"
            )
            if parameters:
                rows = [(k, v, "user") for k, v in parameters.items()]
                sys.stdout.write(parameters_table(rows) + "\n")
            sys.stdout.flush()

    def render_summary(
        self,
        op_name: str,
        status: str,
        duration_sec: float,
        exit_code: int,
    ) -> None:
        """Render standard operation summary."""
        if self.mode == OutputMode.RICH:
            from python.cli.ui import render_operation_summary

            render_operation_summary(
                op_name=op_name,
                status=status,
                duration_sec=duration_sec,
                exit_code=exit_code,
            )
        elif self.mode == OutputMode.PLAIN:
            from python.common.progress import summary_block

            sys.stdout.write(
                summary_block(status, duration_sec, 0 if exit_code == 0 else 1, exit_code) + "\n"
            )
            sys.stdout.flush()


def set_output_mode(mode: OutputMode | str) -> None:
    """Convenience helper to set active output mode and propagate to environment."""
    ctx = OutputContext.get_current()
    if isinstance(mode, str):
        mode = OutputMode(mode.lower().strip())
    ctx.mode = mode
    from python.common.env import set_env

    set_env("OUTPUT_MODE", mode.value)


def get_output_mode() -> OutputMode:
    """Return current output mode."""
    return OutputContext.get_current().mode


def _stream_reader(
    stream: Any,
    is_stderr: bool,
    recent_lines: Deque[Tuple[bool, str]],
    output_ctx: OutputContext,
    stop_event: threading.Event,
    log_fp: Any,
    log_lock: threading.Lock,
) -> None:
    """Read lines from a process stream, write to output context and log file."""
    try:
        while not stop_event.is_set():
            line = stream.readline()
            if not line:
                break
            line = line.rstrip("\r\n")
            recent_lines.append((is_stderr, line))

            if log_fp:
                with log_lock:
                    if not log_fp.closed:
                        log_fp.write(line + "\n")
                        log_fp.flush()

            if output_ctx.mode == OutputMode.RICH:
                if is_stderr:
                    output_ctx.err_console.print(f"[dim red]{line}[/dim red]")
                else:
                    output_ctx.console.print(line)
            elif output_ctx.mode == OutputMode.PROTOCOL:
                target = sys.stderr if is_stderr else sys.stdout
                target.write(line + "\n")
                target.flush()
            else:
                target = sys.stderr if is_stderr else sys.stdout
                target.write(line + "\n")
                target.flush()
    except Exception:
        pass
    finally:
        try:
            stream.close()
        except Exception:
            pass
        # Note: log_fp is NOT closed here because it is shared between stdout
        # and stderr reader threads. The runner joins both threads before closing (ZC-231).


class SubprocessOutputBridge:
    """Manages concurrent stream consumption, live formatting, and process control for child processes."""

    def __init__(
        self,
        cmd: Sequence[str],
        op_name: str = "operation",
        output_context: Optional[OutputContext] = None,
        log_path: Optional[str | Path] = None,
        buffer_lines: int = 50,
        cwd: Optional[Path | str] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> None:
        self.cmd = list(cmd)
        self.op_name = op_name
        self.output_ctx = output_context or OutputContext.get_current()
        self.log_path = Path(log_path) if log_path else None
        self.buffer_lines = buffer_lines
        self.cwd = Path(cwd) if cwd else Path.cwd()
        self.env = env
        self.recent_lines: Deque[Tuple[bool, str]] = collections.deque(maxlen=buffer_lines)
        self.stop_event = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._exit_code: Optional[int] = None
        self.stdout_thread: Optional[threading.Thread] = None
        self.stderr_thread: Optional[threading.Thread] = None

    def get_history(self) -> List[str]:
        """Return history of recent output lines."""
        return [line for _, line in self.recent_lines]

    def cancel(self) -> None:
        """Terminate the subprocess tree."""
        self.stop_event.set()
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=1.0)
            except Exception:
                pass

    def run(self, timeout: Optional[float] = None) -> int:
        """Execute the command and stream output concurrently until termination."""
        run_env = os.environ.copy() if self.env is None else self.env.copy()
        run_env["PYTHONUNBUFFERED"] = "1"
        run_env["PYTHONIOENCODING"] = "utf-8"
        run_env["ZEROPAWN_OUTPUT_MODE"] = self.output_ctx.mode.value

        log_fp = None
        log_lock = threading.Lock()
        if self.log_path:
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                log_fp = open(self.log_path, "a", encoding="utf-8")
            except Exception:
                pass

        try:
            self._proc = subprocess.Popen(
                self.cmd,
                cwd=str(self.cwd),
                env=run_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            self.stdout_thread = threading.Thread(
                target=_stream_reader,
                args=(
                    self._proc.stdout,
                    False,
                    self.recent_lines,
                    self.output_ctx,
                    self.stop_event,
                    log_fp,
                    log_lock,
                ),
                daemon=True,
            )
            self.stderr_thread = threading.Thread(
                target=_stream_reader,
                args=(
                    self._proc.stderr,
                    True,
                    self.recent_lines,
                    self.output_ctx,
                    self.stop_event,
                    log_fp,
                    log_lock,
                ),
                daemon=True,
            )
            self.stdout_thread.start()
            self.stderr_thread.start()

            self._exit_code = self._proc.wait(timeout=timeout)
            return self._exit_code

        except subprocess.TimeoutExpired:
            self.cancel()
            self._exit_code = 124
            raise
        except Exception:
            self.cancel()
            self._exit_code = 1
            raise
        finally:
            self.stop_event.set()
            # ZC-231: Join stderr and stdout reader threads before closing log file
            if self.stdout_thread is not None and self.stdout_thread.is_alive():
                self.stdout_thread.join(timeout=2.0)
            if self.stderr_thread is not None and self.stderr_thread.is_alive():
                self.stderr_thread.join(timeout=2.0)
            if log_fp:
                try:
                    log_fp.close()
                except Exception:
                    pass
