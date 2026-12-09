"""Main dispatcher, parser registration, and Rich interactive REPL menu for ZeroPawn."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich import box
from rich.panel import Panel
from rich.table import Table

from python.cli import (
    commands_add_puzzles,
    commands_bench,
    commands_book,
    commands_build,
    commands_cleanup,
    commands_config,
    commands_data,
    commands_diagnose,
    commands_eval,
    commands_finetune,
    commands_hardware,
    commands_logs,
    commands_match,
    commands_models,
    commands_presets,
    commands_profile,
    commands_puzzles,
    commands_runs,
    commands_search,
    commands_status,
    commands_tablebase,
    commands_test,
    commands_train,
    commands_uci,
)
from python.cli.common import (
    print_error,
    print_warning,
    setup_environment,
    wait_for_enter,
)
from python.cli.output_context import OutputMode, get_output_mode, set_output_mode
from python.cli.models import select_model_interactive, try_get_default_model_path
from python.cli.operations import (
    CATEGORIES,
    OperationDef,
    get_operations_by_category,
)
from python.cli.presets import get_preset_by_id, render_presets_table
from python.cli.ui import (
    COLOR_BORDER,
    console,
    err_console,
    print_app_banner,
    render_hardware_panel,
)
from python.cli.wizard import enter_custom_arguments_mode, run_configuration_wizard


def _cli_version() -> str:
    """Package version, single-sourced from installed metadata (audit S6-08).

    ``importlib.metadata`` is authoritative for an installed wheel; the
    fallback covers a repo checkout whose package is not installed into the
    active environment. The historical hardcoded "1.0.0" disagreed with
    pyproject.toml (0.1.0) and CITATION.cff (0.1.0).
    """
    try:
        from importlib.metadata import PackageNotFoundError, version

        return version("zeropawn")
    except PackageNotFoundError:
        return "0.1.0"
    except Exception:  # pragma: no cover - defensive (metadata backend failure)
        return "0.1.0"


def build_parser() -> argparse.ArgumentParser:
    """Construct unified ArgumentParser with all operations, subcommands, and aliases."""
    parser = argparse.ArgumentParser(
        prog="zeropawn",
        description="Unified CLI for ZeroPawn: Deep Reinforcement Learning Chess Engine.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  zeropawn test --suite fast                   # Run fast unit test suites
  zeropawn test -k "puzzles or mcts"          # Run specific test cases
  zeropawn train --supervised                 # Supervised learning warm-start
  zeropawn train --max-hours 12               # Continue RL self-play training
  zeropawn train --verify                     # Quick 30s smoke verification
  zeropawn selfplay                           # Start RL self-play training loop
  zeropawn finetune                           # Fine-tune checkpoint on dataset
  zeropawn match -n 20                        # Play 20-game match vs Stockfish
  zeropawn match live --engine-color white    # Watch AI play Stockfish move-by-move
  zeropawn match human                        # Play against our AI engine
  zeropawn eval baseline --elo 1500           # Calibrated Stockfish Elo baseline
  zeropawn puzzles eval                       # Benchmark policy & MCTS on puzzles
  zeropawn puzzles solve --human-guess        # Step through tactics interactively
  zeropawn add-puzzles fetch -n 1000          # Download 1000 puzzles from Lichess
  zeropawn data list                          # Scan and list all discovered datasets
  zeropawn data validate                      # Validate binary memmaps and schema
  zeropawn data filter --input games.pgn      # Filter PGN games by Elo
  zeropawn bench selfplay                     # Throughput & simulation benchmark
  zeropawn diagnose lag                       # Measure model version lag
  zeropawn tablebase download                 # Download Syzygy 3-4-5 tablebases
  zeropawn models list                        # Inspect discovered checkpoints
  zeropawn presets list                       # List all built-in and user presets
  zeropawn status                             # View GPU, checkpoints, and telemetry
  zeropawn uci                                # Run as UCI protocol engine for GUIs
  zeropawn interactive                        # Launch guided interactive menu
""",
    )

    parser.add_argument(
        "--version",
        "-V",
        action="version",
        version=f"ZeroPawn {_cli_version()} (Deep ZeroPawn Chess Engine)",
        help="Show version information and exit.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        default=False,
        help="Disable interactive wizards and prompts.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to JSON configuration file overriding defaults.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help="Active preset name to resolve before CLI overrides.",
    )
    parser.add_argument(
        "--print-resolved",
        action="store_true",
        default=False,
        help="Print resolved configuration and provenance before executing command.",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Core existing commands
    commands_test.register_parser(subparsers)
    commands_train.register_parser(subparsers)
    commands_match.register_parser(subparsers)
    commands_puzzles.register_parser(subparsers)
    commands_add_puzzles.register_parser(subparsers)
    commands_status.register_parser(subparsers)
    commands_uci.register_parser(subparsers)
    commands_cleanup.register_parser(subparsers)

    # Registered parity commands
    commands_finetune.register_parser(subparsers)
    commands_data.register_parser(subparsers)
    commands_eval.register_parser(subparsers)
    commands_bench.register_parser(subparsers)
    commands_diagnose.register_parser(subparsers)
    commands_tablebase.register_parser(subparsers)
    commands_book.register_parser(subparsers)
    commands_profile.register_parser(subparsers)
    commands_models.register_parser(subparsers)
    commands_presets.register_parser(subparsers)

    # Universal Configuration & System Operations
    commands_config.register_parser(subparsers)
    commands_runs.register_parser(subparsers)
    commands_logs.register_parser(subparsers)
    commands_build.register_parser(subparsers)
    commands_hardware.register_parser(subparsers)
    commands_search.register_parser(subparsers)

    # Interactive subcommand
    interactive_parser = subparsers.add_parser(
        "interactive",
        aliases=["menu", "gui"],
        help="Launch the interactive terminal menu and command discovery tools.",
    )
    interactive_parser.add_argument(
        "--browser",
        "-b",
        action="store_true",
        default=False,
        help="Launch directly into the Complete Command Browser (114+ commands).",
    )
    interactive_parser.add_argument(
        "--combinations",
        "-e",
        metavar="COMMAND",
        type=str,
        default=None,
        help="Explore valid option combinations for a command (e.g. 'train' or 'match run').",
    )
    interactive_parser.add_argument(
        "--options",
        "-o",
        metavar="COMMAND",
        type=str,
        default=None,
        help="Inspect complete argument inventory for a command.",
    )
    interactive_parser.add_argument(
        "--builder",
        metavar="COMMAND",
        type=str,
        default=None,
        help="Open interactive argument builder for a command.",
    )
    interactive_parser.add_argument(
        "--page",
        type=int,
        default=1,
        help="Page number when viewing combinations.",
    )
    interactive_parser.add_argument(
        "--page-size",
        type=int,
        default=20,
        help="Combinations per page.",
    )
    interactive_parser.add_argument(
        "--non-interactive",
        action="store_true",
        default=False,
        help="Disable interactive wizards and prompts.",
    )
    interactive_parser.add_argument(
        "--filter",
        "-f",
        dest="filter_query",
        type=str,
        default=None,
        help="Filter combinations by flag or keyword.",
    )
    interactive_parser.set_defaults(func=handle_interactive_command)

    return parser


def handle_interactive_command(args: argparse.Namespace) -> int:
    """Dispatcher for interactive subcommand with direct tool routing."""
    from python.cli.discovery import get_command_catalog
    from python.cli.combinations import get_combination_engine
    from python.cli.interactive_discovery import (
        run_command_browser,
        run_option_explorer,
        run_argument_builder,
        run_combination_explorer,
    )

    catalog = get_command_catalog()

    if getattr(args, "browser", False):
        run_command_browser(non_interactive=getattr(args, "non_interactive", False))
        return 0

    if getattr(args, "options", None):
        node = catalog.get_command(args.options)
        if not node:
            console.print(f"[bold red]Command '{args.options}' not found in catalog.[/bold red]")
            return 1
        if getattr(args, "non_interactive", False):
            table = Table(title=f"Option Inventory for {node.full_command}", box=box.ROUNDED)
            table.add_column("Argument", style="bold yellow")
            table.add_column("Type", style="cyan")
            table.add_column("Default", style="dim")
            table.add_column("Choices / Constraints", style="dim")
            table.add_column("Description")
            for a in node.arguments:
                table.add_row(a.display_name, a.type, str(a.default), str(a.choices or "-"), a.help)
            console.print(table)
            return 0
        run_option_explorer(node)
        return 0

    if getattr(args, "combinations", None):
        node = catalog.get_command(args.combinations)
        if not node:
            console.print(
                f"[bold red]Command '{args.combinations}' not found in catalog.[/bold red]"
            )
            return 1
        if getattr(args, "non_interactive", False):
            engine = get_combination_engine()
            combos, total, pages = engine.get_paginated_combinations(
                node,
                page=getattr(args, "page", 1),
                page_size=getattr(args, "page_size", 20),
                filter_query=getattr(args, "filter_query", None),
                include_invalid=True,
            )
            table = Table(
                title=f"Combinations for {node.full_command} (Page {args.page}/{pages}, Total {total})",
                box=box.ROUNDED,
            )
            table.add_column("#", justify="right", style="bold yellow")
            table.add_column("Mode", style="cyan")
            table.add_column("Configuration", style="bright_white")
            table.add_column("Valid", style="bold")
            table.add_column("Notes", style="dim")
            for c in combos:
                valid_str = "[green]YES[/green]" if c.is_valid else "[red]NO[/red]"
                table.add_row(
                    str(c.index),
                    c.mode or "default",
                    c.summary_description(),
                    valid_str,
                    c.rejection_reason or "OK",
                )
            console.print(table)
            return 0
        run_combination_explorer(node)
        return 0

    if getattr(args, "builder", None):
        node = catalog.get_command(args.builder)
        if not node:
            console.print(f"[bold red]Command '{args.builder}' not found in catalog.[/bold red]")
            return 1
        run_argument_builder(node)
        return 0

    # Thread the global --config through to Quick Run/Wizard (ZC-031).
    return run_interactive_menu(config_path=getattr(args, "config", None))


#: Global ``--config`` path captured by ``main`` before entering the
#: interactive control center, so Quick Run/Wizard honour it (ZC-031).
_INTERACTIVE_CONFIG_PATH: Optional[str] = None


def with_global_config(tokens: List[str], config_path: Optional[str]) -> List[str]:
    """Prepend ``--config <path>`` to a generated subcommand token list.

    The interactive menu builds argv for the real parser; without the global
    flag the subcommand's 5-tier resolution never saw the user's file.
    """
    if not config_path or "--config" in tokens:
        return tokens
    return ["--config", str(config_path), *tokens]


def build_operation_tokens(op: OperationDef, params: Dict[str, Any]) -> List[str]:
    """Map user-visible parameters onto the operation's command-line flags.

    S03-F03: bool (store_true-backed) arguments append their flag whenever the
    final value is truthy — regardless of how it compares to the op-registry
    default.  The previous `val != default` gate left a boolean whose registry
    default was True but whose parser flag was `store_true` (parser default
    False) permanently inert: it could neither be enabled (val == default ->
    no token) nor disabled.  Non-bool arguments are emitted only when they
    differ from the registered default or are required, so Quick Run with
    Defaults stays token-identical to the bare command (S03-F04).
    """
    tokens: List[str] = []
    for arg_def in op.arguments:
        val = params.get(arg_def.name, arg_def.default)
        if getattr(arg_def, "is_positional", False):
            if val is not None and str(val).strip() != "":
                tokens.append(str(val))
            elif arg_def.default is not None and str(arg_def.default).strip() != "":
                tokens.append(str(arg_def.default))
        elif arg_def.type == "bool":
            if val:
                tokens.append(arg_def.flag)
        elif val != arg_def.default or arg_def.required:
            if val is not None:
                if arg_def.flag == "--inputs" and isinstance(val, str) and " " in val:
                    tokens.append(arg_def.flag)
                    tokens.extend(val.split())
                else:
                    tokens.extend([arg_def.flag, str(val)])
    return tokens


def execute_operation_from_interactive(
    op: OperationDef,
    params: Dict[str, Any],
    model_path: Optional[Path] = None,
) -> int:
    """Execute any operation using its registered CLI parser and arguments."""
    parser = build_parser()

    # Build token list for argparse
    tokens: List[str] = []

    # Handle direct command prefix
    cmd_parts = op.direct_command.split()
    if cmd_parts and cmd_parts[0] in ("chess", "zeropawn"):
        cmd_parts = cmd_parts[1:]

    # Primary subcommand
    if cmd_parts:
        tokens.append(cmd_parts[0])

    # Secondary subcommand (e.g. 'run', 'eval', 'download', etc.) and fixed flags (e.g. '--verify')
    arg_flags = {a.flag for a in op.arguments}
    for part in cmd_parts[1:]:
        if part.startswith(("<", "[")):
            continue
        if part.startswith("-"):
            if part not in arg_flags and part not in tokens:
                tokens.append(part)
        else:
            tokens.append(part)

    # Map parameters to command flags / positional arguments
    # (S03-F03/S03-F04: shared builder — bool flags emit on truthiness,
    # non-bool flags only when they differ from the parser-accurate default).
    tokens.extend(build_operation_tokens(op, params))

    # Target subparser inspection for intelligent checkpoint appending (S5-04):
    # the injection consults the real parser (via the operations/parser
    # registry helper) so the model lands on the command's ACTUAL model flag —
    # including `--checkpoint-path` (bench selfplay) — and the user is told
    # when the selection cannot apply at all (test soak/guardrails, bench
    # pipelined) instead of it being silently dropped.
    if model_path and op.requires_model != "none":
        from python.cli.combinations import POSITIONAL_MODEL, find_op_model_target

        curr: argparse.ArgumentParser = parser
        for tok in tokens:
            subaction = next(
                (a for a in curr._actions if isinstance(a, argparse._SubParsersAction)), None
            )
            if subaction and tok in subaction.choices:
                curr = subaction.choices[tok]
            else:
                break

        option_strings: set[str] = set()
        positional_dests: list[str] = []
        for action in curr._actions:
            if action.option_strings:
                option_strings.update(action.option_strings)
            elif action.dest != "help":
                positional_dests.append(action.dest)

        model_target = find_op_model_target(op)
        if model_target == "--checkpoint" and "--checkpoint" not in tokens:
            tokens.extend(["--checkpoint", str(model_path)])
        elif model_target == "--checkpoint-path" and "--checkpoint-path" not in tokens:
            tokens.extend(["--checkpoint-path", str(model_path)])
        elif model_target == POSITIONAL_MODEL and any(
            dest in ("checkpoint", "model_path", "model") for dest in positional_dests
        ):
            if not any(str(model_path) in t or ".pt" in t for t in tokens):
                tokens.append(str(model_path))
        elif model_target == "--resume" and "--resume" not in tokens:
            tokens.extend(["--resume", str(model_path)])
        else:
            # No model flag on the target command: the selection genuinely
            # cannot apply (e.g. `test soak`, `test guardrails`, `bench
            # pipelined`).  Say so loudly instead of silently discarding it.
            console.print(
                f"[yellow]Note:[/] the selected model [cyan]{model_path.name}[/cyan] cannot be "
                f"applied to '{op.id}' — this command exposes no model-checkpoint flag and will "
                f"use its own default model resolution."
            )

    # Honour the global --config the menu was launched with (ZC-031).
    tokens = with_global_config(tokens, _INTERACTIVE_CONFIG_PATH)
    console.print(f"[dim]Executing: zeropawn {' '.join(tokens)}[/dim]")

    try:
        sub_args = parser.parse_args(tokens)

        # Resolve configuration honoring strict 5-tier precedence (ZC-118):
        from python.cli.config import propagate_resolved_to_args, resolve_configuration
        from python.cli.presets import get_preset_by_id

        preset_dict = None
        preset_id = getattr(sub_args, "preset", None)
        if preset_id:
            preset_dict = get_preset_by_id(preset_id)

        resolved = resolve_configuration(
            command_name=getattr(sub_args, "command", "") or (tokens[0] if tokens else ""),
            cli_args=sub_args,
            preset_dict=preset_dict,
            config_path=getattr(sub_args, "config", None),
            raw_argv=tokens,
            parser=parser,
        )
        setattr(sub_args, "_resolved_config", resolved)
        propagate_resolved_to_args(resolved, sub_args, parser=parser)

        if hasattr(sub_args, "func"):
            return sub_args.func(sub_args)
        else:
            console.print("[bold red]Command has no execution function.[/bold red]")
            return 1
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Operation cancelled by user.[/bold yellow]")
        return 130
    except Exception as e:
        logging.getLogger(__name__).exception("interactive operation failed: %s", e)
        console.print(f"\n[bold red]Execution error: {e}[/bold red]")
        return 1
    finally:
        # Crucial: Immediately reclaim GPU VRAM cache and host RAM after every operation
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass


def launch_preset_quick(preset_id: str) -> int:
    """Path A: Quick Run of a preset."""
    from python.cli.presets import preset_launch_tokens

    p = get_preset_by_id(preset_id)
    if not p:
        console.print(f"[bold red]Preset '{preset_id}' not found.[/bold red]")
        return 1

    parser = build_parser()
    # Single-source token builder (S5-03): identical to the tokens validated
    # at save time and to the `presets run` path.
    tokens = preset_launch_tokens(p)
    # S03-F08: honour the interactive menu's global --config here too, like
    # every other launch path (ZC-031 threads _INTERACTIVE_CONFIG_PATH into
    # the operation path; Path A silently dropped it).
    tokens = with_global_config(tokens, _INTERACTIVE_CONFIG_PATH)

    console.print(
        Panel(
            f"[bold cyan]Quick Running Preset:[/] {p['name']}\n[dim]Command: zeropawn {' '.join(tokens)}[/dim]",
            box=box.ROUNDED,
            border_style="green",
        )
    )

    try:
        sub_args = parser.parse_args(tokens)

        from python.cli.config import propagate_resolved_to_args, resolve_configuration

        resolved = resolve_configuration(
            command_name=getattr(sub_args, "command", "") or (tokens[0] if tokens else ""),
            cli_args=sub_args,
            preset_dict=p,
            config_path=getattr(sub_args, "config", None),
            raw_argv=tokens,
            parser=parser,
        )
        setattr(sub_args, "_resolved_config", resolved)
        propagate_resolved_to_args(resolved, sub_args, parser=parser)

        if hasattr(sub_args, "func"):
            return sub_args.func(sub_args)
        else:
            return 1
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1
    except KeyboardInterrupt:
        console.print("\n[bold yellow]Operation interrupted.[/bold yellow]")
        return 130
    finally:
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass


def get_initial_params_for_op(op: OperationDef) -> Dict[str, Any]:
    """Retrieve initial parameters for an operation, honoring resolved configuration tiers.

    Interactive Quick Run previously read any overridden value regardless of the
    field's ``applicable_workflows``, so e.g. ``training.batch_size`` leaked into
    ``puzzles eval`` (ZC-031). Values whose field does not apply to this command
    are ignored and the operation's own default is used.
    """
    from python.cli.config import CONFIG_REGISTRY, resolve_configuration

    cmd_parts = op.direct_command.split()
    cmd_name = ""
    if cmd_parts:
        if cmd_parts[0] in ("chess", "zeropawn"):
            cmd_parts = cmd_parts[1:]
        if cmd_parts:
            cmd_name = cmd_parts[0]

    resolved = resolve_configuration(command_name=cmd_name)
    params: Dict[str, Any] = {}
    for arg in op.arguments:
        rec = resolved.get_record(arg.name)
        if rec is None and hasattr(arg, "flag") and arg.flag:
            flag_derived = arg.flag.lstrip("-").replace("-", "_")
            rec = resolved.get_record(flag_derived)
        if rec is not None and rec.is_override:
            field = CONFIG_REGISTRY.get(getattr(rec, "key", ""))
            applies = field is None or not field.applicable_workflows or (
                cmd_name in field.applicable_workflows
            )
            params[arg.name] = rec.effective_value if applies else arg.default
        else:
            params[arg.name] = arg.default
    return params


def run_operation_selection_flow(op: OperationDef, active_model: Optional[Path]) -> None:
    """Flow after an operation is selected: choose Quick Run, Wizard, Custom Args, or Preset."""
    while True:
        console.clear()
        console.print(
            Panel(
                f"[bold bright_cyan]{op.name}[/bold bright_cyan]\n"
                f"[white]{op.description}[/white]\n\n"
                f"[dim]Direct Command:[/] [cyan]{op.direct_command}[/cyan]\n"
                f"[dim]Category:[/] {op.category_name} | [dim]Model Requirement:[/] {op.requires_model.capitalize()}",
                title="[bold green]Operation Selection[/bold green]",
                box=box.ROUNDED,
                border_style="green",
            )
        )

        model_display = active_model.name if active_model else "None (Auto-detect)"
        console.print(f"[bold cyan]Active Model Checkpoint:[/] [yellow]{model_display}[/yellow]\n")

        console.print(
            "[bold cyan]Select Execution Mode:[/bold cyan]\n"
            "  [bold yellow][1][/bold yellow] Quick Run with Defaults\n"
            "  [bold yellow][2][/bold yellow] Configuration Wizard (Configure all arguments - Path B)\n"
            "  [bold yellow][3][/bold yellow] Advanced Custom Arguments String (Path C)\n"
            "  [bold yellow][O][/bold yellow] Complete Option Explorer (All arguments, types, constraints)\n"
            "  [bold yellow][E][/bold yellow] Exhaustive Combination Explorer (Enumerate valid combinations)\n"
            "  [bold yellow][V][/bold yellow] Generated Command Preview & Dry-Run Validation\n"
            "  [bold yellow][M][/bold yellow] Change Selected Model Checkpoint\n"
            "  [bold red][B][/bold red] Back to Category Menu\n"
        )

        try:
            choice = (
                console.input("[bold yellow]Select mode [1-3, O, E, V, M, B] > [/bold yellow]")
                .strip()
                .upper()
            )
        except (KeyboardInterrupt, EOFError):
            return

        if choice in ("B", "BACK", "Q"):
            return

        elif choice == "M" and op.requires_model != "none":
            chosen = select_model_interactive(default_path=active_model)
            if chosen:
                active_model = chosen

        elif choice == "O":
            from python.cli.discovery import get_command_catalog
            from python.cli.interactive_discovery import run_option_explorer

            node = get_command_catalog().get_command(op.direct_command)
            if node:
                run_option_explorer(node)
            else:
                console.print(
                    f"[bold red]Catalog node not found for {op.direct_command}[/bold red]"
                )
                wait_for_enter("Press [Enter] to continue...")

        elif choice == "E":
            from python.cli.discovery import get_command_catalog
            from python.cli.interactive_discovery import run_combination_explorer

            node = get_command_catalog().get_command(op.direct_command)
            if node:
                run_combination_explorer(node)
            else:
                console.print(
                    f"[bold red]Catalog node not found for {op.direct_command}[/bold red]"
                )
                wait_for_enter("Press [Enter] to continue...")

        elif choice == "V":
            from python.cli.combinations import SafeParserValidator
            import shlex

            cmd_tokens = [
                tok
                for tok in op.direct_command.split()
                if tok not in ("zeropawn", "chess") and not tok.startswith("<")
            ]
            default_params = {a.name: a.default for a in op.arguments}
            for a in op.arguments:
                val = default_params.get(a.name)
                if a.required or getattr(a, "is_positional", False):
                    if (
                        getattr(a, "is_positional", False)
                        and val is not None
                        and str(val).strip() != ""
                    ):
                        cmd_tokens.append(str(val))
                    elif not getattr(a, "is_positional", False):
                        if a.type == "bool" and val:
                            cmd_tokens.append(a.flag)
                        elif val is not None:
                            cmd_tokens.extend([a.flag, str(val)])
            if active_model and op.requires_model != "none":
                from python.cli.combinations import POSITIONAL_MODEL, find_op_model_target

                model_target = find_op_model_target(op)
                if model_target and model_target != POSITIONAL_MODEL:
                    cmd_tokens.extend([model_target, str(active_model)])
                elif model_target == POSITIONAL_MODEL:
                    cmd_tokens.append(str(active_model))
                # else: command has no model flag; preview honestly omits it

            preview_str = f"zeropawn {' '.join(shlex.quote(t) for t in cmd_tokens)}"
            ok, err = SafeParserValidator.validate_tokens(cmd_tokens)
            status_text = (
                "[bold green]VALID (Parser accepts command)[/bold green]"
                if ok
                else f"[bold red]INVALID: {err}[/bold red]"
            )
            console.print(
                Panel(
                    f"[bold cyan]Generated Command Preview:[/bold cyan]\n[white]{preview_str}[/white]\n\n"
                    f"[dim]Dry-Run Parser Validation:[/] {status_text}",
                    title="[bold green]Command Preview & Dry-Run[/bold green]",
                    box=box.ROUNDED,
                    border_style="green" if ok else "red",
                )
            )
            wait_for_enter("Press [Enter] to return to menu...")

        elif choice == "1":
            # Quick run
            default_params = get_initial_params_for_op(op)
            execute_operation_from_interactive(op, default_params, active_model)
            wait_for_enter("\nPress [Enter] to continue...")
            return

        elif choice == "2":
            # Wizard
            res = run_configuration_wizard(
                op, initial_model=active_model, config_path=_INTERACTIVE_CONFIG_PATH
            )
            if res is not None:
                params, chosen_model = res
                execute_operation_from_interactive(op, params, chosen_model)
                wait_for_enter("\nPress [Enter] to continue...")
            return

        elif choice == "3":
            # Custom arguments
            default_params = get_initial_params_for_op(op)
            updated = enter_custom_arguments_mode(op, default_params)
            if updated is not None:
                execute_operation_from_interactive(op, updated, active_model)
                wait_for_enter("\nPress [Enter] to continue...")
            return


def run_category_menu(category_id: int, active_model: Optional[Path]) -> None:
    """Display all operations within a selected category."""
    cat_name = CATEGORIES.get(category_id, f"Category {category_id}")
    ops = get_operations_by_category(category_id)

    while True:
        console.clear()
        console.print(
            Panel(
                f"[bold bright_cyan]{cat_name}[/bold bright_cyan]\n"
                f"[dim]Select an operation number to configure and run.[/dim]",
                title=f"[bold green]Category {category_id} / 10[/bold green]",
                box=box.ROUNDED,
                border_style=COLOR_BORDER,
            )
        )

        table = Table(box=box.ROUNDED, border_style=COLOR_BORDER, header_style="bold cyan")
        table.add_column("#", justify="right", style="bold yellow")
        table.add_column("Operation", style="bright_white")
        table.add_column("Direct CLI Command", style="cyan")
        table.add_column("Description", style="dim")

        op_map: Dict[int, OperationDef] = {}
        for idx, op in enumerate(ops, 1):
            table.add_row(
                str(idx),
                op.name,
                op.direct_command,
                op.description[:55],
            )
            op_map[idx] = op

        console.print(table)
        console.print("[dim]Enter [B] to return to Main Menu.[/dim]")

        try:
            choice = (
                console.input(f"[bold yellow]Select operation [1-{len(ops)}, B] > [/bold yellow]")
                .strip()
                .upper()
            )
        except (KeyboardInterrupt, EOFError):
            return

        if choice in ("B", "BACK", "Q"):
            return

        if choice.isdigit():
            idx_int = int(choice)
            if idx_int in op_map:
                run_operation_selection_flow(op_map[idx_int], active_model)
            else:
                console.print(f"[bold red]Selection {idx_int} out of range.[/bold red]")
                wait_for_enter("Press [Enter] to continue...")


def run_interactive_menu(config_path: Optional[str] = None) -> int:
    """Rich-powered Interactive Control Center for ZeroPawn.

    ``config_path`` is the global ``--config`` file the menu was launched with;
    it is threaded into Quick Run, the Wizard and generated subcommand argv
    (ZC-031).
    """
    global _INTERACTIVE_CONFIG_PATH
    _INTERACTIVE_CONFIG_PATH = config_path
    # Quiet lookup: the menu must render even when no designated default
    # exists; load paths surface the full diagnostic instead.
    active_model: Optional[Path] = try_get_default_model_path()

    while True:
        try:
            console.clear()
            print_app_banner()
            console.print(render_hardware_panel())

            model_name = active_model.name if active_model else "None (Auto-detected)"
            console.print(f"[dim]Active Model: [bold cyan]{model_name}[/bold cyan][/dim]\n")

            menu_table = Table(
                title="[bold bright_cyan]Main Operation Categories[/bold bright_cyan]",
                box=box.ROUNDED,
                border_style=COLOR_BORDER,
                header_style="bold cyan",
                padding=(0, 2),
            )
            menu_table.add_column("#", justify="right", style="bold yellow")
            menu_table.add_column("Category", style="bright_white")
            menu_table.add_column("Scope / Capabilities", style="dim")

            cat_descriptions = {
                1: "Phase 4 Self-play, Supervised Warm-start, Fine-tuning, Connect 4",
                2: "Lichess PGN download, Filtering, Memmaps, Tactics, Opening Books",
                3: "List checkpoints, inspect layers/parameters, compare model checkpoints",
                4: "Stockfish matches, Live moves viewer, Human vs AI, Elo baselines",
                5: "Throughput benchmarks, batch sizes, pipelined dispatcher, sweeps",
                6: "Tactical puzzle solver, Model lag, NN cache curve, Syzygy tablebases",
                7: "Pytest suites, Guardrails, Differential testing, Soak tests, Parity",
                8: "Run built-in quick presets (Path A), manage persistent user presets",
                9: "System health, Resignation diagnostics, Value signs, Profiling",
                10: "Cleanup temporary buffers, UCI protocol engine mode, Janitor",
            }

            for c_id in range(1, 11):
                menu_table.add_row(
                    str(c_id),
                    CATEGORIES[c_id],
                    cat_descriptions.get(c_id, ""),
                )

            console.print(menu_table)

            nav_text = (
                "[bold cyan]Exploration Gates:[/bold cyan]  "
                "[bold yellow][C][/bold yellow] Complete Command Browser (114+ Commands)  |  "
                "[bold yellow][B][/bold yellow] Argument Builder  |  "
                "[bold yellow][E][/bold yellow] Combination Explorer\n"
                "[bold cyan]Quick Actions:[/bold cyan]      "
                "[bold yellow][P][/bold yellow] Quick Presets (Path A)  |  "
                "[bold yellow][M][/bold yellow] Model Manager  |  "
                "[bold yellow][S][/bold yellow] System Status  |  "
                "[bold red][Q][/bold red] Exit"
            )
            console.print(Panel(nav_text, box=box.ROUNDED, border_style="dim", padding=(0, 1)))

            choice = (
                console.input(
                    "[bold yellow]Select category [1-10] or Action [C, B, E, P, M, S, Q] > [/bold yellow]"
                )
                .strip()
                .upper()
            )

            if choice in ("Q", "QUIT", "EXIT"):
                console.print("[bold cyan]Goodbye![/bold cyan]")
                return 0

            elif choice == "C":
                # Complete Command Browser (114+ commands)
                from python.cli.interactive_discovery import run_command_browser

                run_command_browser()

            elif choice == "B":
                # Interactive Argument Builder
                from python.cli.discovery import get_command_catalog
                from python.cli.interactive_discovery import run_argument_builder

                catalog = get_command_catalog()
                cmd_name = console.input(
                    "[bold cyan]Enter command name to configure (e.g. 'train' or 'data filter') > [/bold cyan]"
                ).strip()
                if cmd_name:
                    node = catalog.get_command(cmd_name)
                    if node:
                        run_argument_builder(node)
                    else:
                        console.print(f"[bold red]Command '{cmd_name}' not found.[/bold red]")
                        wait_for_enter("Press [Enter] to continue...")

            elif choice == "E":
                # Combination Explorer
                from python.cli.discovery import get_command_catalog
                from python.cli.interactive_discovery import run_combination_explorer

                catalog = get_command_catalog()
                cmd_name = console.input(
                    "[bold cyan]Enter command name to explore combinations (e.g. 'train' or 'match run') > [/bold cyan]"
                ).strip()
                if cmd_name:
                    node = catalog.get_command(cmd_name)
                    if node:
                        run_combination_explorer(node)
                    else:
                        console.print(f"[bold red]Command '{cmd_name}' not found.[/bold red]")
                        wait_for_enter("Press [Enter] to continue...")

            elif choice == "P":
                # Quick Presets Launcher (Path A)
                console.clear()
                items = render_presets_table()
                p_choice = console.input(
                    "[bold yellow]Enter Preset # to launch immediately (or Enter to cancel) > [/bold yellow]"
                ).strip()
                if p_choice.isdigit():
                    p_idx = int(p_choice)
                    matching = [p_info for idx, pid, p_info in items if idx == p_idx]
                    if matching:
                        launch_preset_quick(matching[0]["id"])
                        wait_for_enter("\nPress [Enter] to return to menu...")

            elif choice == "M":
                # Model manager
                chosen = select_model_interactive(default_path=active_model)
                if chosen:
                    active_model = chosen

            elif choice == "S":
                # System status
                parser = build_parser()
                sub_args = parser.parse_args(["status"])
                sub_args.func(sub_args)
                wait_for_enter("\nPress [Enter] to return to menu...")

            elif choice.isdigit():
                cat_int = int(choice)
                if 1 <= cat_int <= 10:
                    run_category_menu(cat_int, active_model)
                else:
                    console.print(f"[bold red]Selection {cat_int} out of range [1-10].[/bold red]")
                    wait_for_enter("Press [Enter] to continue...")

        except (KeyboardInterrupt, EOFError):
            console.print("\n[bold cyan]Goodbye![/bold cyan]")
            return 0
        except Exception as e:
            console.print(f"\n[bold red]Menu error: {e}[/bold red]")
            try:
                wait_for_enter("Press [Enter] to continue...")
            except (KeyboardInterrupt, EOFError):
                return 0

    return 0


#: Global options that consume the following argv token.
_GLOBAL_VALUE_FLAGS = {"--config", "--preset"}


def _invoked_uci(argv: List[str]) -> bool:
    """True when the first positional token is the ``uci`` subcommand.

    ZC-111: the previous check was ``argv[0] == "uci"``, so ``zeropawn
    --config x.json uci`` ran with RICH output and could write rich console
    text onto the UCI protocol stream. Global options may legitimately precede
    the subcommand, so scan past them (and their values) first.
    """
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--":
            return index + 1 < len(argv) and argv[index + 1] == "uci"
        if token.startswith("-"):
            name = token.split("=", 1)[0]
            if "=" in token:
                index += 1
            elif name in _GLOBAL_VALUE_FLAGS:
                index += 2
            else:
                index += 1
            continue
        return token == "uci"
    return False


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint."""
    setup_environment()
    # Importing python.cli.common must not install a log file handler
    # (ZC-147); the CLI configures logging once, here.
    from python.cli.common import setup_logging

    setup_logging()
    parser = build_parser()

    if argv is None:
        argv = sys.argv[1:]

    # If launched with no arguments, launch interactive control center in Rich mode
    if not argv:
        set_output_mode(OutputMode.RICH)
        return run_interactive_menu()

    # If running UCI mode, enforce strict protocol isolation
    if _invoked_uci(argv):
        set_output_mode(OutputMode.PROTOCOL)
    else:
        set_output_mode(OutputMode.RICH)

    try:
        args = parser.parse_args(argv)

        # Global flags may precede the subcommand (`zeropawn --config x uci`),
        # so the pre-parse argv[0] check misses it; enforce protocol output
        # once the command is known (ZC-111).
        if getattr(args, "command", None) == "uci":
            set_output_mode(OutputMode.PROTOCOL)

        # Always resolve configuration to honor strict 5-tier precedence:
        # Defaults < Config file < Presets < Environment variables < Explicit CLI overrides
        from python.cli.config import propagate_resolved_to_args, resolve_configuration

        preset_dict = None
        preset_id = getattr(args, "preset", None)
        if preset_id:
            from python.cli.presets import get_preset_by_id

            preset_dict = get_preset_by_id(preset_id)

        # CFG-02: an explicitly-passed --config file that does not exist is
        # reported loudly (stderr) instead of being silently ignored.  The
        # run stays non-fatal; lower tiers fill in.
        explicit_config = getattr(args, "config", None)
        if explicit_config and not Path(explicit_config).is_file():
            from python.cli.config import emit_config_warning

            emit_config_warning(
                f"Configuration file not found: {explicit_config} — continuing with "
                f"built-in defaults."
            )

        resolved = resolve_configuration(
            command_name=getattr(args, "command", "") or (argv[0] if argv else ""),
            cli_args=args,
            preset_dict=preset_dict,
            config_path=getattr(args, "config", None),
            raw_argv=argv,
            parser=parser,
        )
        setattr(args, "_resolved_config", resolved)

        # Propagate resolved non-default values back to args attributes if not
        # explicitly passed.  SA1-01/SA1-02 (2026-11-05): the loop now lives in
        # config.propagate_resolved_to_args and disambiguates per command — a
        # shared flag name (--batch-size on train vs match, --book/--no-book on
        # match) can no longer leak a value across tiers or invert a store_true
        # negation dest.
        propagate_resolved_to_args(resolved, args, parser=parser)

        if getattr(args, "print_resolved", False):
            if get_output_mode() != OutputMode.PROTOCOL:
                table = resolved.summary_table()
                console.print(table)

        if hasattr(args, "func"):
            return args.func(args)
        else:
            parser.print_help()
            return 0
    except KeyboardInterrupt:
        if get_output_mode() == OutputMode.PROTOCOL:
            err_console.print("Operation interrupted by user.", markup=False)
        else:
            print_warning("\nOperation interrupted by user.")
        return 130
    except Exception as e:
        logging.getLogger(__name__).exception(
            "command failed: %s", getattr(args, "command", "?")
        )
        if get_output_mode() == OutputMode.PROTOCOL:
            err_console.print(f"Command execution error: {e}", markup=False)
        else:
            print_error(f"Command execution error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
