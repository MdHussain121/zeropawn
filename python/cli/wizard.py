"""Interactive Configuration Wizard, Advanced Custom Argument Parser, and Quick Run for ZeroPawn."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich import box
from rich.panel import Panel
from rich.prompt import FloatPrompt, IntPrompt, Prompt
from rich.table import Table

from python.cli.models import select_model_interactive, try_get_default_model_path
from python.cli.operations import OpArgument, OperationDef
from python.cli.presets import save_preset
from python.cli.ui import COLOR_BORDER, console
from python.cli.common import wait_for_enter


_WIZARD_SESSION_STATE: Dict[str, Dict[str, Any]] = {}
_WIZARD_SELECTED_MODELS: Dict[str, Optional[Path]] = {}


def split_direct_command_tokens(op: OperationDef) -> Tuple[List[str], List[str]]:
    """Split ``op.direct_command`` into (command_toks, fixed_flag_toks).

    S06-F04: placeholders — and the value-carrying flags that precede them
    (e.g. "--epochs <N>") — are skipped here, because the parameter loop
    re-emits those flags with actual values. Keeping them (as the [V] preview
    once did) leaves orphan flags that fail parser validation for a perfectly
    valid configuration.
    """
    cmd_parts = op.direct_command.split()
    if cmd_parts and cmd_parts[0] in ("chess", "zeropawn"):
        cmd_parts = cmd_parts[1:]
    arg_flags = {a.flag for a in op.arguments}
    command_toks: List[str] = []
    fixed_flag_toks: List[str] = []
    i = 0
    while i < len(cmd_parts):
        part = cmd_parts[i]
        if part.startswith(("<", "[")):
            i += 1
            continue
        if part.startswith("-"):
            nxt = cmd_parts[i + 1] if i + 1 < len(cmd_parts) else None
            value_placeholder = nxt is not None and nxt.startswith(("<", "["))
            if part not in arg_flags and not value_placeholder:
                fixed_flag_toks.append(part)
            i += 2 if value_placeholder else 1
        else:
            command_toks.append(part)
            i += 1
    return command_toks, fixed_flag_toks


def build_preset_tokens(
    op: OperationDef,
    effective_params: Dict[str, Any],
    selected_model: Optional[Path],
) -> Tuple[List[str], Optional[str]]:
    """Build the CLI token list for saving ``op`` as a preset (S5-03 / S5-04).

    The stored preset must be launchable verbatim by the CLI parser, so the
    token list is built from the op's direct command tokens (never ``op.id``,
    which is not a CLI command), the changed/required parameters, and the
    selected model injected into the op's ACTUAL model flag.

    Returns ``(tokens, note)``: ``tokens`` is the full argv after the
    program name; ``note`` is an optional human-readable warning (set when
    the selected model cannot apply because the command has no model flag).
    """
    from python.cli.combinations import POSITIONAL_MODEL, find_op_model_target

    # Leading command tokens + genuinely fixed flags from the operations
    # registry's direct_command.  Placeholders (and the value-carrying flags
    # that precede them, e.g. "--epochs <N>") are skipped: the parameter loop
    # below re-emits those flags with the actual values.
    command_toks, fixed_flag_toks = split_direct_command_tokens(op)

    # Changed parameters -> flags (same rule as the [V] preview, including
    # required arguments).
    arg_list: List[str] = []
    for a in op.arguments:
        val = effective_params.get(a.name, a.default)
        if getattr(a, "is_positional", False):
            if val is not None and str(val).strip() != "":
                arg_list.append(str(val))
        elif val != a.default or a.required:
            if a.type == "bool":
                if val:
                    arg_list.append(a.flag)
                else:
                    # Emit --no-<flag> when default=True option is deselected (ZC-228)
                    flag_name = a.flag.lstrip("-")
                    neg_flag = f"--{flag_name[3:]}" if flag_name.startswith("no-") else f"--no-{flag_name}"
                    arg_list.append(neg_flag)
            elif val is not None:
                arg_list.extend([a.flag, str(val)])

    # Model selection -> the op's ACTUAL model flag (S5-04), not a blind
    # --checkpoint.
    model_toks: List[str] = []
    note: Optional[str] = None
    if selected_model and op.requires_model != "none":
        model_target = find_op_model_target(op)
        if model_target == POSITIONAL_MODEL:
            model_toks = [str(selected_model)]
        elif model_target:
            model_toks = [model_target, str(selected_model)]
        else:
            note = (
                f"The selected model cannot apply to '{op.id}' "
                f"(no model-checkpoint flag on this command); saving without it."
            )

    return command_toks + fixed_flag_toks + arg_list + model_toks, note


def wizard_resolved_config(command_name: str, config_path: Optional[str] = None):
    """Resolve defaults for the wizard, honouring the global --config path.

    ZC-031: the wizard called ``resolve_configuration`` without a config path,
    so ``zeropawn --config my.json`` then choosing an operation in the
    interactive menu silently used built-in/env defaults instead of the file.
    """
    from python.cli.config import resolve_configuration

    return resolve_configuration(command_name=command_name, config_path=config_path)


def run_configuration_wizard(
    op: OperationDef,
    initial_params: Optional[Dict[str, Any]] = None,
    initial_model: Optional[Path] = None,
    config_path: Optional[str] = None,
) -> Optional[Tuple[Dict[str, Any], Optional[Path]]]:
    """Path B: Interactive Configuration Wizard.

    Presents all supported, meaningful options for the operation.
    Supports editing individual fields, resetting, model selection,
    reviewing before execution, and saving as preset.
    Retains session state across Back [B] navigation.
    """
    effective_params: Dict[str, Any] = {}
    if initial_params:
        effective_params = dict(initial_params)
    elif op.id in _WIZARD_SESSION_STATE:
        effective_params = dict(_WIZARD_SESSION_STATE[op.id])
    else:
        cmd_parts = op.direct_command.split()
        cmd_name = ""
        if cmd_parts:
            if cmd_parts[0] in ("chess", "zeropawn"):
                cmd_parts = cmd_parts[1:]
            if cmd_parts:
                cmd_name = cmd_parts[0]

        resolved = wizard_resolved_config(cmd_name, config_path=config_path)
        for arg in op.arguments:
            rec = resolved.get_record(arg.name)
            if rec is None and hasattr(arg, "flag") and arg.flag:
                flag_derived = arg.flag.lstrip("-").replace("-", "_")
                rec = resolved.get_record(flag_derived)
            if rec is not None and rec.is_override:
                effective_params[arg.name] = rec.effective_value
            else:
                effective_params[arg.name] = arg.default

    selected_model: Optional[Path] = initial_model
    if selected_model is None and op.id in _WIZARD_SELECTED_MODELS:
        selected_model = _WIZARD_SELECTED_MODELS[op.id]
    if op.requires_model in ("required", "optional") and selected_model is None:
        # Quiet lookup: the wizard keeps working without a designated model
        # (the operator picks one explicitly in the model-selection step).
        selected_model = try_get_default_model_path()

    while True:
        console.clear()
        console.print(
            Panel(
                f"[bold bright_cyan]{op.name}[/bold bright_cyan]\n[italic white]{op.description}[/italic white]",
                title="[bold green]Configuration Wizard (Path B)[/bold green]",
                box=box.ROUNDED,
                border_style="green",
            )
        )

        table = Table(
            title="Configurable Operation Arguments",
            box=box.ROUNDED,
            border_style=COLOR_BORDER,
            header_style="bold cyan",
            padding=(0, 1),
        )
        table.add_column("#", justify="right", style="bold yellow")
        table.add_column("Argument", style="bright_white")
        table.add_column("Flag", style="cyan")
        table.add_column("Current Value", style="bold yellow")
        table.add_column("Default", style="dim")
        table.add_column("Type / Range", style="dim")
        table.add_column("Description", style="dim")

        row_map: Dict[int, OpArgument] = {}
        idx = 1
        for arg in op.arguments:
            curr_val = effective_params.get(arg.name, arg.default)
            flag_disp = f"<{arg.name}>" if getattr(arg, "is_positional", False) else arg.flag
            if arg.min_val is not None and arg.max_val is not None:
                range_str = f"[{arg.min_val}..{arg.max_val}]"
            elif arg.min_val is not None:
                range_str = f">={arg.min_val}"
            elif arg.max_val is not None:
                range_str = f"<={arg.max_val}"
            elif arg.choices:
                range_str = f"[{', '.join(str(c) for c in arg.choices)}]"
            else:
                range_str = arg.type
            table.add_row(
                str(idx),
                arg.name,
                flag_disp,
                str(curr_val),
                str(arg.default),
                range_str,
                arg.help,
            )
            row_map[idx] = arg
            idx += 1

        if op.requires_model != "none":
            model_name = (
                selected_model.name if selected_model else "[yellow]None (Select model)[/yellow]"
            )
            model_req = (
                "[bold red]Required[/bold red]"
                if op.requires_model == "required"
                else "[dim]Optional[/dim]"
            )
            table.add_row(
                "M",
                "Model Checkpoint",
                "--checkpoint",
                model_name,
                "best_model.pt",
                model_req,
                "Neural network weights checkpoint",
            )

        console.print(table)

        console.print(
            "\n[bold cyan]Actions:[/bold cyan]\n"
            "  [bold yellow][1-N][/bold yellow] Edit specific argument\n"
            f"  [bold yellow][M][/bold yellow]   Select/Change Model Checkpoint ({'Active' if op.requires_model != 'none' else 'Disabled'})\n"
            "  [bold yellow][E][/bold yellow]   Combination Explorer (Enumerate all valid combinations)\n"
            "  [bold yellow][V][/bold yellow]   Preview Generated Command & Dry-Run\n"
            "  [bold yellow][A][/bold yellow]   Advanced Custom Arguments Mode (Path C)\n"
            "  [bold yellow][S][/bold yellow]   Save current configuration as Preset\n"
            "  [bold yellow][R][/bold yellow]   Reset all arguments to defaults\n"
            "  [bold green][X][/bold green]   Execute Operation Now\n"
            "  [bold cyan][B][/bold cyan]   Back (retains session state)\n"
            "  [bold yellow][C][/bold yellow]   Cancel (abandons changes)\n"
            "  [bold red][Q][/bold red]   Quit / Exit\n"
        )

        try:
            choice = console.input("[bold yellow]Enter selection > [/bold yellow]").strip().upper()
        except (KeyboardInterrupt, EOFError):
            return None

        if choice in ("B", "BACK"):
            _WIZARD_SESSION_STATE[op.id] = dict(effective_params)
            _WIZARD_SELECTED_MODELS[op.id] = selected_model
            return None

        elif choice in ("C", "CANCEL"):
            _WIZARD_SESSION_STATE.pop(op.id, None)
            _WIZARD_SELECTED_MODELS.pop(op.id, None)
            console.print("[dim]Changes abandoned.[/dim]")
            return None

        elif choice in ("Q", "QUIT", "EXIT"):
            return None

        elif choice in ("X", "EXECUTE", "RUN", ""):
            # Review and execute
            if op.requires_model == "required" and selected_model is None:
                console.print(
                    "[bold red]This operation requires a model checkpoint. Please select one [M].[/bold red]"
                )
                wait_for_enter("Press [Enter] to continue...")
                continue
            _WIZARD_SESSION_STATE[op.id] = dict(effective_params)
            _WIZARD_SELECTED_MODELS[op.id] = selected_model
            return effective_params, selected_model

        elif choice == "E":
            # Combination Explorer for this operation
            from python.cli.discovery import get_command_catalog
            from python.cli.interactive_discovery import run_combination_explorer

            catalog = get_command_catalog()
            node = catalog.get_command(op.direct_command)
            if node:
                run_combination_explorer(node)
            else:
                console.print(
                    f"[bold red]Could not find parser node for {op.direct_command}[/bold red]"
                )
                wait_for_enter("Press [Enter] to continue...")

        elif choice == "V":
            # Preview and dry-run
            from python.cli.combinations import SafeParserValidator

            # S06-F04: skip value-carrying flags whose next token is a
            # placeholder (the parameter loop re-emits them with values) —
            # same splitting rule as build_preset_tokens.
            _cmd_toks, _fixed_toks = split_direct_command_tokens(op)
            cmd_tokens = _cmd_toks + _fixed_toks
            for a in op.arguments:
                val = effective_params.get(a.name, a.default)
                if val != a.default or a.required:
                    if getattr(a, "is_positional", False):
                        if val is not None and str(val).strip() != "":
                            cmd_tokens.append(str(val))
                    elif a.type == "bool":
                        if val:
                            cmd_tokens.append(a.flag)
                        else:
                            # Emit --no-<flag> when default=True option is deselected (ZC-228)
                            flag_name = a.flag.lstrip("-")
                            neg_flag = f"--{flag_name[3:]}" if flag_name.startswith("no-") else f"--no-{flag_name}"
                            cmd_tokens.append(neg_flag)
                    elif val is not None:
                        cmd_tokens.extend([a.flag, str(val)])
            if selected_model and op.requires_model != "none":
                from python.cli.combinations import POSITIONAL_MODEL, find_op_model_target

                model_target = find_op_model_target(op)
                if model_target == POSITIONAL_MODEL:
                    cmd_tokens.append(str(selected_model))
                elif model_target:
                    cmd_tokens.extend([model_target, str(selected_model)])
                # else: the command exposes no model flag; preview honestly
                # omits the selection instead of showing an invalid flag.

            preview_str = f"zeropawn {' '.join(shlex.quote(t) for t in cmd_tokens)}"
            ok, err = SafeParserValidator.validate_tokens(cmd_tokens)
            status_text = (
                "[bold green]VALID (Parser accepts command)[/bold green]"
                if ok
                else f"[bold red]INVALID: {err}[/bold red]"
            )
            console.print(
                Panel(
                    f"[bold cyan]Command Preview:[/bold cyan]\n[white]{preview_str}[/white]\n\n"
                    f"[dim]Parser Validation Status:[/] {status_text}",
                    title="[bold green]Command Preview & Dry-Run[/bold green]",
                    box=box.ROUNDED,
                    border_style="green" if ok else "red",
                )
            )
            wait_for_enter("Press [Enter] to return to Wizard...")

        elif (
            choice == "M" or (choice.isdigit() and int(choice) == idx)
        ) and op.requires_model != "none":
            chosen = select_model_interactive(default_path=selected_model)
            if chosen is not None:
                selected_model = chosen

        elif choice in ("A", "ADVANCED"):
            # Advanced custom arguments
            updated = enter_custom_arguments_mode(op, effective_params)
            if updated is not None:
                effective_params = updated

        elif choice == "S":
            # Save as preset (S5-03): store the op's direct COMMAND tokens —
            # never op.id, which is not a CLI command token — dry-parse the
            # full token list against the real parser, and refuse to persist
            # an unlaunchable preset.
            from python.cli.combinations import SafeParserValidator
            from python.cli.presets import split_preset_tokens

            p_name = console.input("[bold cyan]Enter preset name: [/bold cyan]").strip()
            if p_name:
                p_id = p_name.lower().replace(" ", "-")
                full_tokens, note = build_preset_tokens(op, effective_params, selected_model)
                if note:
                    console.print(f"[yellow]{note}[/yellow]")
                ok, err = SafeParserValidator.validate_tokens(full_tokens)
                if not ok:
                    console.print(
                        f"[bold red]Refusing to save preset '{p_name}': the generated command "
                        f"is not launchable.[/bold red]\n"
                        f"[red]Command:[/] zeropawn {' '.join(full_tokens)}\n"
                        f"[red]Parser error:[/] {err}"
                    )
                elif not full_tokens:
                    console.print("[bold red]Refusing to save an empty command.[/bold red]")
                else:
                    # Storage shape consumed by both launch paths
                    # (launch_preset_quick / presets run) — split so that
                    # preset_launch_tokens reproduces full_tokens verbatim.
                    operation, subcommand, args = split_preset_tokens(full_tokens)
                    ok = save_preset(
                        preset_id=p_id,
                        name=p_name,
                        description=f"User preset for {op.name}",
                        operation=operation,
                        args=args,
                        parameters=effective_params,
                        model=str(selected_model) if selected_model else None,
                        subcommand=subcommand,
                    )
                    if ok:
                        console.print(
                            f"[bold green]Preset '{p_name}' saved successfully![/bold green]"
                        )
                wait_for_enter("Press [Enter] to continue...")

        elif choice == "R":
            for a in op.arguments:
                effective_params[a.name] = a.default
            console.print("[bold green]Reset all fields to defaults.[/bold green]")

        elif choice.isdigit():
            val_idx = int(choice)
            if val_idx in row_map:
                target_arg = row_map[val_idx]
                curr_val = effective_params[target_arg.name]

                if target_arg.type == "bool":
                    # Toggle boolean
                    new_bool = not curr_val
                    effective_params[target_arg.name] = new_bool
                elif target_arg.type == "int":
                    new_int = IntPrompt.ask(
                        f"Enter new value for [cyan]{target_arg.name}[/cyan]",
                        default=int(curr_val) if curr_val is not None else 0,
                    )
                    if target_arg.min_val is not None and new_int < target_arg.min_val:
                        console.print(f"[yellow]Clamped to minimum {target_arg.min_val}[/yellow]")
                        new_int = int(target_arg.min_val)
                    if target_arg.max_val is not None and new_int > target_arg.max_val:
                        console.print(f"[yellow]Clamped to maximum {target_arg.max_val}[/yellow]")
                        new_int = int(target_arg.max_val)
                    effective_params[target_arg.name] = new_int
                elif target_arg.type == "float":
                    new_float = FloatPrompt.ask(
                        f"Enter new value for [cyan]{target_arg.name}[/cyan]",
                        default=float(curr_val) if curr_val is not None else 0.0,
                    )
                    if target_arg.min_val is not None and new_float < target_arg.min_val:
                        new_float = float(target_arg.min_val)
                    if target_arg.max_val is not None and new_float > target_arg.max_val:
                        new_float = float(target_arg.max_val)
                    effective_params[target_arg.name] = new_float
                elif target_arg.type == "choice" and target_arg.choices:
                    console.print(f"Valid choices: {', '.join(target_arg.choices)}")
                    new_c = Prompt.ask(
                        f"Enter choice for [cyan]{target_arg.name}[/cyan]",
                        choices=target_arg.choices,
                        default=str(curr_val),
                    )
                    effective_params[target_arg.name] = new_c
                elif target_arg.type in ("str", "path"):
                    new_s = Prompt.ask(
                        f"Enter new value for [cyan]{target_arg.name}[/cyan]",
                        default=str(curr_val) if curr_val is not None else "",
                    )
                    effective_params[target_arg.name] = new_s
            else:
                max_opt = len(row_map)
                m_hint = (
                    f" or {idx} / M for Model Checkpoint" if op.requires_model != "none" else ""
                )
                console.print(
                    f"[bold red]Invalid selection '{choice}'. Enter 1-{max_opt}{m_hint}, or an action like X to execute.[/bold red]"
                )


def enter_custom_arguments_mode(
    op: OperationDef,
    current_params: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Path C: Advanced Custom Arguments Mode.

    Safely parses custom command-line string with shlex.split,
    preserves boundaries and paths with spaces, validates flags against op schema.
    """
    console.print(
        Panel(
            "[bold bright_cyan]Advanced Custom Arguments Mode (Path C)[/bold bright_cyan]\n"
            "Enter command-line arguments string (e.g. [cyan]--max-hours 12 --concurrent-games 24[/cyan])\n"
            "[dim]Press [Enter] with empty line to cancel.[/dim]",
            box=box.ROUNDED,
            border_style=COLOR_BORDER,
        )
    )

    try:
        raw_input = console.input("[bold yellow]Arguments > [/bold yellow]").strip()
    except (KeyboardInterrupt, EOFError):
        return None
    if not raw_input:
        return None

    try:
        tokens = shlex.split(raw_input)
    except ValueError as e:
        console.print(f"[bold red]Failed to parse arguments (unbalanced quotes):[/bold red] {e}")
        wait_for_enter("Press [Enter] to continue...")
        return None

    updated_params = dict(current_params)
    flag_to_arg: Dict[str, OpArgument] = {a.flag: a for a in op.arguments}
    neg_to_arg: Dict[str, OpArgument] = {}
    for a in op.arguments:
        if a.type == "bool" and a.flag:
            flag_name = a.flag.lstrip("-")
            neg_flag = f"--{flag_name[3:]}" if flag_name.startswith("no-") else f"--no-{flag_name}"
            neg_to_arg[neg_flag] = a

    i = 0
    unknown_flags = []
    while i < len(tokens):
        token = tokens[i]
        if token.startswith("-"):
            if token in flag_to_arg:
                arg_def = flag_to_arg[token]
                if arg_def.type == "bool":
                    updated_params[arg_def.name] = True
                    i += 1
                else:
                    if i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                        val_str = tokens[i + 1]
                        i += 2
                        try:
                            if arg_def.type == "int":
                                updated_params[arg_def.name] = int(val_str)
                            elif arg_def.type == "float":
                                updated_params[arg_def.name] = float(val_str)
                            else:
                                updated_params[arg_def.name] = val_str
                        except ValueError:
                            console.print(
                                f"[bold red]Invalid {arg_def.type} value '{val_str}' for flag {token}[/bold red]"
                            )
                    else:
                        console.print(f"[bold red]Flag {token} requires a value.[/bold red]")
                        i += 1
            elif token in neg_to_arg:
                arg_def = neg_to_arg[token]
                updated_params[arg_def.name] = False
                i += 1
            else:
                unknown_flags.append(token)
                i += 1
        else:
            i += 1

    if unknown_flags:
        console.print(
            f"[bold yellow]Warning: Ignored unrecognized flags: {', '.join(unknown_flags)}[/bold yellow]"
        )

    console.print("[bold green]Arguments parsed and applied successfully.[/bold green]")
    wait_for_enter("Press [Enter] to return to Wizard...")
    return updated_params
