"""Universal Configuration Management, Schema Registry, and 5-Tier Resolution Engine for ZeroPawn.

Precedence Rules (highest wins):
  1. Explicit CLI arguments (passed via command-line flags) — ALWAYS win over
     every lower tier, for every command (an explicitly-passed flag is never
     demoted by a field's applicable_workflows list; that list only governs
     whether the resolved-config display shows the row)
  2. Environment variables (ZEROPAWN_* with legacy CHESSRL_* fallback)
  3. Selected preset (from configs/presets.json or built-in presets)
  4. Configuration file values (configs/config.json or custom --config file)
  5. Built-in defaults

Every configuration field records its type, allowed values, description,
applicable workflows, runtime destination, and tracks provenance.

SA1-01 / SA1-02 (2026-11-05 pre-push audit): config-file/preset/env values
are pushed back onto the command's argparse namespace by
``propagate_resolved_to_args`` with two guarantees:

* Per-command namespace isolation — a record only reaches a command whose
  base name is in the field's ``applicable_workflows`` (or which the field
  explicitly lists in ``propagate_attrs``), so a flag name shared by two
  parsers with different meanings (``--batch-size`` on train vs match) can
  never leak a value across tiers.
* Inversion-correct targeting — fields may pin per-command propagation
  targets; ``eval.use_book`` writes the INVERTED boolean into the match
  parser's ``no_book`` store_true dest (the handler derives
  ``use_book = not args.no_book``) and never touches ``book`` (the
  ``eval.book_path`` path dest).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from rich import box
from rich.table import Table

from python.cli.ui import COLOR_BORDER
from python.common.env import get_env
from python.constants import FAST_SIMS, FULL_SIMS
from python.common.resource_paths import resolve_data_file


def _repo_root() -> Path:
    """Resolve repository root dynamically so test monkeypatches take effect."""
    import python.cli.common as _cli_common

    return Path(_cli_common.REPO_ROOT)


def get_default_config_file() -> Path:
    """Resolve the default config file path against the current REPO_ROOT."""
    return resolve_data_file(
        _repo_root() / "configs" / "config.json", "_data", "config.json"
    )


# The config file the operator maintains lives in the repository checkout.
# S6-01: resolution goes through the shared repo-first/package-data fallback
# (configs/config.json is not shipped today, so this is byte-identical for
# every current context — but installed wheels now resolve consistently with
# the registry and presets instead of pointing at site-packages).


def emit_config_warning(message: str) -> None:
    """Emit a loud, plain-text configuration warning on stderr.

    stderr (not the Rich console on stdout) so the warning stays visible even
    when stdout is consumed by protocol/JSON output (CFG-01/CFG-02).  All
    configuration diagnostics are non-fatal by design: operators must always
    be able to run their command.
    """
    print(f"WARNING: {message}", file=sys.stderr)


@dataclass
class ConfigField:
    """Specification of a single recognized configuration field."""

    key: str  # Dotted canonical key (e.g. 'training.max_hours')
    alias: str  # Flattened alias (e.g. 'max_hours')
    type_name: str  # 'int', 'float', 'bool', 'str', 'choice', 'path'
    default: Any  # Implementation default value
    description: str  # Purpose and runtime effect
    applicable_workflows: List[str]  # Subcommands using this setting (e.g. ['train', 'bench'])
    cli_flags: List[str]  # Command-line flags mapping to this field (e.g. ['--max-hours'])
    runtime_dest: str  # Runtime component that consumes it
    min_val: Optional[Union[int, float]] = None
    max_val: Optional[Union[int, float]] = None
    choices: Optional[List[str]] = None
    # SA1-01/SA1-02 (2026-11-05): per-command propagation targets used by
    # propagate_resolved_to_args() to write config-file/preset/env values back
    # onto a command's argparse namespace.  Maps a command base name (or "*"
    # fallback) to an ordered ((attr_name, transform), ...) tuple with
    # transform in {"set", "negate"}; "negate" writes `not value` for
    # store_true negation flags whose dest carries the inverted semantic
    # (--no-book -> dest no_book).  An entry for a command also AUTHORIZES
    # propagation onto that command even when the command is absent from
    # applicable_workflows (which governs display and CLI-tier detection).
    # When None, targets are derived from (alias, key, flag-derived dests)
    # in registry order, all with the "set" transform.
    propagate_attrs: Optional[Dict[str, Tuple[Tuple[str, str], ...]]] = None

    def validate(self, val: Any) -> Tuple[bool, Optional[str]]:
        """Validate value against type and constraints."""
        if val is None:
            return True, None

        if self.type_name == "int":
            try:
                iv = int(val)
                if self.min_val is not None and iv < self.min_val:
                    return False, f"Value {iv} is below minimum {self.min_val}"
                if self.max_val is not None and iv > self.max_val:
                    return False, f"Value {iv} exceeds maximum {self.max_val}"
                return True, None
            except (ValueError, TypeError):
                return False, f"Cannot convert '{val}' to integer"

        elif self.type_name == "float":
            try:
                fv = float(val)
                if self.min_val is not None and fv < self.min_val:
                    return False, f"Value {fv} is below minimum {self.min_val}"
                if self.max_val is not None and fv > self.max_val:
                    return False, f"Value {fv} exceeds maximum {self.max_val}"
                return True, None
            except (ValueError, TypeError):
                return False, f"Cannot convert '{val}' to float"

        elif self.type_name == "bool":
            if isinstance(val, bool):
                return True, None
            if str(val).lower() in ("true", "1", "yes", "y", "enable", "enabled"):
                return True, None
            if str(val).lower() in ("false", "0", "no", "n", "disable", "disabled"):
                return True, None
            return False, f"Cannot parse '{val}' as boolean"

        elif self.type_name == "choice":
            if self.choices and str(val) not in self.choices:
                return False, f"Value '{val}' must be one of: {', '.join(self.choices)}"
            return True, None

        elif self.type_name in ("str", "path"):
            return True, None

        return True, None

    def coerce(self, val: Any) -> Any:
        """Coerce string/raw value to proper Python type."""
        if val is None:
            return None
        if self.type_name == "int":
            try:
                # S03-F15: int() silently truncates a fractional float (3.7 -> 3);
                # say so loudly instead of altering the value invisibly.
                if isinstance(val, float) and not val.is_integer():
                    emit_config_warning(
                        f"Truncating fractional value {val!r} for integer field "
                        f"'{self.key}' to {int(val)}."
                    )
                return int(val)
            except (ValueError, TypeError):
                return val
        elif self.type_name == "float":
            try:
                return float(val)
            except (ValueError, TypeError):
                return val
        elif self.type_name == "bool":
            if isinstance(val, bool):
                return val
            return str(val).lower() in ("true", "1", "yes", "y", "enable", "enabled")
        elif self.type_name in ("str", "choice", "path"):
            return str(val)
        return val


# ── Canonical Configuration Registry ───────────────────────────────────────
CONFIG_REGISTRY: Dict[str, ConfigField] = {
    # ── System & Hardware ──
    "system.device": ConfigField(
        key="system.device",
        alias="device",
        type_name="choice",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        description="Execution compute device for neural network inference and training",
        applicable_workflows=["train", "supervised", "match", "bench", "eval", "puzzles", "uci"],
        cli_flags=["--device"],
        runtime_dest="resolve_device() -> torch.device",
        # SA1-02 companion: the `search` command consumes --device too but is
        # absent from the display list (S5-01 test pins that absence), so the
        # env/config propagation authorization is pinned here instead.
        propagate_attrs={"search": (("device", "set"),)},
    ),
    "system.train_device": ConfigField(
        key="system.train_device",
        alias="train_device",
        type_name="choice",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        description="Dedicated compute device for RL neural network training (Modes A-F)",
        applicable_workflows=["train"],
        cli_flags=["--train-device"],
        runtime_dest="RLTrainer.device",
    ),
    "system.infer_device": ConfigField(
        key="system.infer_device",
        alias="infer_device",
        type_name="choice",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        description="Dedicated compute device for self-play inference server (Modes A-F)",
        applicable_workflows=["train", "bench"],
        cli_flags=["--infer-device"],
        runtime_dest="InferenceServer.device",
    ),
    # NOTE (S3-03 remediation): the previously declared fields system.precision
    # and system.channels_last were removed — they were consumed nowhere (no
    # parser flag, no args consumer) and setting them was a silent no-op.
    # Their effective behavior is hardcoded: bf16 autocast iff device=="cuda"
    # at scripts/run_phase4_rl.py:831,928 (and every eval/UCI/search path),
    # channels_last applied on CUDA in eval_callbacks/commands_search and
    # defaulted True inside InferenceServer.
    "system.seed": ConfigField(
        key="system.seed",
        alias="seed",
        type_name="int",
        default=None,
        description="Global RNG seed for reproducible experiments and search",
        applicable_workflows=["train", "supervised", "match", "test"],
        cli_flags=["--seed"],
        runtime_dest="torch.manual_seed() / np.random.seed() / zeropawn_cpp.MCTSConfig.seed",
    ),
    # ── Model Architecture ──
    "model.num_blocks": ConfigField(
        key="model.num_blocks",
        alias="num_blocks",
        type_name="int",
        default=12,
        min_val=2,
        max_val=40,
        description="Number of residual blocks in the ChessNet backbone",
        applicable_workflows=["train", "supervised", "models"],
        cli_flags=["--num-blocks"],
        runtime_dest="ChessNet(num_blocks=...)",
    ),
    "model.num_filters": ConfigField(
        key="model.num_filters",
        alias="num_filters",
        type_name="int",
        default=128,
        min_val=32,
        max_val=512,
        description="Number of convolutional filters per residual block",
        applicable_workflows=["train", "supervised", "models"],
        cli_flags=["--num-filters"],
        runtime_dest="ChessNet(num_filters=...)",
    ),
    "model.checkpoint": ConfigField(
        key="model.checkpoint",
        alias="checkpoint",
        type_name="path",
        default=None,
        description="Path to default neural network checkpoint weights (None resolves via registry)",
        applicable_workflows=["train", "match", "eval", "puzzles", "bench", "models", "uci"],
        cli_flags=["--checkpoint", "-c", "--weights", "--resume"],
        runtime_dest="load_engine_model()",
        # `supervised` (weights-only warm start) and `search` consume the same
        # model-checkpoint concept but are not on the display list; keep their
        # env/config propagation authorized explicitly (SA1-02 companion).
        propagate_attrs={
            "supervised": (("checkpoint", "set"),),
            "search": (("checkpoint", "set"),),
        },
    ),
    "training.resume": ConfigField(
        key="training.resume",
        alias="resume",
        type_name="path",
        default=None,
        description="Path to checkpoint for full training-state resume (ZC-119)",
        applicable_workflows=["train", "supervised"],
        cli_flags=["--resume"],
        runtime_dest="Phase4Orchestrator.resume",
        propagate_attrs={
            "train": (("resume", "set"),),
            "supervised": (("checkpoint", "set"), ("resume", "set")),
        },
    ),
    # ── RL Training & Orchestration ──
    "training.max_hours": ConfigField(
        key="training.max_hours",
        alias="max_hours",
        type_name="float",
        default=72.0,
        min_val=0.0001,
        max_val=10000.0,
        description="Maximum training duration in wall-clock hours",
        applicable_workflows=["train"],
        cli_flags=["--max-hours"],
        runtime_dest="Phase4Orchestrator.max_hours",
    ),
    "training.batch_size": ConfigField(
        key="training.batch_size",
        alias="batch_size",
        type_name="int",
        default=512,
        min_val=16,
        max_val=4096,
        description="Neural network optimization effective batch size for gradient updates",
        applicable_workflows=["train", "supervised", "finetune"],
        cli_flags=["--batch-size"],
        runtime_dest="RLTrainer.batch_size / SupervisedTrainer.batch_size",
        # SA1-02: the --batch-size flag is ALSO the MCTS/match inference flag
        # (mcts.batch_size).  Propagation stays restricted to the training
        # workflows above, so a config/env training batch size can never leak
        # into a match/uci/puzzles/search namespace.
    ),
    "training.micro_batch_size": ConfigField(
        key="training.micro_batch_size",
        alias="micro_batch_size",
        type_name="int",
        default=None,
        min_val=1,
        max_val=2048,
        description="Physical micro-batch size for DataLoader forward/backward passes before accumulation",
        applicable_workflows=["train", "supervised"],
        cli_flags=["--micro-batch-size"],
        runtime_dest="train_supervised(micro_batch_size=...)",
    ),
    "training.gradient_accumulation_steps": ConfigField(
        key="training.gradient_accumulation_steps",
        alias="gradient_accumulation_steps",
        type_name="int",
        default=None,
        min_val=1,
        max_val=1024,
        description="Number of micro-batches accumulated before optimizer step",
        applicable_workflows=["train", "supervised"],
        cli_flags=["--gradient-accumulation-steps"],
        runtime_dest="train_supervised(gradient_accumulation_steps=...)",
    ),
    "training.lr": ConfigField(
        key="training.lr",
        alias="lr",
        type_name="float",
        default=0.0002,
        min_val=1e-7,
        max_val=1.0,
        description="Peak learning rate for AdamW/SGD optimizer",
        applicable_workflows=["train", "supervised", "finetune"],
        cli_flags=["--lr"],
        runtime_dest="RLTrainer.base_lr / SupervisedTrainer.base_lr",
    ),
    "training.min_lr": ConfigField(
        key="training.min_lr",
        alias="min_lr",
        type_name="float",
        default=0.00001,
        min_val=1e-8,
        max_val=0.1,
        description="Minimum learning rate floor for cosine decay scheduler",
        applicable_workflows=["train", "supervised"],
        cli_flags=["--min-lr"],
        runtime_dest="WarmupCosineDecayScheduler.min_lr",
    ),
    "training.warmup_steps": ConfigField(
        key="training.warmup_steps",
        alias="warmup_steps",
        type_name="int",
        default=500,
        min_val=0,
        max_val=100000,
        description="Linear learning rate warmup step count",
        applicable_workflows=["train", "supervised"],
        cli_flags=["--warmup-steps"],
        runtime_dest="WarmupCosineDecayScheduler.warmup_steps",
        # `finetune` shares the scheduler warmup concept; keep its env/config
        # propagation authorized (SA1-02 companion).
        propagate_attrs={"finetune": (("warmup_steps", "set"),)},
    ),
    "training.epochs": ConfigField(
        key="training.epochs",
        alias="epochs",
        type_name="int",
        default=5,
        min_val=1,
        max_val=1000,
        description="Number of supervised training epochs over human games",
        applicable_workflows=["supervised", "finetune"],
        cli_flags=["--epochs"],
        runtime_dest="train_supervised(epochs=...)",
        # `train --mode supervised` consumes the same epochs concept; keep its
        # env/config propagation authorized (SA1-02 companion).
        propagate_attrs={"train": (("epochs", "set"),)},
    ),
    "training.eval_interval_sec": ConfigField(
        key="training.eval_interval_sec",
        alias="eval_interval_sec",
        type_name="float",
        default=21600.0,
        min_val=10.0,
        max_val=864000.0,
        description="Interval between Stockfish baseline and puzzle evaluations in seconds (default: 6h)",
        applicable_workflows=["train"],
        cli_flags=["--eval-interval-sec"],
        runtime_dest="Phase4Orchestrator.eval_interval_sec",
    ),
    # NOTE (S3-03 remediation): the previously declared field
    # training.push_freq was removed — it was consumed nowhere (no parser
    # flag, no args consumer).  Its effective value is hardcoded as the
    # RLTrainer.push_freq constructor default (200) at
    # python/train/train_rl.py:272 and scripts/bench_selfplay.py:357.
    "training.keep_checkpoints": ConfigField(
        key="training.keep_checkpoints",
        alias="keep_checkpoints",
        type_name="int",
        default=3,
        min_val=1,
        max_val=100,
        description="Number of recent periodic checkpoints to retain",
        applicable_workflows=["train", "cleanup"],
        cli_flags=["--keep-checkpoints"],
        runtime_dest="Phase4Orchestrator.keep_checkpoints",
    ),
    "training.keep_tfevents": ConfigField(
        key="training.keep_tfevents",
        alias="keep_tfevents",
        type_name="int",
        default=1,
        min_val=1,
        max_val=100,
        description="Number of recent TensorBoard event files to retain per log directory",
        applicable_workflows=["train", "cleanup"],
        cli_flags=["--keep-tfevents"],
        runtime_dest="Phase4Orchestrator.keep_tfevents",
    ),
    "training.verify": ConfigField(
        key="training.verify",
        alias="verify",
        type_name="bool",
        default=False,
        description="Run quick verification mode (30s for RL, 10 steps for Supervised)",
        applicable_workflows=["train", "supervised"],
        cli_flags=["--verify"],
        runtime_dest="train_supervised(verify=...) / run_phase4_rl(verify=...)",
    ),
    "training.max_games": ConfigField(
        key="training.max_games",
        alias="max_games",
        type_name="int",
        default=None,
        min_val=1,
        max_val=10000000,
        description="Maximum number of self-play games to generate before terminating",
        applicable_workflows=["train"],
        cli_flags=["--max-games"],
        runtime_dest="Phase4Orchestrator.max_games",
    ),
    # ── Self-Play & Workers ──
    "selfplay.mlh_weight": ConfigField(
        key="selfplay.mlh_weight",
        alias="mlh_weight",
        type_name="float",
        default=0.0,
        min_val=0.0,
        max_val=100.0,
        description=(
            "Weight of the moves-left term in MCTS selection (ADP-12); 0.0 disables the "
            "term and keeps selection byte-identical to the pre-adoption behaviour"
        ),
        applicable_workflows=["train"],
        cli_flags=["--mlh-weight"],
        runtime_dest="Phase4Orchestrator.mlh_weight / SelfPlayWorker.mlh_weight",
    ),
    "selfplay.concurrent_games": ConfigField(
        key="selfplay.concurrent_games",
        alias="concurrent_games",
        type_name="int",
        default=24,
        min_val=1,
        max_val=128,
        description=(
            "Number of concurrent self-play game simulations (24 matches the standalone "
            "runner; higher values multiply the RAM footprint)"
        ),
        applicable_workflows=["train", "bench"],
        cli_flags=["--concurrent-games"],
        runtime_dest="Phase4Orchestrator.num_concurrent_games",
    ),
    "selfplay.full_search_sims": ConfigField(
        key="selfplay.full_search_sims",
        alias="full_sims",
        type_name="int",
        default=FULL_SIMS,
        min_val=10,
        max_val=10000,
        description="MCTS simulation count for full playout cap moves (prob=0.25)",
        applicable_workflows=["train", "bench"],
        cli_flags=["--full-sims"],
        runtime_dest="Phase4Orchestrator.full_search_sims / SelfPlayGame.full_search_sims",
    ),
    "selfplay.fast_search_sims": ConfigField(
        key="selfplay.fast_search_sims",
        alias="fast_sims",
        type_name="int",
        default=FAST_SIMS,
        min_val=1,
        max_val=2000,
        description="MCTS simulation count for fast playout cap moves (prob=0.75)",
        applicable_workflows=["train", "bench"],
        cli_flags=["--fast-sims"],
        runtime_dest="Phase4Orchestrator.fast_search_sims / SelfPlayGame.fast_search_sims",
    ),
    "selfplay.buffer_capacity": ConfigField(
        key="selfplay.buffer_capacity",
        alias="buffer_capacity",
        type_name="int",
        default=500000,
        min_val=1000,
        max_val=5000000,
        description="Maximum positions capacity in memory-mapped replay buffer",
        applicable_workflows=["train"],
        cli_flags=["--buffer-capacity"],
        runtime_dest="Phase4Orchestrator.buffer_capacity / ReplayBuffer",
    ),
    "selfplay.gpu_cache_capacity": ConfigField(
        key="selfplay.gpu_cache_capacity",
        alias="gpu_cache_capacity",
        type_name="int",
        default=160000,
        min_val=1000,
        max_val=1000000,
        description="Capacity of GPU VRAM active replay cache",
        applicable_workflows=["train"],
        cli_flags=["--gpu-cache-capacity"],
        runtime_dest="RLTrainer.gpu_cache_capacity",
    ),
    "selfplay.human_cache_size": ConfigField(
        key="selfplay.human_cache_size",
        alias="human_cache_size",
        type_name="int",
        default=80000,
        min_val=0,
        max_val=500000,
        description="Active sample of human master dataset cached in VRAM for anti-forgetting",
        applicable_workflows=["train"],
        cli_flags=["--human-cache-size"],
        runtime_dest="Phase4Orchestrator.human_cache_size",
    ),
    "selfplay.min_buffer_fill": ConfigField(
        key="selfplay.min_buffer_fill",
        alias="min_buffer_fill",
        type_name="int",
        default=0,
        min_val=0,
        max_val=100000,
        description="Minimum self-play positions in replay buffer before RL training begins",
        applicable_workflows=["train"],
        cli_flags=["--min-buffer-fill"],
        runtime_dest="Phase4Orchestrator.min_buffer_fill",
    ),
    "selfplay.max_reuse_ratio": ConfigField(
        key="selfplay.max_reuse_ratio",
        alias="max_reuse_ratio",
        type_name="int",
        default=16,
        min_val=1,
        max_val=100,
        description="Maximum sample reuse ratio for pacing training steps relative to self-play generation",
        applicable_workflows=["train"],
        cli_flags=["--max-reuse-ratio"],
        runtime_dest="Phase4Orchestrator.max_reuse_ratio",
    ),
    "selfplay.max_wait_ms": ConfigField(
        key="selfplay.max_wait_ms",
        alias="max_wait_ms",
        type_name="float",
        default=1.0,
        min_val=0.1,
        max_val=100.0,
        description=(
            "Accepted for compatibility; currently IGNORED (no-op — audit "
            "S4-08/SA5-02).  Production batch dispatch waiting is governed by "
            "the self-play worker's internal dispatcher timeout, not this flag"
        ),
        applicable_workflows=["train", "bench"],
        cli_flags=["--max-wait-ms"],
        runtime_dest="Phase4Orchestrator.max_wait_ms (accepted, not consumed)",
    ),
    "selfplay.pipelined": ConfigField(
        key="selfplay.pipelined",
        alias="pipelined",
        type_name="bool",
        default=False,
        description="Enable multi-stage pipelined GPU and delivery worker threads",
        applicable_workflows=["train", "bench"],
        cli_flags=["--pipelined"],
        runtime_dest="WorkerBatchAggregator.pipelined",
    ),
    # ── MCTS Search Tree ──
    "mcts.c_puct": ConfigField(
        key="mcts.c_puct",
        alias="c_puct",
        type_name="float",
        default=2.0,
        min_val=0.0,
        max_val=10.0,
        description="PUCT formula exploration constant balancing Q value vs policy prior",
        applicable_workflows=["train", "match", "eval", "puzzles", "uci"],
        cli_flags=["--c-puct"],
        runtime_dest="zeropawn_cpp.MCTSConfig.c_puct",
        # `search` consumes --c-puct as well; keep its env/config propagation
        # authorized explicitly (SA1-02 companion).
        propagate_attrs={"search": (("c_puct", "set"),)},
    ),
    # NOTE (S3-03 remediation): the previously declared fields
    # mcts.dirichlet_alpha, mcts.dirichlet_weight, mcts.virtual_loss and
    # mcts.fpu_reduction were removed — they were consumed nowhere (no parser
    # flag, no args consumer) and setting them was a silent no-op.  Their
    # effective values are hardcoded at the call sites that build MCTSConfig:
    #   dirichlet_alpha 0.3 / dirichlet_weight 0.25 ->
    #       python/selfplay/worker.py:665-666,1180-1181 (constructor defaults)
    #   virtual_loss 1 -> python/cli/commands_search.py:150 and
    #       python/cli/commands_match.py:894
    #   fpu_reduction 0.2 -> python/cli/commands_search.py:149 and
    #       python/eval/match_runner.py:515 (plus UCI FPU via setoption only,
    #       python/uci/uci_engine.py:682-684)
    "mcts.search_mode": ConfigField(
        key="mcts.search_mode",
        alias="search_mode",
        type_name="choice",
        default="serial",
        choices=["serial", "batched"],
        description="MCTS search implementation mode (serial verified baseline or batched)",
        applicable_workflows=["match", "uci", "puzzles", "search", "bench"],
        cli_flags=["--search-mode", "--mode"],
        runtime_dest="MatchRunner.search_mode / UCIEngine.search_mode",
        # SA1-02 companion: NO propagate_attrs entry for `train` on purpose —
        # the train parser's --mode selects rl|supervised, a DIFFERENT setting
        # that the blind propagation loop used to corrupt with values like
        # "batched".  mcts.search_mode must never reach it.
    ),
    "mcts.batch_size": ConfigField(
        key="mcts.batch_size",
        alias="mcts_batch_size",
        type_name="str",
        default="auto",
        description="Inference batch size for batched MCTS search ('auto' for hardware-tuned, or integer 1-256)",
        applicable_workflows=["match", "uci", "puzzles", "search", "bench"],
        cli_flags=["--batch-size", "--mcts-batch-size", "-b"],
        runtime_dest="resolve_batch_size()",
        # SA1-02: --batch-size is shared with training.batch_size at the
        # parser level, so the propagation target is command-dependent.  On
        # match/search/uci the search-side dest IS `batch_size`; on `puzzles`
        # the `batch_size` dest is the policy-eval batch (a DIFFERENT
        # setting) and only the dedicated `mcts_batch_size` dest may receive
        # this field.  No entry for train/supervised/finetune: the training
        # side must never see this string-typed value.
        propagate_attrs={
            "match": (("batch_size", "set"),),
            "search": (("batch_size", "set"),),
            "uci": (("batch_size", "set"),),
            "bench": (("batch_size", "set"),),
            "puzzles": (("mcts_batch_size", "set"),),
            "*": (("mcts_batch_size", "set"), ("batch_size", "set")),
        },
    ),
    "mcts.reuse_tree": ConfigField(
        key="mcts.reuse_tree",
        alias="reuse_tree",
        type_name="bool",
        default=False,
        description="Retain and advance MCTS search tree between moves during play-time search",
        applicable_workflows=["match", "uci"],
        cli_flags=["--reuse-tree"],
        runtime_dest="zeropawn_cpp.MCTSConfig.reuse_tree",
    ),
    # ── Evaluation & Matches ──
    "eval.games": ConfigField(
        key="eval.games",
        alias="games",
        type_name="int",
        default=20,
        min_val=2,
        max_val=5000,
        description="Total games played in match evaluations (paired across openings)",
        applicable_workflows=["match", "eval"],
        cli_flags=["--games", "-n"],
        runtime_dest="commands_match: args.games//2 -> MatchRunner.run_match(num_openings=...)",
    ),
    "eval.mcts_sims": ConfigField(
        key="eval.mcts_sims",
        alias="mcts_sims",
        type_name="int",
        default=50,
        min_val=1,
        max_val=10000,
        description="MCTS simulation budget per move during match evaluation",
        applicable_workflows=["match", "eval", "puzzles"],
        # No "-n" here: on `match`/`puzzles` the short flag belongs to
        # eval.games/eval.limit, and sharing it marked mcts_sims as an explicit
        # CLI override of env/config (ZC-028).
        cli_flags=["--mcts-sims", "--sims", "--simulations"],
        runtime_dest="MatchRunner.mcts_sims",
        # `search`/`uci`/`bench` consume --sims with the same MCTS-budget
        # semantic but are absent from the display list (the S5-01 test pins
        # that absence); authorize their env/config propagation explicitly.
        propagate_attrs={
            "search": (("mcts_sims", "set"), ("sims", "set")),
            "uci": (("mcts_sims", "set"), ("sims", "set")),
            "bench": (("mcts_sims", "set"), ("sims", "set")),
        },
    ),
    "eval.limit": ConfigField(
        key="eval.limit",
        alias="limit",
        type_name="int",
        default=None,
        min_val=1,
        max_val=1000000,
        description="Maximum number of items/puzzles to evaluate",
        applicable_workflows=["eval", "puzzles"],
        cli_flags=["--limit", "-n"],
        runtime_dest="run_puzzle_evaluation(limit=...)",
    ),
    "eval.mcts_puzzles": ConfigField(
        key="eval.mcts_puzzles",
        alias="mcts_puzzles",
        type_name="int",
        default=50,
        min_val=1,
        max_val=100000,
        description="Number of puzzles to evaluate with MCTS search",
        applicable_workflows=["puzzles"],
        cli_flags=["--mcts-puzzles"],
        runtime_dest="run_puzzle_evaluation(mcts_puzzles=...)",
    ),
    "eval.stockfish_nodes": ConfigField(
        key="eval.stockfish_nodes",
        alias="stockfish_nodes",
        type_name="int",
        default=1000,
        min_val=10,
        max_val=10000000,
        description="Search node limit for Stockfish reference opponent",
        applicable_workflows=["match", "eval"],
        cli_flags=["--stockfish-nodes"],
        runtime_dest="MatchRunner.stockfish_nodes",
        # `train` runs periodic Stockfish baseline evals and exposes the same
        # setting; keep its env/config propagation authorized (SA1-02
        # companion).
        propagate_attrs={"train": (("stockfish_nodes", "set"),)},
    ),
    "eval.stockfish_path": ConfigField(
        key="eval.stockfish_path",
        alias="stockfish_path",
        type_name="path",
        default="tools/stockfish.exe",
        description="Path to Stockfish reference executable",
        applicable_workflows=["match", "eval", "book", "tablebase"],
        cli_flags=["--stockfish-path"],
        runtime_dest="resolve_stockfish()",
    ),
    "eval.workers": ConfigField(
        key="eval.workers",
        alias="workers",
        type_name="int",
        default=4,
        min_val=1,
        max_val=32,
        description="Number of concurrent worker threads during evaluation matches",
        applicable_workflows=["match", "eval"],
        cli_flags=["--workers"],
        runtime_dest="MatchRunner.workers",
    ),
    "eval.openings_path": ConfigField(
        key="eval.openings_path",
        alias="openings",
        type_name="path",
        default="data/openings/eval_openings_50.epd",
        description="Path to opening EPD book for balanced match pairs",
        applicable_workflows=["match", "eval"],
        cli_flags=["--openings"],
        runtime_dest="MatchRunner.openings_path",
    ),
    "eval.use_book": ConfigField(
        key="eval.use_book",
        alias="use_book",
        type_name="bool",
        default=True,
        description="Enable curated opening book lookup during match evaluation and play",
        applicable_workflows=["match", "uci"],
        # SA1-01: `--book` sets the book PATH and belongs to eval.book_path
        # (claiming it here is what let the old blind propagation write a
        # boolean into the path dest).  The only CLI toggle for book USAGE is
        # the negated store_true flag.
        cli_flags=["--no-book"],
        runtime_dest="MatchRunner.use_book / UCIEngine.use_book",
        # The match parser encodes book usage as dest `no_book` (store_true)
        # and its handler derives use_book = not args.no_book.  Propagation
        # must therefore write the INVERTED boolean into `no_book` and never
        # touch `book`.  (Config-file/env use_book=false -> args.no_book=True
        # -> book disabled; use_book=true -> args.no_book=False -> enabled.)
        propagate_attrs={"*": (("use_book", "set"), ("no_book", "negate"))},
    ),
    "eval.book_path": ConfigField(
        key="eval.book_path",
        alias="book_path",
        type_name="path",
        default="data/openings/curated_book.json",
        description="Path to curated opening book JSON catalog",
        applicable_workflows=["match", "book", "uci"],
        cli_flags=["--book"],
        runtime_dest="OpeningBook.book_path",
    ),
    "eval.book_policy": ConfigField(
        key="eval.book_policy",
        alias="book_policy",
        type_name="choice",
        default="best",
        choices=["best", "weighted_blend", "frequency", "score", "uniform"],
        description="Candidate move selection strategy from opening book",
        applicable_workflows=["match", "book", "uci"],
        cli_flags=["--book-policy"],
        runtime_dest="OpeningBook.policy",
    ),
    # ── Syzygy Endgame Tablebases ──
    "tablebase.path": ConfigField(
        key="tablebase.path",
        alias="tablebase_path",
        type_name="path",
        default=None,
        description="Path to Syzygy WDL tablebase files for instant endgame adjudication",
        applicable_workflows=["train", "tablebase"],
        cli_flags=["--tablebase-path"],
        runtime_dest="TablebaseAdjudicator(path=...)",
    ),
    "tablebase.max_pieces": ConfigField(
        key="tablebase.max_pieces",
        alias="tablebase_max_pieces",
        type_name="int",
        default=5,
        min_val=3,
        max_val=7,
        description="Maximum piece count (including kings) eligible for tablebase probe",
        applicable_workflows=["train", "tablebase"],
        cli_flags=["--tablebase-max-pieces"],
        runtime_dest="TablebaseAdjudicator.max_pieces",
    ),
    # ── Memory Safety & Watchdogs ──
    "watchdog.rss_gb": ConfigField(
        key="watchdog.rss_gb",
        alias="watchdog_rss_gb",
        type_name="float",
        default=7.5,
        min_val=1.0,
        max_val=128.0,
        description="Process RSS physical memory abort ceiling in GB (halts training if breached)",
        applicable_workflows=["train"],
        cli_flags=["--watchdog-rss-gb"],
        runtime_dest="Phase4Orchestrator.watchdog_rss_gb",
    ),
    "watchdog.free_ram_gb": ConfigField(
        key="watchdog.free_ram_gb",
        alias="watchdog_free_ram_gb",
        type_name="float",
        default=2.0,
        min_val=0.2,
        max_val=64.0,
        description="Host system free RAM floor in GB (halts training if breached)",
        applicable_workflows=["train"],
        cli_flags=["--watchdog-free-ram-gb"],
        runtime_dest="Phase4Orchestrator.watchdog_free_ram_gb",
    ),
    # ── Dataset Directories ──
    "dataset.train_dir": ConfigField(
        key="dataset.train_dir",
        alias="train_dir",
        type_name="path",
        default="data/dataset_training/train",
        description="Directory containing training binary memory-mapped chunk files",
        applicable_workflows=["train", "supervised", "data"],
        cli_flags=["--train-dir", "--data-dir"],
        runtime_dest="BinaryChessDataset(train_dir)",
    ),
    "dataset.val_dir": ConfigField(
        key="dataset.val_dir",
        alias="val_dir",
        type_name="path",
        default="data/dataset_training/val",
        description="Directory containing validation binary memory-mapped chunk files",
        applicable_workflows=["train", "supervised", "eval", "data"],
        cli_flags=["--val-dir"],
        runtime_dest="BinaryChessDataset(val_dir)",
    ),
    # ── Paths & Output ──
    "paths.checkpoint_dir": ConfigField(
        key="paths.checkpoint_dir",
        alias="checkpoint_dir",
        type_name="path",
        default="models/checkpoints_rl",
        description="Directory to save periodic and final model checkpoints",
        applicable_workflows=["train", "supervised", "cleanup"],
        cli_flags=["--checkpoint-dir"],
        runtime_dest="Phase4Orchestrator.checkpoint_dir",
    ),
    "paths.log_dir": ConfigField(
        key="paths.log_dir",
        alias="log_dir",
        type_name="path",
        default="runs/phase4_rl",
        description="Directory for TensorBoard event streams and telemetry CSV logs",
        applicable_workflows=["train", "supervised", "cleanup"],
        cli_flags=["--log-dir"],
        runtime_dest="Phase4Orchestrator.log_dir",
    ),
    # ── Test & Benchmarks ──
    "test.suite": ConfigField(
        key="test.suite",
        alias="suite",
        type_name="choice",
        default="fast",
        choices=["fast", "all", "soak", "unit", "integration"],
        description="Test suite selection for automated test harness",
        applicable_workflows=["test"],
        cli_flags=["--suite"],
        runtime_dest="run_tests(suite=...)",
    ),
    "bench.trials": ConfigField(
        key="bench.trials",
        alias="trials",
        type_name="int",
        default=1,
        min_val=1,
        max_val=100,
        description="Number of benchmark trials to execute",
        applicable_workflows=["bench"],
        cli_flags=["--trials"],
        runtime_dest="run_benchmark(trials=...)",
    ),
    "bench.counted_sec": ConfigField(
        key="bench.counted_sec",
        alias="counted_sec",
        type_name="float",
        default=10.0,
        min_val=0.1,
        max_val=3600.0,
        description="Counted measurement duration in seconds for throughput benchmarks",
        applicable_workflows=["bench"],
        cli_flags=["--counted-sec"],
        runtime_dest="run_benchmark(counted_sec=...)",
    ),
    "bench.batch_sizes": ConfigField(
        key="bench.batch_sizes",
        alias="batch_sizes",
        type_name="str",
        default="1,4,8,16,24,32,64,128,256",
        description="Comma-separated batch sizes to sweep",
        applicable_workflows=["bench"],
        cli_flags=["--batch-sizes"],
        runtime_dest="run_batch_sweep(batch_sizes=...)",
    ),
    "bench.concurrencies": ConfigField(
        key="bench.concurrencies",
        alias="concurrencies",
        type_name="str",
        default="1,2,4,8,16,24,32",
        description="Comma-separated worker concurrency counts to sweep",
        applicable_workflows=["bench"],
        cli_flags=["--concurrencies"],
        runtime_dest="run_concurrency_sweep(concurrencies=...)",
    ),
    "bench.delays": ConfigField(
        key="bench.delays",
        alias="delays",
        type_name="str",
        default="0.5,1.0,2.0,2.5,3.0",
        description="Comma-separated batch timeouts in ms to sweep",
        applicable_workflows=["bench"],
        cli_flags=["--delays"],
        runtime_dest="run_concurrency_sweep(delays=...)",
    ),
}

# Lookup map from alias to ConfigField (detect collisions at import time)
ALIAS_MAP: Dict[str, ConfigField] = {}
for cf in CONFIG_REGISTRY.values():
    if cf.alias in ALIAS_MAP:
        # Skip the duplicate alias to prevent collision; keep first entry.
        continue
    ALIAS_MAP[cf.alias] = cf

# Map simulations and sims to eval.mcts_sims for short alias and env compatibility (ZC-120)
if "eval.mcts_sims" in CONFIG_REGISTRY:
    ALIAS_MAP["simulations"] = CONFIG_REGISTRY["eval.mcts_sims"]
    ALIAS_MAP["sims"] = CONFIG_REGISTRY["eval.mcts_sims"]

# Short flags that exist on exactly one command's parser and therefore cannot
# live in ``ConfigField.cli_flags`` (a global entry would mark the field as an
# explicit CLI override for every command). ``search`` (and its aliases)
# declares ``--sims``/``-n`` for the MCTS budget (ZC-120), while on
# ``match``/``puzzles`` ``-n`` belongs to ``eval.games``/``eval.limit``
# (ZC-028) — so the CLI-tier detector consults this command-scoped map.
COMMAND_SHORT_FLAGS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "search": {"eval.mcts_sims": ("-n",)},
    "mcts": {"eval.mcts_sims": ("-n",)},
    "think": {"eval.mcts_sims": ("-n",)},
}


# ── Provenance Record ──
@dataclass
class ProvenanceRecord:
    key: str
    effective_value: Any
    source: str  # 'cli', 'preset', 'config_file', 'default'
    default_value: Any
    is_override: bool
    field_spec: ConfigField


class ResolvedConfiguration:
    """Encapsulates the final resolved configuration with full provenance tracking."""

    def __init__(self, records: Dict[str, ProvenanceRecord], command_name: str = ""):
        self.records = records
        self.command_name = command_name

    def get(self, key_or_alias: str, default: Any = None) -> Any:
        """Retrieve effective value for canonical key or alias."""
        if key_or_alias in self.records:
            return self.records[key_or_alias].effective_value
        # Check alias
        if key_or_alias in ALIAS_MAP:
            canon = ALIAS_MAP[key_or_alias].key
            if canon in self.records:
                return self.records[canon].effective_value
        return default

    def get_record(self, key_or_alias: str) -> Optional[ProvenanceRecord]:
        if key_or_alias in self.records:
            return self.records[key_or_alias]
        if key_or_alias in ALIAS_MAP:
            return self.records.get(ALIAS_MAP[key_or_alias].key)
        return None

    def is_explicitly_supplied(self, key_or_alias: str) -> bool:
        """Return True if canonical key or alias was explicitly supplied via CLI."""
        rec = self.get_record(key_or_alias)
        return rec is not None and rec.source == "cli"

    def as_dict(self) -> Dict[str, Any]:
        """Flattened dict of canonical keys and their effective values."""
        return {k: r.effective_value for k, r in self.records.items()}

    def summary_table(self, title: Optional[str] = None, show_all: bool = False) -> Table:
        """Render a Rich summary table with color-coded provenance."""
        t_title = title or (
            f"Resolved Configuration ({self.command_name})"
            if self.command_name
            else "Resolved Configuration"
        )
        table = Table(
            title=f"[bold bright_cyan]{t_title}[/bold bright_cyan]",
            box=box.ROUNDED,
            border_style=COLOR_BORDER,
            header_style="bold cyan",
            padding=(0, 1),
        )
        table.add_column("Setting", style="bright_white", no_wrap=True)
        table.add_column("Flag / Key", style="dim", no_wrap=True)
        table.add_column("Effective Value", style="bold yellow")
        table.add_column("Source", justify="center")
        table.add_column("Default", style="dim")
        table.add_column("Description", style="dim")

        # Source badge formatting
        source_styles = {
            "cli": "[bold green]CLI Override[/bold green]",
            "env": "[bold magenta]Environment[/bold magenta]",
            "preset": "[bold cyan]Preset[/bold cyan]",
            "config_file": "[bold yellow]Config File[/bold yellow]",
            "default": "[dim]Built-in Default[/dim]",
        }

        for key, rec in sorted(self.records.items()):
            # Filter by applicable workflow if not showing all
            if not show_all and self.command_name:
                cmd_base = self.command_name.split()[0]
                if (
                    cmd_base not in rec.field_spec.applicable_workflows
                    and "all" not in rec.field_spec.applicable_workflows
                ):
                    continue

            eff_str = str(rec.effective_value)
            def_str = str(rec.default_value)
            flag_str = (
                rec.field_spec.cli_flags[0] if rec.field_spec.cli_flags else rec.field_spec.alias
            )
            src_str = source_styles.get(rec.source, rec.source)

            table.add_row(
                rec.field_spec.alias,
                flag_str,
                eff_str,
                src_str,
                def_str,
                rec.field_spec.description[:45]
                + ("..." if len(rec.field_spec.description) > 45 else ""),
            )

        return table


# ── Configuration File I/O ──


def load_config_file(
    config_path: Optional[Union[str, Path]] = None, warn_missing: bool = False
) -> Dict[str, Any]:
    """Load JSON configuration file or return empty dict if not found.

    A missing file is normal (the default configs/config.json need not exist),
    so it stays silent unless ``warn_missing`` is set.  A file that exists but
    cannot be read or parsed is ALWAYS reported loudly on stderr (CFG-02) and
    treated as empty — never fatal.
    """
    p = Path(config_path) if config_path else get_default_config_file()
    if not p.is_file() and config_path is None:
        # Check zeropawn.json / configs/config.json fallbacks anchored to REPO_ROOT
        root = _repo_root()
        candidates = [
            root / "zeropawn.json",
            root / "configs" / "config.json",
        ]
        for cand in candidates:
            if cand.is_file():
                p = cand
                break
    if not p.is_file():
        if warn_missing:
            emit_config_warning(
                f"Configuration file not found: {p} — continuing with built-in defaults."
            )
        return {}
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
            if not isinstance(data, dict):
                emit_config_warning(
                    f"Configuration file {p} must contain a JSON object — "
                    f"ignoring it and continuing with lower-precedence tiers."
                )
                return {}
            if "settings" in data:
                settings = data["settings"]
                if not isinstance(settings, dict):
                    emit_config_warning(
                        f"Configuration file {p} has non-object 'settings' "
                        f"({type(settings).__name__}) — ignoring it and continuing "
                        f"with lower-precedence tiers."
                    )
                    return {}
                return settings
            return data
    except (OSError, json.JSONDecodeError) as e:
        emit_config_warning(
            f"Configuration file {p} could not be read ({e.__class__.__name__}: {e}) — "
            f"ignoring it and continuing with lower-precedence tiers."
        )
        return {}


_USE_DEFAULT = object()


def _coerce_tier_value(
    cf: ConfigField,
    raw: Any,
    origin: str,
    fallback: Any = _USE_DEFAULT,
) -> Any:
    """Validate and coerce a non-CLI tier value (env / config file / preset).

    On validation failure the fallback (or field default) is returned and a loud
    warning naming the field is emitted on stderr (CFG-01); never fatal.
    """
    is_valid, err = cf.validate(raw)
    fallback_val = cf.default if fallback is _USE_DEFAULT else fallback
    if not is_valid:
        fallback_desc = (
            f"the field default {fallback_val!r}"
            if fallback is _USE_DEFAULT
            else f"lower-tier setting {fallback_val!r}"
        )
        emit_config_warning(
            f"Ignoring invalid {origin} value for '{cf.key}': {raw!r} ({err}) — "
            f"falling back to {fallback_desc}."
        )
        return fallback_val
    return cf.coerce(raw)


def save_config_file(
    settings: Dict[str, Any], config_path: Optional[Union[str, Path]] = None
) -> bool:
    """Save configuration dictionary atomically to JSON file with backup."""
    p = Path(config_path) if config_path else get_default_config_file()
    p.parent.mkdir(parents=True, exist_ok=True)

    if p.is_file():
        bak = p.with_suffix(".json.bak")
        try:
            shutil.copy2(p, bak)
        except OSError:
            pass

    payload = {
        "version": "1.0",
        "updated_at": datetime.now().isoformat(),
        "settings": settings,
    }

    tmp = p.with_suffix(".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, p)
        return True
    except OSError:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        return False


def get_config_option(
    key_or_alias: str, config_path: Optional[Union[str, Path]] = None
) -> Tuple[Optional[Any], Optional[ConfigField]]:
    """Retrieve value and field spec for a configuration key."""
    cf = CONFIG_REGISTRY.get(key_or_alias) or ALIAS_MAP.get(key_or_alias)
    if cf is None:
        return None, None
    file_settings = load_config_file(config_path)
    val = file_settings.get(cf.key, file_settings.get(cf.alias, cf.default))
    return val, cf


def set_config_option(
    key_or_alias: str,
    raw_value: Any,
    config_path: Optional[Union[str, Path]] = None,
) -> Tuple[bool, str]:
    """Validate and set a configuration option in configs/config.json."""
    cf = CONFIG_REGISTRY.get(key_or_alias) or ALIAS_MAP.get(key_or_alias)
    if cf is None:
        # Search suggestions
        matches = [k for k in CONFIG_REGISTRY if key_or_alias.lower() in k.lower()]
        hint = f" Did you mean: {', '.join(matches[:3])}?" if matches else ""
        return False, f"Unknown configuration option '{key_or_alias}'.{hint}"

    is_valid, err = cf.validate(raw_value)
    if not is_valid:
        return False, f"Validation failed for '{cf.key}': {err}"

    coerced = cf.coerce(raw_value)
    settings = load_config_file(config_path)
    settings[cf.key] = coerced

    ok = save_config_file(settings, config_path)
    if ok:
        return True, f"Successfully set '{cf.key}' = {coerced}"
    return False, f"Failed to write configuration to {config_path or get_default_config_file()}"


def reset_config_option(
    key_or_alias: Optional[str] = None,
    config_path: Optional[Union[str, Path]] = None,
) -> Tuple[bool, str]:
    """Reset a specific option or all options to defaults in configs/config.json."""
    if key_or_alias is None or key_or_alias.lower() == "all":
        ok = save_config_file({}, config_path)
        if ok:
            return True, "Reset all configuration settings to built-in defaults."
        return False, "Failed to write configuration file."

    cf = CONFIG_REGISTRY.get(key_or_alias) or ALIAS_MAP.get(key_or_alias)
    if cf is None:
        return False, f"Unknown configuration option '{key_or_alias}'."

    settings = load_config_file(config_path)
    removed = settings.pop(cf.key, None) is not None or settings.pop(cf.alias, None) is not None
    if removed:
        ok = save_config_file(settings, config_path)
        if ok:
            return True, f"Reset '{cf.key}' to built-in default ({cf.default})."
        return False, "Failed to write configuration file."
    return True, f"'{cf.key}' is already at its default ({cf.default})."


def validate_config_dict(data: Dict[str, Any]) -> List[str]:
    """Validate a dictionary of configuration fields against the canonical registry."""
    errors: List[str] = []
    for k, v in data.items():
        cf = CONFIG_REGISTRY.get(k) or ALIAS_MAP.get(k)
        if cf is None:
            errors.append(f"Unrecognized field: '{k}'")
            continue
        is_valid, err = cf.validate(v)
        if not is_valid:
            errors.append(f"Invalid value for '{k}': {err}")
    return errors


# ── The 5-Tier Configuration Resolution Engine ──


# Sentinel: no candidate attribute carried a CLI-tier value.
_NO_CLI_VALUE = object()


def _candidate_attrs(cf: ConfigField) -> Tuple[Tuple[str, str], ...]:
    """Ordered (attr_name, transform) candidates for a field's parser dests.

    Alias and canonical key first, then each CLI flag's derived dest name in
    registry order.  A flag spelled ``--no-*`` maps to a store_true negation
    dest and carries the "negate" transform.
    """
    candidates: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    for name in (cf.alias, cf.key):
        if name not in seen:
            seen.add(name)
            candidates.append((name, "set"))
    for flag in cf.cli_flags:
        derived = flag.lstrip("-").replace("-", "_")
        if derived in seen:
            continue
        seen.add(derived)
        candidates.append((derived, "negate" if flag.startswith("--no-") else "set"))
    return tuple(candidates)


def _attr_flags_typed(cf: ConfigField, attr: str, typed_flags: Set[str]) -> bool:
    """True when at least one flag that actually writes ``attr`` was typed."""
    if attr == cf.alias and f"--{cf.alias.replace('_', '-')}" in typed_flags:
        return True
    if attr == cf.key and f"--{cf.key.replace('.', '-')}" in typed_flags:
        return True
    for flag in cf.cli_flags:
        if flag in typed_flags and flag.lstrip("-").replace("-", "_") == attr:
            return True
    return False


def _cli_tier_value(
    cf: ConfigField,
    cli_dict: Dict[str, Any],
    allowed_attrs: Optional[Set[str]] = None,
    typed_flags: Optional[Set[str]] = None,
) -> Any:
    """Extract the CLI-tier value for ``cf`` from a parsed-namespace dict.

    Positive candidates resolve to the first non-None attribute (alias, key,
    then flag-derived dests).  A matched negated store_true flag (``--no-*``)
    contributes an INVERTED value: when its dest is truthy the field's CLI
    value is False.  (SA1-01: ``match run --no-book`` encodes
    eval.use_book=False; reading the truthy ``no_book`` dest directly would
    claim book usage was ENABLED, and the pre-fix code masked this by
    accident — it coerced eval.book_path's unrelated path string instead.)

    ``allowed_attrs`` (S03-F17) restricts the readable dests to the ones the
    field is authorized to propagate onto for the current command (the same
    set ``_propagation_targets`` would write).  ``typed_flags`` (S03-F17)
    additionally requires that the flag actually targeting a candidate dest
    was typed: on ``puzzles`` the ``--batch-size`` token must not let the
    reader fall back onto the unrelated ``mcts_batch_size`` dest's *default*.
    Returns ``_NO_CLI_VALUE`` when no candidate carries a value.
    """
    negated_hit = False
    for attr, transform in _candidate_attrs(cf):
        if allowed_attrs is not None and attr not in allowed_attrs:
            continue
        if typed_flags is not None and not _attr_flags_typed(cf, attr, typed_flags):
            continue
        if attr not in cli_dict or cli_dict[attr] is None:
            continue
        if transform == "negate":
            if cli_dict[attr]:
                negated_hit = True
            continue
        return cli_dict[attr]
    if negated_hit:
        return False
    return _NO_CLI_VALUE


def _is_explicitly_supplied(
    key_or_alias: str,
    explicit_keys: Optional[Union[Set[str], List[str], Dict[str, Any], Any]] = None,
    cli_args: Optional[Union[argparse.Namespace, Dict[str, Any]]] = None,
    raw_argv: Optional[List[str]] = None,
    resolved: Optional[ResolvedConfiguration] = None,
    default_val: Any = None,
) -> bool:
    """Detect whether an option was explicitly provided by user rather than defaulted.

    Checks both alias and canonical keys (ZC-227).
    """
    cf = CONFIG_REGISTRY.get(key_or_alias) or ALIAS_MAP.get(key_or_alias)
    canon_key = cf.key if cf else key_or_alias
    alias = cf.alias if cf else key_or_alias

    # 1. Direct explicit_keys set / dict / collection check
    if explicit_keys is not None:
        if isinstance(explicit_keys, (set, list, tuple, dict)):
            if canon_key in explicit_keys or alias in explicit_keys or key_or_alias in explicit_keys:
                return True
            if cf:
                for flag in cf.cli_flags:
                    if flag in explicit_keys or flag.lstrip("-").replace("-", "_") in explicit_keys:
                        return True

    # 2. Programmatic or namespace _explicit_args
    if cli_args is not None:
        explicit_ns = getattr(cli_args, "_explicit_args", None)
        if explicit_ns is not None:
            if canon_key in explicit_ns or alias in explicit_ns or key_or_alias in explicit_ns:
                return True
            if cf:
                for flag in cf.cli_flags:
                    if flag.lstrip("-").replace("-", "_") in explicit_ns:
                        return True

    # 3. Raw argv list
    argv_to_check = raw_argv
    if argv_to_check is None and cli_args is not None:
        argv_to_check = getattr(cli_args, "_raw_argv", None)
    if argv_to_check is not None:
        flags = set(cf.cli_flags) if cf else set()
        flags.add(f"--{alias.replace('_', '-')}")
        flags.add(f"--{canon_key.replace('.', '-').replace('_', '-')}")
        for token in argv_to_check:
            flag_name = token.split("=")[0]
            if flag_name in flags:
                return True

    # 4. ResolvedConfiguration provenance records from 5-tier config system
    resolved_cfg = resolved
    if resolved_cfg is None and cli_args is not None:
        resolved_cfg = getattr(cli_args, "_resolved_config", None)
    if resolved_cfg is not None and hasattr(resolved_cfg, "get_record"):
        rec = resolved_cfg.get_record(canon_key) or resolved_cfg.get_record(alias)
        if rec is not None:
            return rec.source == "cli"

    # 5. Raw Namespace / dict fallback: check both alias and canonical attributes
    if cli_args is not None:
        for attr in (alias, canon_key, key_or_alias):
            if hasattr(cli_args, attr):
                val = getattr(cli_args, attr)
                if default_val is not None:
                    return val != default_val
                return val is not None
        if isinstance(cli_args, dict):
            for attr in (alias, canon_key, key_or_alias):
                if attr in cli_args:
                    val = cli_args[attr]
                    if default_val is not None:
                        return val != default_val
                    return val is not None

    return False


is_explicitly_supplied = _is_explicitly_supplied


def _canonical_command_name(parser: argparse.ArgumentParser, base: str) -> str:
    """Map a typed command token (aliases like 'mcts', 'tr', 'p') to the
    canonical registered subcommand name using the parser's own registry.

    ``_SubParsersAction.choices`` maps every registered name (canonical and
    aliases) to the same parser object in registration order, so the FIRST
    name seen for a parser object is its canonical name.
    """
    for action in getattr(parser, "_actions", []):
        if not isinstance(action, argparse._SubParsersAction):
            continue
        canonical_by_id: Dict[int, str] = {}
        for name, sub in action.choices.items():
            canonical_by_id.setdefault(id(sub), name)
        target = action.choices.get(base)
        if target is not None:
            return canonical_by_id.get(id(target), base)
    return base


def _propagation_targets(cf: ConfigField, command_base: str) -> Tuple[Tuple[str, str], ...]:
    """Resolve the (attr, transform) targets for writing ``cf`` onto a
    command's namespace (SA1-01/SA1-02 per-command disambiguation)."""
    if cf.propagate_attrs:
        spec = cf.propagate_attrs.get(command_base)
        if spec is None:
            spec = cf.propagate_attrs.get("*")
        if spec is not None:
            return spec
    return _candidate_attrs(cf)


def propagate_resolved_to_args(
    resolved: "ResolvedConfiguration",
    args: argparse.Namespace,
    parser: Optional[argparse.ArgumentParser] = None,
) -> None:
    """Propagate resolved non-CLI-tier values back onto the args namespace.

    Only config_file / preset / env tier records are written: an explicitly
    passed CLI flag already owns its attribute (S5-01).  Two guarantees were
    added for SA1-01/SA1-02 (2026-11-05 pre-push audit):

    * Per-command namespace isolation — a record only reaches a command whose
      canonical base name is in the field's applicable_workflows list (or is
      explicitly authorized via the field's propagate_attrs map).  A flag
      name shared by two parsers with different meanings therefore cannot
      leak a value across tiers: training.batch_size never reaches a
      match/uci/puzzles/search namespace and mcts.batch_size never reaches
      train/supervised/finetune.
    * Inversion-correct targeting — fields may pin per-command targets;
      eval.use_book writes the INVERTED boolean into the match parser's
      ``no_book`` store_true dest and never touches ``book``.
    """
    command_base = (resolved.command_name or "").split()[0]
    if command_base and parser is not None:
        command_base = _canonical_command_name(parser, command_base)

    for canon_key, rec in resolved.records.items():
        if rec.source not in ("config_file", "preset", "env"):
            continue
        cf = rec.field_spec
        if command_base:
            workflows = cf.applicable_workflows
            authorized = (
                command_base in workflows
                or "all" in workflows
                or (cf.propagate_attrs is not None and command_base in cf.propagate_attrs)
            )
            if not authorized:
                continue
        effective = rec.effective_value
        for attr, transform in _propagation_targets(cf, command_base):
            if not hasattr(args, attr):
                continue
            if transform == "negate":
                setattr(args, attr, not effective)
            else:
                setattr(args, attr, effective)


def _apply_cli_override(
    cf: ConfigField,
    cli_val: Any,
    effective_val: Any,
    source: str,
    is_override: bool,
) -> Tuple[Any, str, bool]:
    """Coerce and validate a CLI-tier override, warning and rejecting on failure."""
    coerced = cf.coerce(cli_val)
    is_valid, err = cf.validate(coerced)
    if not is_valid:
        emit_config_warning(
            f"Ignoring invalid CLI value for '{cf.key}': {cli_val!r} ({err}) — "
            f"falling back to lower-tier setting {effective_val!r}."
        )
        return effective_val, source, is_override
    return coerced, "cli", True


def resolve_configuration(
    command_name: str = "",
    cli_args: Optional[Union[argparse.Namespace, Dict[str, Any]]] = None,
    preset_dict: Optional[Dict[str, Any]] = None,
    config_path: Optional[Union[str, Path]] = None,
    raw_argv: Optional[List[str]] = None,
    parser: Optional[argparse.ArgumentParser] = None,
) -> ResolvedConfiguration:
    """Derive effective configuration honoring strict 5-tier precedence:

    Tier 1 (Highest): Explicit CLI arguments (passed on the command line)
    Tier 2: Environment variables (ZEROPAWN_* with fallback to legacy env vars)
    Tier 3: Explicitly selected preset parameters (--preset)
    Tier 4: Configuration file values (configs/config.json)
    Tier 5 (Lowest): Built-in defaults

    When ``parser`` is supplied, the typed command token is canonicalized via
    its subparser registry (S03-F06) so the resolved-config display, the
    COMMAND_SHORT_FLAGS lookup, CLI-tier scoping (S03-F17) and propagation all
    share one canonical command name (``mcts``/``think`` -> ``search``).
    """
    records: Dict[str, ProvenanceRecord] = {}

    # S03-F06: canonicalize the typed command token before it reaches the
    # display filter, the short-flag table, or any per-command scoping.
    if command_name and parser is not None:
        command_name = _canonical_command_name(parser, command_name.split()[0])

    # Tier 4: Config file
    file_settings = load_config_file(config_path)

    # Tier 3: Preset parameters
    if preset_dict:
        if "parameters" in preset_dict and isinstance(preset_dict["parameters"], dict):
            preset_params = preset_dict["parameters"]
        else:
            preset_params = preset_dict
    else:
        preset_params = {}

    # Tier 1: Extract CLI values and detect which options were explicitly supplied
    cli_dict: Dict[str, Any] = {}
    is_cli_namespace = isinstance(cli_args, argparse.Namespace)
    if is_cli_namespace:
        cli_dict = vars(cli_args)
    elif isinstance(cli_args, dict):
        cli_dict = dict(cli_args)

    explicit_flags: Set[str] = set()
    if raw_argv is not None:
        for token in raw_argv:
            if token.startswith("-"):
                flag_name = token.split("=")[0]
                explicit_flags.add(flag_name)
    elif is_cli_namespace:
        raw_from_ns = getattr(cli_args, "_raw_argv", None)
        if raw_from_ns is not None:
            for token in raw_from_ns:
                if token.startswith("-"):
                    explicit_flags.add(token.split("=")[0])

    for canon_key, cf in CONFIG_REGISTRY.items():
        effective_val = cf.default
        source = "default"
        is_override = False

        # Check Tier 4: Config file
        if cf.key in file_settings:
            effective_val = _coerce_tier_value(cf, file_settings[cf.key], "config-file")
            source = "config_file"
            is_override = True
        elif cf.alias in file_settings:
            effective_val = _coerce_tier_value(cf, file_settings[cf.alias], "config-file")
            source = "config_file"
            is_override = True
        elif cf.key == "eval.mcts_sims":
            for extra in ("simulations", "sims"):
                if extra in file_settings:
                    effective_val = _coerce_tier_value(cf, file_settings[extra], "config-file")
                    source = "config_file"
                    is_override = True
                    break

        # Check Tier 3: Preset parameter
        # S03-F02: an invalid preset value must fall back to the next lower
        # tier (the already-resolved config-file value), not to the built-in
        # default, and must not claim the preset tier in the provenance when
        # it was rejected (mirrors the env tier's ZC-229 behavior).
        preset_raw: Any = None
        if cf.alias in preset_params:
            preset_raw = preset_params[cf.alias]
        elif cf.key in preset_params:
            preset_raw = preset_params[cf.key]
        elif cf.key == "eval.mcts_sims":
            for extra in ("simulations", "sims"):
                if extra in preset_params:
                    preset_raw = preset_params[extra]
                    break
        if preset_raw is not None:
            coerced = _coerce_tier_value(cf, preset_raw, "preset", fallback=effective_val)
            is_valid, _ = cf.validate(preset_raw)
            if is_valid:
                effective_val = coerced
                source = "preset"
                is_override = True

        # Check Tier 2: Environment variables (ZEROPAWN_* with fallback to legacy env vars)
        env_names = [
            cf.key.replace(".", "_").upper(),
            cf.alias.upper(),
        ]
        if cf.key == "eval.mcts_sims":
            env_names.extend(["SIMULATIONS", "SIMS", "EVAL_SIMULATIONS", "EVAL_SIMS"])
        for env_name in env_names:
            env_val = get_env(env_name)
            if env_val is not None:
                is_valid, err = cf.validate(env_val)
                if not is_valid:
                    # Emit warning but preserve lower-tier setting (config file / preset / default) (ZC-229).
                    # S03-F15: keep scanning the remaining spellings so an invalid
                    # canonical form does not shadow a valid alias form
                    # (first-VALID-match wins, not first-present-match).
                    emit_config_warning(
                        f"Ignoring invalid environment variable {env_name} value for '{cf.key}': {env_val!r} ({err}) — "
                        f"falling back to lower-tier setting {effective_val!r}."
                    )
                    continue
                effective_val = cf.coerce(env_val)
                source = "env"
                is_override = True
                break

        # Check Tier 1: Explicit CLI arguments
        #
        # S5-01: an explicitly-passed CLI flag ALWAYS wins over the env /
        # preset / config-file tiers, for every command.  A field's
        # applicable_workflows list must never demote an explicit CLI value
        # below those tiers (that demotion silently let env/file values
        # overwrite the parsed argument during main.py's propagation); the
        # list only governs whether the resolved-config display shows the row
        # (see ResolvedConfiguration.summary_table) and whether a non-CLI-tier
        # record is propagated back onto a command namespace (see
        # propagate_resolved_to_args for the SA1-01/SA1-02 isolation rules).
        #
        # Detection is token-based on the raw argv: any ``--flag`` or
        # ``--flag=value`` token (aliases, short forms, and the derived
        # --alias / --key dash forms are all recognized).  Known residual
        # limitation: argparse prefix abbreviations (e.g. ``--dev`` for
        # ``--device``) are not detected and keep the historical behavior.
        if explicit_flags:
            # S03-F17: scope CLI-tier detection to fields the canonical
            # command actually consumes (its applicable_workflows display list
            # or its explicit propagate_attrs authorization).  A flag token
            # shared across parsers with different meanings (--batch-size on
            # puzzles is the policy-eval batch) must not mark an unrelated
            # field (training.batch_size) as a CLI override for this command.
            # The gate needs a CANONICAL command name: it only applies when a
            # parser was supplied so typed aliases (mcts/think) could be
            # canonicalized above; an empty command_name or parser-less
            # programmatic calls keep the historical unscoped behavior.
            consumes_command = True
            if command_name and parser is not None:
                workflows = cf.applicable_workflows
                consumes_command = (
                    command_name in workflows
                    or "all" in workflows
                    or (cf.propagate_attrs is not None and command_name in cf.propagate_attrs)
                )
            if consumes_command:
                matched = False
                matched_via_scoped = False
                for flag in cf.cli_flags:
                    if flag in explicit_flags:
                        matched = True
                        break
                if not matched:
                    dash_alias = f"--{cf.alias.replace('_', '-')}"
                    dash_key = f"--{cf.key.replace('.', '-')}"
                    if dash_alias in explicit_flags or dash_key in explicit_flags:
                        matched = True
                if not matched:
                    scoped = COMMAND_SHORT_FLAGS.get(command_name, {}).get(cf.key, ())
                    if any(flag in explicit_flags for flag in scoped):
                        matched = True
                        matched_via_scoped = True

                if matched:
                    # S03-F17: only read the CLI value from dests the field is
                    # authorized to propagate onto for this command (mirrors
                    # _propagation_targets), and only when the flag actually
                    # targeting that dest was typed — a shared flag token
                    # (puzzles' --batch-size) must not let the reader fall back
                    # onto an unrelated dest's parser default.  Scoped short
                    # flags (COMMAND_SHORT_FLAGS) are a curated mapping, so a
                    # scoped match reads the authorized dests directly.
                    allowed_attrs: Optional[Set[str]] = None
                    if cf.propagate_attrs:
                        spec = cf.propagate_attrs.get(command_name) or cf.propagate_attrs.get("*")
                        if spec is not None:
                            allowed_attrs = {attr for attr, _ in spec}
                    cli_val = _cli_tier_value(
                        cf,
                        cli_dict,
                        allowed_attrs=allowed_attrs,
                        typed_flags=None if matched_via_scoped else explicit_flags,
                    )
                    if cli_val is not _NO_CLI_VALUE:
                        effective_val, source, is_override = _apply_cli_override(
                            cf, cli_val, effective_val, source, is_override
                        )
        elif raw_argv is None and cli_dict:
            # S5-01 / ZC-230: When raw_argv is None, preserve explicit dictionary or
            # Namespace keys passed directly (e.g. in tests or programmatic invocation).
            explicit_attrs = getattr(cli_args, "_explicit_args", None) if is_cli_namespace else None
            if explicit_attrs is not None:
                matched = any(attr in explicit_attrs for attr, _ in _candidate_attrs(cf))
            else:
                matched = True

            if matched:
                cli_val = _cli_tier_value(cf, cli_dict)
                if cli_val is not _NO_CLI_VALUE:
                    effective_val, source, is_override = _apply_cli_override(
                        cf, cli_val, effective_val, source, is_override
                    )

        records[canon_key] = ProvenanceRecord(
            key=canon_key,
            effective_value=effective_val,
            source=source,
            default_value=cf.default,
            is_override=is_override,
            field_spec=cf,
        )

    return ResolvedConfiguration(records, command_name=command_name)
