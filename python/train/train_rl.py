"""RL self-play trainer for ZeroPawn (SGD momentum, policy/WDL CE, weight pushes, resumable checkpoints)."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import pickle
import random
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from python.model.chess_net import log_softmax_fp32
from torch import nn
from torch.optim import SGD

logger = logging.getLogger(__name__)
from python.common.artifacts import (
    ProductionWriteTicket,
    artifact_lock,
    assert_safe_artifact_destination,
    is_production_artifact,
    resolve_artifact_path,
)
from python.model.checkpoint_schema import (
    CURRENT_RL_FORMAT,
    RUN_STATE_FAILED,
    build_provenance,
    build_run_metadata,
    checkpoint_identity,
    compute_file_sha256,
    describe_run_status,
    stamp_run_state,
    validate_checkpoint_schema,
    validate_run_metadata,
)
from python.train.train_supervised import (
    WarmupCosineScheduler as WarmupCosineDecayScheduler,
    _atomic_torch_save,
    _restore_numpy_rng_state,
    _safe_numpy_rng_state,
    _validate_arch,
)

# Finite stand-in for -inf when masking illegal policy logits. Using -inf directly
# makes exp(log_softmax) == 0 and 0 * -inf == NaN in the entropy expression.
_MASKED_LOGIT = -1e9


class WeightPushError(RuntimeError):
    """Raised when the learner cannot publish new weights to the inference server.

    Fail-closed by design (Stage A §4): a push that fails silently would let
    actors keep sampling stale weights while the learner advances, so the
    failure must be observable to the caller.
    """


class BufferCheckpointMismatchError(RuntimeError):
    """Raised when a checkpoint's buffer snapshot contradicts the live buffer.

    Audit SR-04: a checkpoint from a different buffer directory, capacity,
    schema, generation, or with pointer/count arithmetic that does not
    correspond to appends must never pair silently with whatever buffer the
    launcher happens to point at. The live buffer state (persisted atomically
    after every insert) is authoritative and is NEVER rolled backward from a
    checkpoint; the operator can permit the pairing explicitly with
    ``allow_buffer_mismatch=True`` (loudly logged).
    """


class BufferRestoreError(RuntimeError):
    """Raised when a checkpoint's replay-buffer snapshot cannot be reconciled.

    Fail-closed by design (finding CKP-05): rewinding a ring buffer's head over
    newer metadata, or restoring a head without a matching size, silently mixes
    policy generations. When the checkpoint and the live buffer cannot be
    proven compatible the resume is refused with a diagnostic instead of
    inventing a state.
    """


def _masked_policy_entropy(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean Shannon entropy (nats) of softmax(logits) restricted to ``mask``.

    ``logits`` is [B, A] and ``mask`` is a bool [B, A] legal-action mask. Illegal
    actions are pushed to ``_MASKED_LOGIT`` so they carry exactly zero probability and
    contribute nothing to the entropy, keeping every intermediate finite (hence
    differentiable).
    """
    # Execute log_softmax in float32 to prevent bfloat16 underflow on large negative logits (ZC-176)
    log_probs = log_softmax_fp32(logits.float().masked_fill(~mask, _MASKED_LOGIT), dim=-1)
    return -(log_probs.exp() * log_probs).sum(dim=-1).mean()


def exact_masked_log_softmax(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    exact_rows: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Log-softmax renormalised over legal actions for EXACT-mask rows only.

    Adoption ADP-10. Rows whose stored mask is the true legal-action set get a
    policy distribution with zero mass on illegal moves. Rows whose mask is only
    visits-derived keep the historical full-vocabulary normalisation, because
    renormalising over "moves we happened to visit" would invent a rule the data
    does not support. Rows with an empty mask (should not happen) also keep the
    unmasked value rather than producing all -inf.
    """
    log_probs = F.log_softmax(logits, dim=-1)
    if exact_rows is None or not bool(exact_rows.any()):
        return log_probs
    usable = exact_rows.bool() & legal_mask.bool().any(dim=1)
    filled = logits.masked_fill(~legal_mask.bool(), torch.finfo(logits.dtype).min)
    masked_log = F.log_softmax(filled, dim=-1)
    return torch.where(usable.unsqueeze(1), masked_log, log_probs)


def moves_left_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    max_effect: float = 0.0345,
) -> Optional[torch.Tensor]:
    """Adoption ADP-13: MLH auxiliary loss on log(1 + moves left).

    ``target < 0`` means "unknown" (the record-v3 sentinel) and is skipped, so a
    buffer that predates plies_left contributes nothing instead of teaching the
    head that every position has -1 moves left. Weighted by lc0's published
    ``mlh_max_effect`` (0.0345), which keeps the auxiliary term from swamping the
    policy/value gradients.
    """
    flat_target = target.reshape(-1).float()
    valid = flat_target >= 0
    if not bool(valid.any()):
        return None
    flat_pred = pred.reshape(-1).float()[valid]
    log_target = torch.log1p(flat_target[valid])
    return float(max_effect) * F.smooth_l1_loss(flat_pred, log_target)


def _legal_move_mask(visits: torch.Tensor) -> torch.Tensor:
    """Derive a legal-move mask from MCTS visit counts.

    MCTS only ever visits legal moves, so ``visits > 0`` identifies a subset of the
    legal actions for a position. Rows with no visits at all keep a single slot so
    that ``log_softmax`` stays finite (such rows carry a zero policy target anyway).
    """
    mask = visits > 0
    empty = ~mask.any(dim=-1)
    if bool(empty.any()):
        mask = mask.clone()
        mask[empty, 0] = True
    return mask


def classify_optimizer_state(ckpt: Dict[str, Any]) -> str:
    """Classify a checkpoint's optimizer state without loading it into an optimizer.

    Returns one of ``"SGD"``, ``"AdamW"`` (any Adam-family state), ``"empty"``
    (optimizer present but no per-parameter state yet — always safe), or
    ``"unknown"``. ``None``/absent optimizer state is ``"empty"``.

    Audit RL-09 / ZC-282: the per-parameter contents decide whenever they identify a
    family. When per-parameter state is absent (unstepped optimizer), param_groups
    hyperparameters are inspected to distinguish unstepped SGD / AdamW from truly empty state.
    A ``_optimizer_type`` stamp is honored only when it agrees with (or carries more
    information than) the contents.
    """
    opt_state = ckpt.get("optimizer")
    if opt_state is None:
        return "empty"
    stamped = ckpt.get("_optimizer_type")
    state = opt_state.get("state") if isinstance(opt_state, dict) else None
    param_groups = opt_state.get("param_groups") if isinstance(opt_state, dict) else None

    # Inspect param_groups for optimizer family clues (ZC-282: unstepped SGD detection)
    pg_class: Optional[str] = None
    if isinstance(param_groups, list) and param_groups:
        for pg in param_groups:
            if not isinstance(pg, dict):
                continue
            pg_keys = set(pg.keys())
            if pg_keys & {"betas", "eps", "amsgrad"}:
                pg_class = "AdamW"
                break
            if pg_keys & {"dampening", "nesterov"} or ("momentum" in pg_keys and "betas" not in pg_keys):
                pg_class = "SGD"
                break

    if not isinstance(state, dict) or not state:
        # No per-parameter state: declared identity wins if present; otherwise fallback to param_groups classification
        if isinstance(stamped, str) and stamped:
            return stamped
        return pg_class if pg_class is not None else "empty"

    content_class: Optional[str] = None
    saw_any_keys = False
    for per_param in state.values():
        if not isinstance(per_param, dict):
            continue
        keys = set(per_param.keys())
        if keys & {"exp_avg", "exp_avg_sq", "max_exp_avg_sq"}:
            content_class = "AdamW"
            break
        if "momentum_buffer" in keys:
            content_class = "SGD"
        saw_any_keys = saw_any_keys or bool(keys)
    if content_class is None:
        if saw_any_keys:
            # A non-empty but unrecognized optimizer state must never be
            # relabelled by a forged stamp (ZC-151).
            content_class = "unknown"
        elif pg_class is not None:
            content_class = pg_class
        else:
            content_class = "empty"
    if (
        isinstance(stamped, str)
        and stamped
        and stamped != content_class
        and content_class not in ("unknown", "empty")
    ):
        logger.warning(
            "Checkpoint stamp _optimizer_type=%r contradicts its optimizer state contents "
            "(%s); classifying by contents (audit RL-09).",
            stamped,
            content_class,
        )
        return content_class
    if isinstance(stamped, str) and stamped:
        return stamped
    return content_class


def inspect_rl_checkpoint(
    path: Union[str, Path],
    expected_arch: Optional[Tuple[int, int]] = (12, 128),
) -> Optional[Dict[str, Any]]:
    """Read an RL checkpoint's metadata cheaply, or return None if unusable.

    Used by auto-resume selection: a file that cannot be opened, lacks model
    weights, or fails the architecture header is never a resume candidate.
    The heavy state is memory-mapped so only metadata tensors are materialized.
    """
    p = Path(path)
    if not p.is_file():
        return None
    try:
        try:
            ckpt = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        except TypeError:  # older torch without mmap
            ckpt = torch.load(p, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, KeyError, ValueError, EOFError, pickle.UnpicklingError) as e:
        logger.warning("Skipping unreadable checkpoint %s: %s", p, e)
        return None
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        logger.warning("Skipping checkpoint %s: no 'model' weights", p)
        return None
    blocks = ckpt.get("num_blocks")
    filters = ckpt.get("num_filters")
    if blocks is not None and filters is not None and expected_arch is not None:
        if (int(blocks), int(filters)) != expected_arch:
            logger.warning(
                "Skipping checkpoint %s: architecture %sx%s does not match expected %sx%s",
                p,
                blocks,
                filters,
                expected_arch[0],
                expected_arch[1],
            )
            return None
    ledger = ckpt.get("run_metadata")
    return {
        "path": str(p),
        "step": int(ckpt.get("step", 0) or 0),
        "optimizer_class": classify_optimizer_state(ckpt),
        "model_version": ckpt.get("model_version"),
        # Checkpoint type stamp (audit SR-03): "rl" for trainer checkpoints;
        # None for pre-stamp legacy files; other values (e.g. "finetune") are
        # never eligible for RL resume.
        "checkpoint_type": ckpt.get("checkpoint_type"),
        # Buffer association (audit SR-04): the full snapshot when present,
        # the legacy write-head/size pair otherwise.
        "buffer_state": ckpt.get("buffer_state"),
        "buffer_size": ckpt.get("buffer_size"),
        "buffer_write_head": ckpt.get("buffer_write_head"),
        "last_push_step": ckpt.get("last_push_step"),
        "mtime": p.stat().st_mtime,
        # Resume-selection inputs (findings CKP-01/CKP-08): a weights-only
        # container in the RL directory must never be picked as a resume point,
        # and a checkpoint that records a failed run must not silently look
        # like a clean one. ``checkpoint_type`` (stamped above, audit SR-03)
        # participates in that gate too.
        "optimizer_type_stamp": ckpt.get("_optimizer_type"),
        "run_state": (
            ledger.get("run_state") or ledger.get("status") or ledger.get("final_status")
            if isinstance(ledger, dict)
            else (ckpt.get("run_state") or ckpt.get("status") or ckpt.get("final_status"))
        ),
        "run_id": ledger.get("run_id") if isinstance(ledger, dict) else None,
    }


def is_resumable_candidate(info: Dict[str, Any]) -> tuple[bool, str]:
    """Decide whether ``inspect_rl_checkpoint`` output may be an auto-resume point.

    A candidate must either carry SGD optimizer state, or *declare itself* an
    RL training checkpoint (a first-save RL checkpoint legitimately has no
    per-parameter optimizer state yet). A weights-only export/container — no
    ``checkpoint_type``, no ``_optimizer_type`` — is never resumable, no matter
    where it is copied (findings CKP-08/CKP-09).
    """
    opt = info.get("optimizer_class")
    if opt == "SGD":
        return True, "SGD optimizer state"
    if opt == "empty":
        declared = info.get("checkpoint_type")
        stamped = info.get("optimizer_type_stamp")
        if declared == "rl" or stamped == "SGD":
            return True, "declared RL checkpoint without per-parameter optimizer state yet"
        return (
            False,
            "no optimizer state and not declared as an RL checkpoint "
            "(weights-only container; must not become a resume point)",
        )
    return False, f"optimizer state is {opt} (foreign/poisoned — not resumable by an SGD trainer)"


class RLTrainer:
    """Continuous RL trainer for self-play experience.

    Optimizer: SGD with momentum 0.9 and weight decay 1e-4.
    Policy head: cross-entropy over full-search visit distributions (temperature sharpened).
    WDL head: cross-entropy over WDL outcomes, applied to every sampled position.
    """

    def __init__(
        self,
        model: nn.Module,
        replay_buffer: Any,
        device: Optional[Union[str, torch.device]] = None,
        base_lr: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        warmup_steps: int = 500,
        total_steps: int = 100_000,
        min_lr: float = 1e-4,
        batch_size: int = 256,
        push_freq: int = 200,
        checkpoint_interval_sec: float = 1800.0,
        checkpoint_dir: Optional[Union[str, Path]] = None,
        sync_weights_path: Optional[Union[str, Path]] = None,
        reload_queue: Optional[Any] = None,
        direct_server: Optional[Any] = None,
        use_bfloat16: bool = True,
        gpu_cache_capacity: Optional[int] = None,
        policy_target_temp: float = 0.5,
        entropy_bonus: float = 0.001,
        entropy_bonus_end: Optional[float] = None,
        artifact_ticket: Optional[ProductionWriteTicket] = None,
        label: str = "rl-trainer",
        normalize_policy_by_batch: bool = True,
        seed: Optional[int] = None,
        mlh_weight: float = 0.0,
        mlh_max_effect: float = 0.0345,
    ) -> None:
        """Construct the trainer.

        ``checkpoint_dir``/``sync_weights_path`` are artifacts paths and are
        **never** resolved against the process working directory (finding
        CKP-04: CWD-relative defaults let a 2x32 test model overwrite the
        production ``live_weights.pt`` on 2026-10-30). Relative paths resolve
        against the repository root; when omitted entirely the trainer writes
        into a session temporary directory and says so loudly — production
        callers must name their output tree explicitly, which also mints the
        :class:`ProductionWriteTicket` that protected destinations require.
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.device_type: str = self.device.type

        if self.device.type == "cuda":
            self.model = model.to(self.device, memory_format=torch.channels_last)
        else:
            self.model = model.to(self.device)
        self.replay_buffer = replay_buffer
        self.batch_size = batch_size
        self.push_freq = push_freq
        self.checkpoint_interval_sec = checkpoint_interval_sec
        if checkpoint_dir is None:
            session_dir = Path(tempfile.mkdtemp(prefix=f"zeropawn_{label}_"))
            logger.warning(
                "RLTrainer constructed without an explicit checkpoint_dir; writing to session "
                "directory %s. Production training must pass an explicit checkpoint directory.",
                session_dir,
            )
            checkpoint_dir = session_dir
        self.checkpoint_dir = resolve_artifact_path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if sync_weights_path is None:
            sync_weights_path = self.checkpoint_dir / "live_weights.pt"
        self.sync_weights_path = resolve_artifact_path(sync_weights_path)
        self.sync_weights_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifact_ticket = artifact_ticket
        if self.artifact_ticket is None and is_production_artifact(self.checkpoint_dir):
            num_blocks = int(getattr(self.model, "num_blocks", 0))
            num_filters = int(getattr(self.model, "num_filters", 0))
            if num_blocks >= 12 and num_filters >= 128:
                self.artifact_ticket = ProductionWriteTicket.issue_for_launcher(
                    "train_rl:production_model",
                    reason=f"production scale ({num_blocks}x{num_filters}) RL training checkpoint_dir={self.checkpoint_dir}",
                )

        self.reload_queue = reload_queue
        self.direct_server = direct_server
        self.use_bfloat16 = use_bfloat16 and self.device.type == "cuda"

        if gpu_cache_capacity is not None:
            self.gpu_cache_capacity = int(gpu_cache_capacity)
        else:
            self.gpu_cache_capacity = None

        self.base_lr = float(base_lr)
        self.min_lr = float(min_lr)
        # Optimizer hyperparameters kept as attributes: save_checkpoint()
        # re-reads them (audit S2-09 kept these real assignments from the
        # former alias block; the rest of that block was literal
        # ``self.x = self.x`` no-ops and is deleted).
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.policy_target_temp = float(policy_target_temp)
        # Audit RL-29: tau=1.0 trains the RAW stored visit distribution (no
        # normalization) instead of the AlphaZero-style sharpened target, and
        # a non-positive tau is mathematically meaningless (1/tau). Keep the
        # historical 1.0 behavior working, but never silently.
        if self.policy_target_temp <= 0:
            raise ValueError(
                f"policy_target_temp must be > 0 (got {self.policy_target_temp}); "
                "the supported range is (0, 1] with 0.5 as the configured default."
            )
        if self.policy_target_temp == 1.0:
            logger.warning(
                "policy_target_temp=1.0 trains RAW un-normalized MCTS visit distributions "
                "(audit RL-29 config hazard). The configured default is 0.5 (squared-visit "
                "sharpening); only override deliberately."
            )
        self.entropy_bonus = float(entropy_bonus)
        self.entropy_bonus_end: Optional[float] = (
            float(entropy_bonus_end) if entropy_bonus_end is not None else None
        )
        self.normalize_policy_by_batch = bool(normalize_policy_by_batch)
        # Adoption ADP-13 (audit S09-F02): the RL-side moves-left auxiliary
        # loss was unreachable dead code — nothing ever assigned these
        # attributes, so ``_train_step_impl``'s branch could never activate.
        # The production launcher threads the configured MLH weight here (the
        # same value that governs self-play PUCT selection); 0.0 keeps the
        # aux branch inert (legacy behavior).
        self.mlh_weight = float(mlh_weight)
        self.mlh_max_effect = float(mlh_max_effect)

        # Optimizer: SGD with momentum 0.9 and weight decay 1e-4
        self.optimizer = SGD(
            self.model.parameters(),
            lr=base_lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )

        # Learning rate schedule
        self.scheduler = WarmupCosineDecayScheduler(
            optimizer=self.optimizer,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            base_lr=base_lr,
            min_lr=min_lr,
        )

        self.step_num = 0
        self.last_checkpoint_time = time.time()
        self.last_push_step = 0
        self.model_version = getattr(self.model, "model_version", 0)
        # Weight-push telemetry: every push attempt is counted so a failing
        # learner-to-actor loop is visible in metrics, not just in logs.
        self.push_success_count = 0
        self.push_failure_count = 0
        self._weight_push_pending = False
        # Audit RL-04: batches whose optimizer update was skipped (non-finite
        # loss or gradients). step_num counts successful updates only; this
        # counter keeps the attempted-but-skipped work visible in telemetry.
        self.skipped_step_count = 0
        # ZC-202: Consecutive failure / non-finite skip counter
        self.consecutive_failures = 0
        self._resume_parent_identity: Optional[Dict[str, Any]] = None
        # Audit RL-35: the human/tactical mix actually assembled by the most
        # recent replay sample (empty when the batch was supplied directly).
        self._last_sample_mixes: Dict[str, float] = {}
        # Provenance for warm starts (set by load_checkpoint): the supervised
        # checkpoint this run started from is metadata, NOT RL progress —
        # step_num must only ever count this run's own SGD updates.
        self.inherited_step_num = 0
        self.warm_start_path: Optional[str] = None
        self.warm_start_step: Optional[int] = None
        # ZC-297: Explicit seed parameter and generator seeding
        self.seed: Optional[int] = int(seed) if seed is not None else None
        if self.seed is not None:
            random.seed(self.seed)
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)

        # Run provenance written into every checkpoint and by the orchestrator
        # (run_id, warm-start record, run_status, termination time, ...);
        # initialized below via build_run_metadata.
        # Sampling provenance of the most recent batch (set in train_step).
        self._last_sampling_stats: Dict[str, Any] = {
            "sample_source": "none",
            "sampled_selfplay_rows": 0,
            "sampled_rows_with_game_id": 0,
            "sampled_unique_games": 0,
            "staleness_fallbacks": 0,
        }

        # Run-status ledger (finding CKP-01): every checkpoint this trainer
        # writes embeds this dict, so a structurally valid checkpoint from a
        # failed run can never masquerade as a completed one. The orchestrator
        # (or load_checkpoint for a resume) replaces/extends it.
        self.run_metadata: Dict[str, Any] = build_run_metadata(
            run_id=f"rl-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}",
            run_type="rl",
            seed=self.seed,
            config={
                "base_lr": float(base_lr),
                "min_lr": float(min_lr),
                "momentum": float(momentum),
                "weight_decay": float(weight_decay),
                "warmup_steps": int(warmup_steps),
                "total_steps": int(total_steps),
                "batch_size": int(batch_size),
                "push_freq": int(push_freq),
                "policy_target_temp": float(policy_target_temp),
                "entropy_bonus": float(entropy_bonus),
                "entropy_bonus_end": self.entropy_bonus_end,
                "mlh_weight": float(self.mlh_weight),
                "mlh_max_effect": float(self.mlh_max_effect),
            },
        )
        self.provenance: Dict[str, Any] = {}

        # Dedicated non-default CUDA stream for training pipeline
        if self.device.type == "cuda":
            try:
                self.train_stream = torch.cuda.Stream(device=self.device, priority=0)
            except Exception:
                self.train_stream = torch.cuda.Stream(device=self.device)
        else:
            self.train_stream = None

        # Enable Tier 1 GPU cache on replay buffer if running on CUDA and available
        if self.device.type == "cuda" and hasattr(self.replay_buffer, "enable_gpu_cache"):
            if getattr(self.replay_buffer, "gpu_cache", None) is None:
                if not (self.gpu_cache_capacity is not None and self.gpu_cache_capacity <= 0):
                    gpu_cap = min(
                        self.gpu_cache_capacity or getattr(self.replay_buffer, "capacity", 0),
                        getattr(self.replay_buffer, "capacity", self.gpu_cache_capacity or 0),
                    )
                    self.replay_buffer.enable_gpu_cache(capacity=gpu_cap, device=self.device)

        # Audit S2-09: the former "snapshot attribute aliases" block here
        # (``self.optimizer = self.optimizer`` and friends) was deleted — every
        # statement was a literal self-assignment no-op, and reflection-style
        # readers (getattr on run_metadata/step_num/push counters) reference
        # attributes set above, not aliases.

    # Keys torch re-derives on load or shares across optimizer families.
    _COMMON_OPTIMIZER_KEYS = frozenset(
        {
            "lr",
            "weight_decay",
            "maximize",
            "foreach",
            "fused",
            "differentiable",
            "capturable",
            "nesterov",
            "initial_lr",
        }
    )

    def _optimizer_state_compatible(
        self,
        opt_state: Dict[str, Any],
        saved_type: Optional[str],
        path: Union[str, Path],
    ) -> bool:
        """Return True only when optimizer state may be restored without poisoning this trainer.

        Restoring a foreign optimizer's state_dict (e.g. supervised AdamW state into the
        RL SGD optimizer) silently replaces SGD's hyperparameters and crashes on the
        first step with ``KeyError: 'momentum'``. Per the optimizer-isolation decision,
        model weights are always restored; foreign optimizer state is discarded.
        """
        current_type = type(self.optimizer).__name__
        if saved_type is not None:
            if saved_type == current_type:
                return True
            logger.warning(
                "Checkpoint optimizer (%s) differs from configured optimizer (%s); "
                "restoring model weights only (optimizer state discarded): %s",
                saved_type,
                current_type,
                path,
            )
            return False
        current_keys: set = set()
        for group in self.optimizer.param_groups:
            current_keys.update(group.keys())
        for group in opt_state.get("param_groups") or []:
            extra = (
                {k for k in group if k not in current_keys}
                - self._COMMON_OPTIMIZER_KEYS
                - {"params"}
            )
            if extra:
                logger.warning(
                    "Checkpoint optimizer state (unexpected keys %s) does not match "
                    "configured optimizer (%s); restoring model weights only "
                    "(optimizer state discarded): %s",
                    sorted(extra),
                    current_type,
                    path,
                )
                return False
        return True

    def load_checkpoint(
        self,
        path: Union[str, Path],
        scheduler_override: bool = True,
        reset_step: bool = False,
        warm_start: bool = False,
        allow_buffer_mismatch: bool = False,
        reset_buffer: bool = False,
        verify_identity: str = "auto",
        allow_scheduler_geometry_mismatch: bool = False,
    ) -> int:
        """Resume training from a checkpoint.

        ``reset_step=True`` (Stage A alias: ``warm_start=True``) marks a *warm
        start*: model weights are adopted but the checkpoint's step counter,
        push counter, and LR-schedule position belong to a foreign
        (supervised) run, so RL progress restarts at 0 and the inherited
        counter is kept only as provenance metadata. Resuming this run's own
        checkpoint uses the default.

        Buffer reconciliation is a two-stage contract (SR-04 identity + CKP-05
        triple). Validation performed before any state is touched (findings
        CKP-01/05/06/10 and roadmap phases I/J/P):

        * the schema contract (``validate_checkpoint_schema``) — current format
          fully validated, legacy artifacts accepted explicitly with a warning,
          newer/unknown formats rejected;
        * the run-status ledger is surfaced (``describe_run_status``) so a
          failed run's checkpoint cannot be read as a completed one;
        * registry identity is verified against the exact file being loaded
          (``verify_identity``: "auto" checks registered artifacts and rejects
          hash drift, quarantine, and disqualification; "required" also refuses
          unregistered files; "off" skips);
        * stage 1 (audit SR-04): the checkpoint's stored buffer snapshot
          (``buffer_state``, or the legacy ``buffer_size``/``buffer_write_head``
          pair) must be consistent with the LIVE buffer — ``match`` or a
          verifiably appended ``ahead`` state. Any other combination raises
          :class:`BufferCheckpointMismatchError` unless the operator
          acknowledges it explicitly (``allow_buffer_mismatch=True``, or the
          stronger ``reset_buffer=True``; both loudly logged). The live buffer
          pointer is NEVER overwritten from the checkpoint;
        * stage 2 (finding CKP-05, full resume only): the snapshot triple and
          generation are reconciled with the live buffer as a unit
          (``reset_buffer`` acknowledges a deliberate reset);
          ``allow_buffer_mismatch=True`` also downgrades stage-2 refusals to
          loud, recorded overrides so one acknowledgement cannot be silently
          undone by the other stage.
        """
        path_str = str(path)
        # ZC-066: set only when the buffer snapshot must be reconciled AFTER
        # model/optimizer adoption succeeds.
        pending_buffer_restore = False
        reset_step = bool(reset_step or warm_start)
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=True)
        except (OSError, RuntimeError, KeyError) as e:
            raise RuntimeError(f"Failed to load RL checkpoint '{path_str}': {e}") from e
        if not isinstance(ckpt, dict) or "model" not in ckpt:
            raise RuntimeError(f"Checkpoint '{path_str}' is invalid: missing 'model' weights.")

        verification = self._verify_checkpoint_identity(path, verify_identity)
        if verification is not None:
            logger.info("[IDENTITY] %s", verification)

        # Domain-level gates first (architecture, then optimizer family): these
        # produce the specific diagnostics users act on. The schema contract is
        # enforced immediately afterwards, before ANY state is adopted.
        _validate_arch(
            ckpt,
            self.model,
            getattr(self.model, "num_blocks", 12),
            getattr(self.model, "num_filters", 128),
            path_str,
        )
        _validate_checkpoint_optimizer_compatibility(ckpt, path_str, warm_start=reset_step)

        verdict = validate_checkpoint_schema(
            ckpt,
            path=path_str,
            expected_family=None if reset_step else "rl",
            allow_legacy=True,
            require_full_state=not reset_step,
        )
        for warning in verdict.warnings:
            logger.warning("[SCHEMA] %s: %s", Path(path_str).name, warning)
        ledger = ckpt.get("run_metadata")
        for warning in validate_run_metadata(ledger, path=path_str, required=not verdict.is_legacy):
            logger.warning("[RUN-STATUS] %s: %s", Path(path_str).name, warning)
        logger.info(
            "[RUN-STATUS] %s predecessor: %s", Path(path_str).name, describe_run_status(ledger)
        )
        if isinstance(ledger, dict) and ledger.get("run_state") == RUN_STATE_FAILED:
            logger.warning(
                "Checkpoint '%s' records a FAILED run (%s). Resuming is allowed, but the "
                "failure is preserved in the new run's ledger as predecessor status.",
                path_str,
                ledger.get("failure_reason"),
            )

        # Dataset identity compatibility check (DI-04 / P1-5)
        saved_dataset = None
        if isinstance(ledger, dict) and isinstance(ledger.get("dataset"), dict):
            saved_dataset = ledger.get("dataset")
        elif isinstance(ckpt.get("provenance"), dict) and isinstance(
            ckpt["provenance"].get("dataset"), dict
        ):
            saved_dataset = ckpt["provenance"].get("dataset")

        buf = getattr(self, "replay_buffer", None)
        if buf is None:
            buf = getattr(self, "buffer", None)
        if saved_dataset and buf is not None and getattr(buf, "human_data_gate", None) is not None:
            saved_human = saved_dataset.get("human", {}) if isinstance(saved_dataset, dict) else {}
            saved_receipt_id = saved_human.get("receipt_id")
            gate = buf.human_data_gate
            curr_receipt_id = (
                f"sha256:{hashlib.sha256(json.dumps(gate.receipt, sort_keys=True).encode()).hexdigest()[:16]}"
                if isinstance(gate.receipt, dict)
                else None
            )
            if saved_receipt_id and curr_receipt_id and saved_receipt_id != curr_receipt_id:
                logger.warning(
                    "[DATASET-MISMATCH] Resumed RL checkpoint '%s' was trained on human dataset receipt %s, "
                    "but current run is gated against human dataset receipt %s.",
                    Path(path_str).name,
                    saved_receipt_id,
                    curr_receipt_id,
                )

        # Validate scheduler geometry compatibility before mutating model state (ZC-086 / RL-07)
        saved_sched = ckpt.get("scheduler")
        if (
            isinstance(saved_sched, dict)
            and not reset_step
            and hasattr(self.scheduler, "load_state_dict")
            and (
                (
                    saved_sched.get("warmup_steps") is not None
                    and int(saved_sched["warmup_steps"]) != self.warmup_steps
                )
                or (
                    saved_sched.get("total_steps") is not None
                    and int(saved_sched["total_steps"]) != self.total_steps
                )
            )
        ):
            detail = (
                f"checkpoint scheduler geometry (warmup_steps="
                f"{saved_sched.get('warmup_steps')}, total_steps="
                f"{saved_sched.get('total_steps')}) differs from the configured RL "
                f"schedule (warmup_steps={self.warmup_steps}, "
                f"total_steps={self.total_steps})"
            )
            if not allow_scheduler_geometry_mismatch:
                raise RuntimeError(
                    f"Refusing to resume '{path_str}': {detail}. Inheriting foreign "
                    "scheduler geometry would silently reshape the LR schedule and "
                    "collapse the learning rate (audit RL-07). Pass "
                    "allow_scheduler_geometry_mismatch=True to adopt the checkpoint's "
                    "schedule deliberately, or warm-start weights-only instead."
                )
            logger.warning(
                "[SCHEDULER] adopting foreign scheduler geometry by explicit override: %s",
                detail,
            )

        # Snapshot replay-buffer cursors before reconciliation so a failed resume
        # rolls back any buffer-cursor mutation alongside model/optimizer state (ZC-086).
        _buf_sentinel = object()
        orig_buf_write_head = (
            getattr(self.replay_buffer, "write_head", _buf_sentinel)
            if self.replay_buffer is not None
            else _buf_sentinel
        )
        orig_buf_size = (
            getattr(self.replay_buffer, "size", _buf_sentinel)
            if self.replay_buffer is not None
            else _buf_sentinel
        )
        orig_buf_total_added = (
            getattr(self.replay_buffer, "total_added", _buf_sentinel)
            if self.replay_buffer is not None
            else _buf_sentinel
        )

        # ── Replay-buffer ↔ checkpoint reconciliation before mutation (ZC-086 / SR-04 / CKP-05) ──
        if hasattr(self.replay_buffer, "write_head"):
            snapshot = ckpt.get("buffer_state")
            if snapshot is None and (
                ckpt.get("buffer_size") is not None or ckpt.get("buffer_write_head") is not None
            ):
                snapshot = {
                    "size": ckpt.get("buffer_size"),
                    "write_head": ckpt.get("buffer_write_head"),
                }
            pending_buffer_restore = False
            has_snapshot_apis = callable(
                getattr(self.replay_buffer, "buffer_state", None)
            ) or callable(getattr(self.replay_buffer, "checkpoint_consistency", None))
            if not has_snapshot_apis:
                if ckpt.get("buffer_write_head") is not None:
                    try:
                        head = int(ckpt["buffer_write_head"])
                        cap = getattr(self.replay_buffer, "capacity", None)
                        if cap and cap > 0:
                            head = head % cap
                        self.replay_buffer.write_head = head
                    except (ValueError, TypeError):
                        logger.debug("Ignoring invalid buffer_write_head in '%s'", path_str)
            elif snapshot is None:
                logger.info(
                    "[BUFFER] checkpoint '%s' carries no buffer snapshot (legacy format); "
                    "live buffer state kept as-is",
                    path_str,
                )
            elif reset_step:
                self._assert_buffer_pairing(
                    snapshot,
                    path_str,
                    allow_override=allow_buffer_mismatch or reset_buffer or warm_start,
                )
            else:
                # ZC-066: defer the mutating restore until model AND optimizer
                # adoption have both succeeded. Restoring here rewrote the
                # replay buffer and flushed meta.json even when
                # model.load_state_dict failed moments later.
                pending_buffer_restore = True

        # Snapshot in-memory state for atomic rollback on adoption failure (ZC-086)
        orig_model_state = {k: v.clone() for k, v in self.model.state_dict().items()}
        orig_opt_state = copy.deepcopy(self.optimizer.state_dict())
        orig_step_num = self.step_num
        orig_last_push_step = self.last_push_step
        orig_model_version = getattr(self, "model_version", 0)
        orig_run_metadata = copy.deepcopy(self.run_metadata)

        try:
            self.model.load_state_dict(ckpt.get("model"))

            # Continuation lineage: a resumed run is a NEW run whose ledger names the
            # predecessor. Terminal predecessors are never re-opened (CKP-01 §6.4).
            self._resume_parent_identity = checkpoint_identity(path, hash_file=True)
            predecessor_ledger = dict(ledger) if isinstance(ledger, dict) else None
            buffer_resume_decision = self.run_metadata.get("buffer_resume_decision")
            self.run_metadata = build_run_metadata(
                run_type="rl-resume" if not reset_step else "rl-warm-start",
                seed=self.seed if self.seed is not None else self.run_metadata.get("seed"),
                config=self.run_metadata.get("config"),
                parent_checkpoint=self._resume_parent_identity,
                extra=({"predecessor_run": predecessor_ledger} if predecessor_ledger else {}),
            )
            if buffer_resume_decision is not None:
                self.run_metadata["buffer_resume_decision"] = buffer_resume_decision
            if reset_step:
                self.run_metadata["warm_start"] = path_str
            self.provenance = {}

            if reset_step:
                # Weights-only warm start (audit R-09): never adopt foreign
                # optimizer/scheduler state, and restart the RL schedule from
                # step 0 — the checkpointed step belongs to the source trainer
                # and is kept only as provenance.
                inherited_step = int(ckpt.get("step", 0) or 0)
                self.step_num = 0
                self.last_push_step = 0
                self.inherited_step_num = inherited_step
                self.warm_start_path = path_str
                self.warm_start_step = inherited_step
                self.scheduler.step(0)
                logger.info(
                    "Warm start from '%s': weights loaded; optimizer/scheduler state "
                    "ignored; RL step counter reset to 0 (inherited source step %d).",
                    path_str,
                    inherited_step,
                )
                return self.step_num

            opt_state = ckpt.get("optimizer")
            if opt_state is not None:
                if self._optimizer_state_compatible(opt_state, ckpt.get("_optimizer_type"), path_str):
                    try:
                        self.optimizer.load_state_dict(opt_state)
                    except (RuntimeError, KeyError, ValueError) as e:
                        raise RuntimeError(
                            f"Checkpoint '{path_str}' has an incompatible optimizer state: {e}"
                        ) from e

            if saved_sched is not None and hasattr(self.scheduler, "load_state_dict"):
                try:
                    if scheduler_override:
                        saved_base_lr = saved_sched.get("base_lr")
                        saved_min_lr = saved_sched.get("min_lr")
                        cur_base_lr = getattr(self.scheduler, "base_lr", getattr(self, "base_lr", None))
                        cur_min_lr = getattr(self.scheduler, "min_lr", getattr(self, "min_lr", None))
                        if (
                            saved_base_lr is not None
                            and cur_base_lr is not None
                            and saved_base_lr != cur_base_lr
                        ) or (
                            saved_min_lr is not None
                            and cur_min_lr is not None
                            and saved_min_lr != cur_min_lr
                        ):
                            logger.warning(
                                "Ignoring saved scheduler lr (base_lr=%s, min_lr=%s); "
                                "explicit config takes precedence (base_lr=%s, min_lr=%s).",
                                saved_base_lr,
                                saved_min_lr,
                                cur_base_lr,
                                cur_min_lr,
                            )
                        self.scheduler.load_state_dict(saved_sched, override_lr=True)
                        if cur_base_lr is not None:
                            self.scheduler.base_lr = cur_base_lr
                        if cur_min_lr is not None:
                            self.scheduler.min_lr = cur_min_lr
                    else:
                        self.scheduler.load_state_dict(saved_sched)
                except (KeyError, ValueError, TypeError) as e:
                    logger.debug("Ignoring incompatible scheduler state in '%s': %s", path_str, e)

            self.step_num = int(ckpt.get("step", 0))
            self.last_push_step = int(ckpt.get("last_push_step", self.step_num))

            if pending_buffer_restore:
                # ZC-066: weights and optimizer are adopted; only now may the
                # buffer snapshot be reconciled (and meta.json rewritten).
                self._restore_buffer_state(
                    ckpt,
                    path_str,
                    reset_buffer=reset_buffer,
                    allow_mismatch=allow_buffer_mismatch,
                )

            # Drive the shared scheduler to the resumed step so the optimizer LR and the
            # scheduler counter both match the trainer's checkpointed position.
            if scheduler_override:
                self.scheduler.step(self.step_num)

            if ckpt.get("policy_target_temp") is not None:
                saved_temp = float(ckpt["policy_target_temp"])
                if saved_temp != self.policy_target_temp:
                    logger.info(
                        "Overriding saved policy_target_temp (%s) with explicit config (%s)",
                        saved_temp,
                        self.policy_target_temp,
                    )
            if ckpt.get("entropy_bonus") is not None:
                saved_entropy_bonus = float(ckpt["entropy_bonus"])
                if saved_entropy_bonus != self.entropy_bonus:
                    logger.info(
                        "Overriding saved entropy_bonus (%s) with explicit config (%s)",
                        saved_entropy_bonus,
                        self.entropy_bonus,
                    )

            if ckpt.get("rng_state") is not None:
                try:
                    rng = ckpt["rng_state"]
                    if hasattr(rng, "cpu"):
                        rng = rng.cpu()
                    if hasattr(rng, "to") and hasattr(rng, "dtype") and rng.dtype != torch.uint8:
                        rng = rng.to(torch.uint8)
                    torch.set_rng_state(rng)
                except (RuntimeError, ValueError, TypeError) as e:
                    logger.warning(
                        "Checkpoint '%s' torch RNG state could not be restored (%s); this run "
                        "continues with fresh torch RNG (bitwise RNG continuity is NOT claimed).",
                        path_str,
                        e,
                    )
            if ckpt.get("numpy_rng_state") is not None:
                try:
                    _restore_numpy_rng_state(ckpt["numpy_rng_state"])
                except (ValueError, TypeError) as e:
                    logger.warning(
                        "Checkpoint '%s' numpy RNG state could not be restored (%s); continuing "
                        "with fresh numpy RNG.",
                        path_str,
                        e,
                    )
            if ckpt.get("python_rng_state") is not None:
                try:
                    random.setstate(ckpt["python_rng_state"])
                except (ValueError, TypeError) as e:
                    logger.warning(
                        "Checkpoint '%s' python RNG state could not be restored (%s); continuing "
                        "with fresh python RNG.",
                        path_str,
                        e,
                    )
            self._restore_cuda_rng_state(ckpt.get("cuda_rng_state"), path_str)
            if ckpt.get("replay_buffer_rng") is not None and getattr(
                self, "replay_buffer", None
            ) is not None:
                try:
                    self.replay_buffer.set_rng_state(ckpt["replay_buffer_rng"])
                except (RuntimeError, ValueError, TypeError, KeyError) as e:
                    logger.warning(
                        "Checkpoint '%s' replay-buffer RNG state could not be restored (%s); "
                        "continuing with the current sampler state.",
                        path_str,
                        e,
                    )

            if "model_version" in ckpt:
                try:
                    self.model_version = int(ckpt["model_version"])
                except (TypeError, ValueError):
                    pass
                if self.direct_server is not None:
                    # Never move the server's version backwards: the checkpoint's
                    # version is a floor, not an assignment, so a resumed run
                    # keeps publishing monotonically after adopting weights
                    # (ZC-074).
                    self.direct_server.model_version = max(
                        int(getattr(self.direct_server, "model_version", 0) or 0),
                        int(self.model_version),
                    )
        except Exception:
            self.model.load_state_dict(orig_model_state)
            self.optimizer.load_state_dict(orig_opt_state)
            self.step_num = orig_step_num
            self.last_push_step = orig_last_push_step
            self.model_version = orig_model_version
            self.run_metadata = orig_run_metadata
            if self.replay_buffer is not None:
                if orig_buf_write_head is not _buf_sentinel:
                    self.replay_buffer.write_head = orig_buf_write_head
                if orig_buf_size is not _buf_sentinel:
                    self.replay_buffer.size = orig_buf_size
                if orig_buf_total_added is not _buf_sentinel:
                    self.replay_buffer.total_added = orig_buf_total_added
            raise

        logger.info("Resumed training from %s at step %d", path_str, self.step_num)
        return self.step_num

    # ── Identity verification (Phase J) ──────────────────────────────────────

    def _verify_checkpoint_identity(self, path: Union[str, Path], mode: str) -> Optional[str]:
        """Verify the exact file being loaded against the checkpoint registry.

        ``mode``: "off" skips; "required" also refuses unregistered files;
        "auto" (default) verifies registered artifacts and logs when a file is
        unregistered. Hash mismatches, quarantined, and disqualified entries are
        always refused — a file that changed after verification, or a
        quarantined snapshot, must never be resumed silently.
        """
        if mode == "off":
            return None
        from python.model.checkpoint_registry import verify_checkpoint_identity

        # The registry is discovered from the artifact's own tree (a worktree may
        # hold checkpoints whose governance record lives in the same tree).
        verdict = verify_checkpoint_identity(Path(path))
        if verdict["status"] == "unregistered":
            if mode == "required":
                raise RuntimeError(
                    f"Checkpoint '{path}' is not registered in docs/checkpoint_registry.json "
                    "(identity verification is required). Register it or pass "
                    "verify_identity='auto'."
                )
            return f"unregistered artifact (sha256 {verdict['sha256'][:16]}...); loading by explicit path"
        if verdict["status"] in ("quarantined", "disqualified") or verdict.get("source_status") in ("quarantined", "disqualified"):
            st = verdict["status"] if verdict["status"] in ("quarantined", "disqualified") else verdict.get("source_status")
            raise RuntimeError(
                f"Checkpoint '{path}' is {st} in the checkpoint registry "
                f"({verdict.get('detail', 'no detail')}). Refusing to load it."
            )
        if verdict["status"] == "hash_mismatch":
            raise RuntimeError(
                f"Checkpoint '{path}' hash {verdict['sha256'][:16]}... does not match its "
                f"registry record ({str(verdict.get('expected'))[:16]}...). The file changed "
                "after verification; provenance is broken. Refusing to load."
            )
        return (
            f"registry {verdict['status']} (entry {verdict.get('entry_id')}, "
            f"sha256 {verdict['sha256'][:16]}...)"
        )

    # ── Replay-buffer restoration contract (finding CKP-05) ──────────────────

    def _restore_buffer_state(
        self,
        ckpt: Dict[str, Any],
        path_str: str,
        *,
        reset_buffer: bool = False,
        allow_mismatch: bool = False,
    ) -> None:
        """Reconcile the checkpoint's buffer snapshot with the live buffer.

        Contract (explicit, fail-closed, recorded in run metadata):

        * ``reset_buffer`` — the operator already acknowledged losing buffer
          contents (``--reset-buffer``): the live counters are left untouched
          (an empty buffer stays empty; no records are invented), and the
          checkpoint's snapshot is kept as provenance only.
        * ``allow_mismatch`` — the operator already overrode the SR-04
          identity assertion (``--allow-buffer-mismatch``): the CKP-05
          refusals are downgraded to loud, recorded overrides with the same
          live-state-kept semantics, so one acknowledgement cannot be silently
          undone by the other stage.
        * incompatible generations — checkpoint and live buffer both carry a
          generation id and they differ: refused.
        * live buffer older or emptier than the checkpoint's snapshot: refused
          (restoring would silently discard records the checkpoint expects).
        * live buffer same generation (or unknown legacy markers) and equal-or-
          newer: the **live** triple (write_head, size, total_added) is adopted
          as a unit, so the ring stays internally consistent and no consumer can
          observe a rewound head over a newer size.
        """
        live = None
        if hasattr(self.replay_buffer, "buffer_state"):
            try:
                live = dict(self.replay_buffer.buffer_state())
            except Exception:  # pragma: no cover - defensive
                live = None
        if live is None:
            live = {
                "write_head": int(getattr(self.replay_buffer, "write_head", 0) or 0),
                "size": int(len(self.replay_buffer))
                if hasattr(self.replay_buffer, "__len__")
                else 0,
                "total_added": int(getattr(self.replay_buffer, "total_added", 0) or 0),
                "capacity": int(getattr(self.replay_buffer, "capacity", 0) or 0),
                "generation": getattr(self.replay_buffer, "buffer_generation", None),
            }

        saved_state = ckpt.get("buffer_state")
        if not isinstance(saved_state, dict):
            # Legacy checkpoint: only buffer_write_head/buffer_size exist.
            saved_head = ckpt.get("buffer_write_head")
            saved_size = ckpt.get("buffer_size")
            if saved_head is None and saved_size is None:
                logger.info(
                    "[BUFFER] Checkpoint '%s' carries no buffer snapshot; live buffer state is "
                    "unchanged (%s).",
                    path_str,
                    live,
                )
                self.run_metadata["buffer_resume_decision"] = {
                    "decision": "checkpoint_has_no_buffer_state",
                    "live": live,
                }
                return
            saved_state = {
                "write_head": int(saved_head or 0),
                "size": int(saved_size or 0),
                "total_added": int(saved_size or 0),  # legacy: no total_added was recorded
                "capacity": None,
                "generation": None,
                "legacy": True,
            }
        saved = {
            "write_head": int(saved_state.get("write_head") or 0),
            "size": int(saved_state.get("size") or 0),
            "total_added": int(saved_state.get("total_added") or saved_state.get("size") or 0),
            "capacity": saved_state.get("capacity"),
            "generation": saved_state.get("generation"),
            "legacy": bool(saved_state.get("legacy", False)),
        }

        decision: Dict[str, Any] = {
            "checkpoint": saved,
            "live": live,
            "policy": "live-if-newer (same generation)",
        }

        if reset_buffer:
            decision["decision"] = "reset_buffer_explicit"
            logger.info(
                "[BUFFER] --reset-buffer given: live buffer starts fresh (size=%s) and the "
                "checkpoint's snapshot %s is retained as provenance only. No records are "
                "invented from the checkpoint.",
                live["size"],
                {k: saved[k] for k in ("write_head", "size", "total_added")},
            )
            self.run_metadata["buffer_resume_decision"] = decision
            return

        if allow_mismatch:
            decision["decision"] = "allow_buffer_mismatch_explicit"
            logger.warning(
                "[BUFFER OVERRIDE] --allow-buffer-mismatch given: the checkpoint's snapshot %s "
                "is NOT reconciled against the live buffer (size=%s, head=%s, total_added=%s); "
                "the live state is kept as-is and its save generation is not asserted. This "
                "pairing was explicitly acknowledged.",
                {k: saved[k] for k in ("write_head", "size", "total_added")},
                live["size"],
                live["write_head"],
                live["total_added"],
            )
            self.run_metadata["buffer_resume_decision"] = decision
            return

        # SR-04 identity class: a snapshot from a DIFFERENT buffer directory is
        # a pairing error, not a state contradiction — it refuses with
        # :class:`BufferCheckpointMismatchError` before any triple logic runs.
        saved_buffer_id = saved_state.get("buffer_id") if isinstance(saved_state, dict) else None
        live_buffer_id = getattr(self.replay_buffer, "buffer_id", None)
        if (
            saved_buffer_id is not None
            and live_buffer_id is not None
            and str(saved_buffer_id) != str(live_buffer_id)
        ):
            decision["decision"] = "refused_different_buffer_directory"
            self.run_metadata["buffer_resume_decision"] = decision
            raise BufferCheckpointMismatchError(
                f"Checkpoint '{path_str}' was saved against replay buffer {saved_buffer_id} "
                f"but the live buffer is {live_buffer_id} (a different directory). Pairing "
                "them would mix unrelated self-play data. The live buffer state (size="
                f"{live['size']}, write_head={live['write_head']}) is authoritative; pass "
                "--allow-buffer-mismatch or --reset-buffer to acknowledge explicitly."
            )

        saved_gen = saved.get("generation")
        live_gen = live.get("generation")
        if saved_gen and live_gen and saved_gen != live_gen:
            decision["decision"] = "refused_generation_mismatch"
            self.run_metadata["buffer_resume_decision"] = decision
            raise BufferRestoreError(
                f"Refusing to resume '{path_str}': the checkpoint was saved against replay-buffer "
                f"generation {saved_gen} but the live buffer is generation {live_gen}. Splicing "
                "two generations would mix unrelated self-play data. Pass --reset-buffer to "
                "acknowledge starting from the live buffer as-is, or restore the matching buffer."
            )

        if (
            live["size"] == 0
            and live["total_added"] == 0
            and (saved["size"] > 0 or saved["total_added"] > 0)
        ):
            decision["decision"] = "refused_live_buffer_empty"
            self.run_metadata["buffer_resume_decision"] = decision
            raise BufferRestoreError(
                f"Refusing to resume '{path_str}': the checkpoint expects "
                f"{saved['size']:,} buffered records but the live replay buffer is empty. "
                "Restoring the checkpoint pointer into an empty buffer would fabricate a "
                "state that does not exist. Pass --reset-buffer to continue from the empty "
                "buffer knowingly (the checkpoint's records are then unrecoverable)."
            )

        if live["total_added"] < saved["total_added"]:
            decision["decision"] = "refused_live_buffer_older"
            self.run_metadata["buffer_resume_decision"] = decision
            raise BufferRestoreError(
                f"Refusing to resume '{path_str}': the checkpoint snapshot holds "
                f"{saved['total_added']:,} records but the live buffer only has "
                f"{live['total_added']:,}. The live buffer is older than the checkpoint "
                "snapshot (records were lost or replaced). Pass --reset-buffer to acknowledge."
            )

        # Equal-or-newer live state, compatible generation: adopt live as a unit.
        adopted = {
            "write_head": live["write_head"],
            "size": live["size"],
            "total_added": live["total_added"],
        }
        cap = live.get("capacity") or 0
        if cap > 0:
            if not (0 <= adopted["write_head"] < cap):
                raise BufferRestoreError(
                    f"Live replay buffer head {adopted['write_head']} is outside [0, {cap}); "
                    "refusing to resume on an inconsistent ring."
                )
            if not (0 <= adopted["size"] <= cap):
                raise BufferRestoreError(
                    f"Live replay buffer size {adopted['size']} is outside [0, {cap}]; "
                    "refusing to resume on an inconsistent ring."
                )
            if adopted["size"] < cap and adopted["write_head"] != adopted["size"]:
                decision["warning"] = (
                    f"non-wrapped ring with head {adopted['write_head']} != size "
                    f"{adopted['size']} (legacy metadata); adopting the live triple as-is"
                )
                logger.warning("[BUFFER] %s", decision["warning"])

        same = (
            saved["write_head"] == live["write_head"]
            and saved["size"] == live["size"]
            and saved["total_added"] == live["total_added"]
        )

        if not same:
            # Check if live buffer contains samples newer than restored model version (ZC-085).
            max_buf_ver = None
            if (
                hasattr(self.replay_buffer, "versions")
                and hasattr(self.replay_buffer, "size")
                and self.replay_buffer.size > 0
            ):
                v_slice = np.array(self.replay_buffer.versions[: self.replay_buffer.size], dtype=np.int32)
                valid_v = v_slice[v_slice >= 0]
                if valid_v.size > 0:
                    max_buf_ver = int(valid_v.max())

            target_version = getattr(self, "model_version", 0)
            if "model_version" in ckpt:
                try:
                    target_version = int(ckpt["model_version"])
                except (TypeError, ValueError):
                    pass

            if max_buf_ver is not None and max_buf_ver > target_version:
                logger.info(
                    "[BUFFER] Resuming earlier checkpoint (model_version=%d) against newer buffer "
                    "(max_version=%d). Rolling back replay buffer to match restored model era (ZC-085).",
                    target_version,
                    max_buf_ver,
                )
                if hasattr(self.replay_buffer, "rollback_to_model_version"):
                    self.replay_buffer.rollback_to_model_version(target_version, snapshot=saved_state)
                else:
                    if hasattr(self.replay_buffer, "write_head"):
                        self.replay_buffer.write_head = saved["write_head"]
                    if hasattr(self.replay_buffer, "size"):
                        self.replay_buffer.size = saved["size"]
                    if hasattr(self.replay_buffer, "total_added"):
                        self.replay_buffer.total_added = saved["total_added"]
                decision["decision"] = "rolled_back_to_checkpoint_version"
                self.run_metadata["buffer_resume_decision"] = decision
                return

        decision["decision"] = "identical_snapshot" if same else "adopted_live_newer"
        self.run_metadata["buffer_resume_decision"] = decision
        if same:
            logger.info(
                "[BUFFER] Checkpoint and live buffer agree exactly (head=%d, size=%d, "
                "total_added=%d, generation=%s).",
                live["write_head"],
                live["size"],
                live["total_added"],
                live_gen or "unknown",
            )
        else:
            logger.info(
                "[BUFFER] Live buffer is newer than the checkpoint snapshot; continuing from the "
                "LIVE state (head=%d, size=%d, total_added=%d) instead of rewinding to the "
                "checkpoint's (head=%d, size=%d, total_added=%d). The checkpoint snapshot is "
                "recorded in run metadata as provenance.",
                live["write_head"],
                live["size"],
                live["total_added"],
                saved["write_head"],
                saved["size"],
                saved["total_added"],
            )

        # SR-04 append-arithmetic assertion (audit SR-04, integrated): a live
        # ring that is equal-or-newer by count but NOT explainable as appends
        # from the checkpoint's snapshot is inconsistent — the records were
        # replaced rather than appended. Legacy snapshots (no total_added)
        # cannot be verified this way and are handled conservatively above.
        classify = getattr(self.replay_buffer, "checkpoint_consistency", None)
        if (
            not saved.get("legacy")
            and isinstance(saved_state, dict)
            and saved_state.get("total_added") is not None
            and callable(classify)
        ):
            verdict, detail = classify(saved_state)
            if verdict == "mismatch":
                decision["decision"] = "refused_ring_not_explainable_as_appends"
                self.run_metadata["buffer_resume_decision"] = decision
                raise BufferCheckpointMismatchError(
                    f"Checkpoint '{path_str}' buffer snapshot is inconsistent with the live "
                    f"replay buffer: {detail}. The live ring is not explainable as appends "
                    "from the checkpoint's state; pass --allow-buffer-mismatch or "
                    "--reset-buffer to acknowledge explicitly."
                )
            logger.info(
                "[BUFFER] checkpoint/buffer snapshot %s the live state (%s)",
                "matches" if verdict == "match" else "is behind",
                detail,
            )

    def _assert_buffer_pairing(
        self,
        snapshot: Dict[str, Any],
        path_str: str,
        *,
        allow_override: bool = False,
    ) -> None:
        """SR-04 pairing assertion without adopting any buffer state (warm start)."""
        classify = getattr(self.replay_buffer, "checkpoint_consistency", None)
        if not callable(classify):
            return
        verdict, detail = classify(snapshot)
        if verdict in ("match", "ahead"):
            logger.info(
                "[BUFFER] checkpoint/buffer snapshot %s the live state (%s)",
                "matches" if verdict == "match" else "is behind",
                detail,
            )
            return
        message = (
            f"Checkpoint '{path_str}' buffer snapshot is inconsistent with the live replay "
            f"buffer: {detail}. The live buffer state is authoritative; refusing to pair this "
            "checkpoint with it unless --allow-buffer-mismatch or --reset-buffer is passed "
            "explicitly."
        )
        if not allow_override:
            raise BufferCheckpointMismatchError(message)
        logger.warning(
            "[BUFFER OVERRIDE] Proceeding despite buffer/checkpoint mismatch (explicitly "
            "acknowledged): %s",
            detail,
        )

    def _cuda_rng_state(self) -> Optional[List[torch.Tensor]]:
        """Per-device CUDA RNG states when training on CUDA (audit CKP-12).

        ``None`` on CPU-only runs: the project does not fabricate RNG state it
        does not have, and bitwise-exactness claims are scoped to CPU RNG plus
        whatever CUDA state was actually captured.
        """
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return None
        try:
            return list(torch.cuda.get_rng_state_all())
        except Exception:  # pragma: no cover - defensive
            logger.debug("CUDA RNG capture failed", exc_info=True)
            return None

    def _restore_cuda_rng_state(self, saved: Any, path_str: str) -> None:
        """Restore captured CUDA RNG state when the device topology matches.

        Device-count differences are reported explicitly instead of being
        silently ignored or silently claimed as restored.
        """
        if saved is None:
            return
        if self.device.type != "cuda" or not torch.cuda.is_available():
            logger.info(
                "Checkpoint '%s' carries CUDA RNG state but this run is CPU-only; "
                "not restored (CUDA RNG exactness is not claimed for this run).",
                path_str,
            )
            return
        try:
            # ``set_rng_state_all`` requires CPU uint8 tensors, but the checkpoint
            # is loaded with ``map_location=self.device`` — so move them back.
            states = [torch.as_tensor(s, dtype=torch.uint8).cpu() for s in saved]
        except (TypeError, ValueError):
            logger.warning("Checkpoint '%s' CUDA RNG state is malformed; not restored", path_str)
            return
        present = torch.cuda.device_count()
        if len(states) != present:
            logger.warning(
                "Checkpoint '%s' captured CUDA RNG state for %d device(s) but %d are present; "
                "CUDA RNG state NOT restored (bitwise-exact CUDA continuation is not claimed "
                "across a device-count change).",
                path_str,
                len(states),
                present,
            )
            return
        try:
            torch.cuda.set_rng_state_all(states)
            logger.info("Restored CUDA RNG state for %d device(s) from '%s'", len(states), path_str)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Failed to restore CUDA RNG state from '%s': %s", path_str, e)

    def _buffer_snapshot(self) -> Optional[Dict[str, Any]]:
        """Unified checkpoint buffer snapshot (CKP-05 triple + SR-04 identity).

        ``generation`` is the CKP-05 save generation (string id consumed by
        ``_restore_buffer_state``); ``dir_generation`` is the SR-04 directory
        re-creation counter consumed by ``checkpoint_consistency``. Carrying
        both under distinct keys keeps the two contracts independent — neither
        stage can misread the other's identity field.
        """
        buf = self.replay_buffer
        snap: Optional[Dict[str, Any]] = None
        if hasattr(buf, "buffer_state"):
            try:
                snap = dict(buf.buffer_state())
            except Exception:  # pragma: no cover - defensive
                logger.debug("buffer_state() failed", exc_info=True)
        if snap is None and hasattr(buf, "write_head"):
            snap = {
                "write_head": int(getattr(buf, "write_head", 0) or 0),
                "size": int(len(buf)) if hasattr(buf, "__len__") else None,
                "total_added": int(getattr(buf, "total_added", 0) or 0),
                "capacity": int(getattr(buf, "capacity", 0) or 0),
                "generation": getattr(buf, "buffer_generation", None),
            }
        if snap is not None and hasattr(buf, "snapshot"):
            try:
                identity = dict(buf.snapshot())
            except Exception:  # pragma: no cover - defensive
                identity = {}
            for key in ("buffer_id", "schema_version"):
                if identity.get(key) is not None:
                    snap[key] = identity[key]
            if identity.get("generation") is not None:
                snap["dir_generation"] = int(identity["generation"])
        return snap

    def save_checkpoint(
        self,
        path: Optional[Union[str, Path]] = None,
        keep_last_n: int = 3,
        *,
        checkpoint_type_override: Optional[str] = None,
    ) -> str:
        """Save RL training state atomically and optionally prune older checkpoints.

        The artifact carries the run-status ledger (CKP-01), the consistent
        replay-buffer snapshot triple plus generation (CKP-05), structured
        provenance (CKP-12), and the current schema version (CKP-10). The
        destination is validated against the production-write policy (CKP-04)
        and held under a cross-process lock (SUS-02) for the whole update,
        including the ``latest_checkpoint.pt`` mirror.
        """
        ckpt_path = (
            resolve_artifact_path(path)
            if path
            else self.checkpoint_dir / f"rl_ckpt_step_{self.step_num}.pt"
        )
        arch = (
            int(getattr(self.model, "num_blocks", 12)),
            int(getattr(self.model, "num_filters", 128)),
        )
        ckpt_path = assert_safe_artifact_destination(
            ckpt_path, ticket=self.artifact_ticket, arch=arch, what="RL checkpoint"
        )
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        # The ledger is advanced, not replaced: a save during a running run
        # records "running", and a completed/failed/interrupted transition is
        # stamped by the caller before the terminal save.
        ledger = dict(self.run_metadata) if self.run_metadata else build_run_metadata(run_type="rl")
        if ledger.get("run_state") in ("created", None):
            ledger = stamp_run_state(ledger, "running", step=self.step_num)
        else:
            ledger = dict(ledger)
            ledger["last_update_at"] = time.time()
            ledger["step"] = int(self.step_num)

        # Bind dataset identity into checkpoint provenance (DI-04 / P1-5)
        buf = getattr(self, "replay_buffer", None)
        if buf is None:
            buf = getattr(self, "buffer", None)
        if buf is not None and getattr(buf, "human_data_gate", None) is not None:
            gate = buf.human_data_gate
            receipt = gate.receipt
            receipt_id = (
                f"sha256:{hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()[:16]}"
                if isinstance(receipt, dict)
                else None
            )
            dataset_info = {
                "human": {
                    "data_dir": str(gate.data_dir),
                    "role": gate.role.name if gate.role else None,
                    "certified": gate.certified,
                    "receipt_id": receipt_id,
                    "masked_fraction": gate.masked_fraction,
                    "num_samples": gate.num_samples,
                }
            }
            ledger["dataset"] = dataset_info

        # ZC-208: Ensure parent_checkpoint identity is resolved and recorded on warm start / resume
        parent_id = getattr(self, "_resume_parent_identity", None)
        if parent_id is None and isinstance(ledger, dict):
            parent_id = ledger.get("parent_checkpoint")
        if parent_id is None and getattr(self, "warm_start_path", None):
            try:
                parent_id = checkpoint_identity(self.warm_start_path, hash_file=True)
                self._resume_parent_identity = parent_id
            except Exception as e:
                logger.debug(
                    "Could not resolve checkpoint identity for warm_start_path %s: %s",
                    self.warm_start_path,
                    e,
                )

        if parent_id and isinstance(parent_id, dict):
            parent_id = dict(parent_id)
            if not parent_id.get("sha256") and parent_id.get("path"):
                try:
                    parent_id["sha256"] = compute_file_sha256(parent_id["path"])
                except Exception:
                    pass
            ledger["parent_checkpoint"] = dict(parent_id)
            if parent_id.get("sha256"):
                ledger["parent_checkpoint_sha256"] = parent_id["sha256"]
                ledger["parent_checkpoint_sha"] = parent_id["sha256"]
                if getattr(self, "warm_start_path", None):
                    ledger["warm_start_sha256"] = parent_id["sha256"]

        self.run_metadata = ledger

        provenance = dict(self.provenance) if self.provenance else {}
        if not provenance:
            provenance = build_provenance(
                run_id=ledger.get("run_id"),
                run_type=ledger.get("run_type", "rl"),
                seed=self.seed if self.seed is not None else ledger.get("seed"),
                git_commit=ledger.get("git_commit"),
                config=ledger.get("config"),
                model_arch=arch,
                param_count=int(sum(p.numel() for p in self.model.parameters())),
                dataset=ledger.get("dataset"),
                parent_checkpoint=parent_id,
                optimizer_config={
                    "type": type(self.optimizer).__name__,
                    "momentum": self.momentum,
                    "weight_decay": self.weight_decay,
                },
                scheduler_config={
                    "warmup_steps": self.warmup_steps,
                    "total_steps": self.total_steps,
                    "base_lr": self.base_lr,
                    "min_lr": self.min_lr,
                },
            )
        else:
            provenance = dict(provenance)
            if "seed" not in provenance or provenance["seed"] is None:
                provenance["seed"] = self.seed if self.seed is not None else ledger.get("seed")
            if "git_commit" not in provenance or not provenance["git_commit"]:
                provenance["git_commit"] = ledger.get("git_commit")
            provenance["model"] = {
                "num_blocks": arch[0],
                "num_filters": arch[1],
                "param_count": int(sum(p.numel() for p in self.model.parameters())),
            }
        if parent_id:
            provenance["parent_checkpoint"] = dict(parent_id)
        self.provenance = provenance

        state = {
            "checkpoint_type": checkpoint_type_override or "rl",
            "checkpoint_format": CURRENT_RL_FORMAT,
            "_optimizer_type": type(self.optimizer).__name__,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": getattr(self.scheduler, "state_dict", dict)(),
            "step": self.step_num,
            "model_version": int(
                getattr(
                    self.direct_server,
                    "model_version",
                    getattr(self.model, "model_version", self.model_version),
                )
            ),
            "num_blocks": arch[0],
            "num_filters": arch[1],
            "policy_target_temp": self.policy_target_temp,
            "entropy_bonus": self.entropy_bonus,
            "entropy_bonus_end": self.entropy_bonus_end,
            "base_lr": self.base_lr,
            "min_lr": self.min_lr,
            "momentum": self.momentum,
            "weight_decay": self.weight_decay,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "batch_size": self.batch_size,
            "push_freq": self.push_freq,
            # Unified buffer association (SR-04 identity + CKP-05 triple):
            # identity (buffer_id, schema_version, dir_generation), the
            # (write_head, size, total_added, capacity) triple and the CKP-05
            # save generation. Consumed by both resume stages; the live
            # buffer's own meta stays authoritative.
            "buffer_state": self._buffer_snapshot(),
            "buffer_size": int(len(self.replay_buffer))
            if hasattr(self.replay_buffer, "__len__")
            else None,
            "buffer_write_head": getattr(self.replay_buffer, "write_head", None),
            "last_push_step": self.last_push_step,
            "tactical_pool_size": getattr(self.replay_buffer, "tactical_pool_size", None),
            "run_metadata": dict(ledger),
            "baseline_puzzle_rate": ledger.get("baseline_puzzle_rate") if isinstance(ledger, dict) else None,
            "provenance": dict(provenance),
            "parent_checkpoint": dict(parent_id) if parent_id else None,
            "metadata": {
                "architecture": f"{arch[0]} ResBlocks x {arch[1]} Filters",
                "step": self.step_num,
                "parent_checkpoint": dict(parent_id) if parent_id else None,
                "parent_checkpoint_sha": parent_id.get("sha256") if isinstance(parent_id, dict) else None,
                "warm_start": getattr(self, "warm_start_path", None),
                "warm_start_sha256": parent_id.get("sha256") if isinstance(parent_id, dict) else None,
            },
            "rng_state": torch.get_rng_state(),
            "numpy_rng_state": _safe_numpy_rng_state(),
            "python_rng_state": random.getstate(),
            "cuda_rng_state": self._cuda_rng_state(),
            # Replay sampling state is part of run identity; without it a
            # resumed run drew a different sample stream (ZC-119).
            "replay_buffer_rng": (
                self.replay_buffer.get_rng_state()
                if getattr(self, "replay_buffer", None) is not None
                else None
            ),
        }

        # Whole update (step checkpoint + latest mirror) under one lock so two
        # trainers sharing a directory cannot interleave their writes.
        with artifact_lock(ckpt_path, timeout=0.0, owner=f"rl-trainer step {self.step_num}"):
            _atomic_torch_save(state, ckpt_path, ticket=self.artifact_ticket, arch=arch)

            # Single write, then byte-copy to latest_checkpoint.pt (candidate-selection
            # and crash-recovery paths resolve this stable name).
            latest_path = assert_safe_artifact_destination(
                ckpt_path.parent / "latest_checkpoint.pt",
                ticket=self.artifact_ticket,
                arch=arch,
                what="RL latest-checkpoint mirror",
            )
            latest_tmp = latest_path.with_name(latest_path.name + ".tmp")
            try:
                with open(ckpt_path, "rb") as fsrc, open(latest_tmp, "wb") as fdst:
                    shutil.copyfileobj(fsrc, fdst)
                    fdst.flush()
                    try:
                        os.fsync(fdst.fileno())
                    except OSError:
                        logger.debug("fsync of latest tmp failed", exc_info=True)
                os.replace(latest_tmp, latest_path)
            except OSError as e:
                logger.warning("Failed to update %s: %s", latest_path, e)
                try:
                    latest_tmp.unlink()
                except OSError:
                    logger.debug("Failed to clean tmp checkpoint file %s", latest_tmp)

            if keep_last_n >= 0:
                try:
                    from python.common.cleanup import prune_checkpoints

                    prune_checkpoints(
                        ckpt_path.parent, keep_last_n=keep_last_n, extra_keep=(ckpt_path.name,)
                    )
                except (OSError, ValueError):
                    logger.debug("RL checkpoint prune skipped", exc_info=True)

        # Record the published artifact's identity for lineage/hash reporting.
        identity = checkpoint_identity(ckpt_path, hash_file=True)
        self._last_checkpoint_identity = identity
        self.run_metadata["last_checkpoint"] = dict(identity)
        logger.info(
            "Saved RL checkpoint %s (%s, sha256=%s)",
            ckpt_path,
            describe_run_status(self.run_metadata),
            (identity.get("sha256") or "?")[:16],
        )
        return str(ckpt_path)

    def _sampling_stats_from_batch(self, batch_dict: dict[str, Any]) -> Dict[str, Any]:
        """Per-step sampling provenance (audit SR-13/SR-08).

        Counts how many sampled rows carried a producing game id (self-play
        rows) and how many distinct games they came from; human/tactical rows
        carry game id 0 (``NO_GAME_ID``) and are excluded from both the count
        and the distinct-game tally.
        """
        source = getattr(self.replay_buffer, "last_selfplay_source", None)
        stats: Dict[str, Any] = {
            "sample_source": source or "external",
            "sampled_selfplay_rows": int(getattr(self.replay_buffer, "last_selfplay_rows", 0) or 0),
            "sampled_rows_with_game_id": 0,
            "sampled_unique_games": 0,
            "staleness_fallbacks": int(
                getattr(self.replay_buffer, "staleness_fallback_count", 0) or 0
            ),
        }
        gids = batch_dict.get("game_ids")
        if gids is None:
            return stats
        try:
            g = gids.detach().to("cpu").to(torch.long)
            positive = g[g > 0]
            stats["sampled_rows_with_game_id"] = int(positive.numel())
            stats["sampled_unique_games"] = int(torch.unique(positive).numel())
        except (AttributeError, RuntimeError, TypeError):
            logger.debug("sampling stats unavailable for this batch", exc_info=True)
        # Audit RL-10: report value-supervision coverage honestly. Human rows
        # are consumed as POLICY-only supervision when their outcome is the
        # 255 sentinel (masked out of the WDL loss by ignore_index=255); the
        # batch's masked-row count is surfaced so the human mix cannot be
        # mistaken for value supervision.
        outcomes = batch_dict.get("outcomes")
        if outcomes is not None:
            try:
                o = outcomes.detach().to("cpu")
                if not o.is_floating_point() or (o.ndim == 1):
                    stats["n_value_masked_rows"] = int((o.long() == 255).sum().item())
                else:
                    # (N, 3) probability targets carry no sentinel semantics.
                    stats["n_value_masked_rows"] = 0
            except (AttributeError, RuntimeError, TypeError):
                logger.debug("value-mask accounting unavailable for this batch", exc_info=True)
        return stats

    def train_step(self, batch_dict: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Run one training step on a sampled batch and return metrics."""
        self.model.train()
        # Prefer an explicit batch dict when provided; otherwise sample from the replay buffer.
        if batch_dict is None:
            # sample_batch_tensors returns (batch_dict, human_mix).
            batch_dict, _ = self.replay_buffer.sample_batch_tensors(
                batch_size=self.batch_size,
                step=self.step_num,
                device=self.device,
            )
            # Audit RL-35: report the actual human/tactical mix so telemetry
            # cannot log a phantom 0.000. The buffer records what it actually
            # assembled for the most recent sample.
            self._last_sample_mixes = {
                "actual_human_mix": float(
                    getattr(self.replay_buffer, "last_human_mix", 0.0) or 0.0
                ),
                "actual_tactical_mix": float(
                    getattr(self.replay_buffer, "last_tactical_mix", 0.0) or 0.0
                ),
            }
        else:
            self._last_sample_mixes = {}
        self._last_sampling_stats = self._sampling_stats_from_batch(batch_dict)

        if self.train_stream is not None:
            caller_stream = (
                torch.cuda.current_stream(self.device)
                if self.device.type == "cuda"
                else None
            )
            with torch.cuda.stream(self.train_stream):
                if caller_stream is not None:
                    self.train_stream.wait_stream(caller_stream)
                return self._train_step_impl(batch_dict)
        return self._train_step_impl(batch_dict)

    def _current_entropy_bonus(self, step: int) -> float:
        """Return the entropy bonus at ``step`` (cosine-annealed if ``entropy_bonus_end`` is set)."""
        if self.entropy_bonus_end is None:
            return self.entropy_bonus
        sched_total = getattr(getattr(self, "scheduler", None), "total_steps", None)
        total = max(1, int(sched_total if sched_total is not None else self.total_steps))
        progress = min(1.0, max(0.0, float(step) / float(total)))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.entropy_bonus_end + (self.entropy_bonus - self.entropy_bonus_end) * cosine_decay

    def _skipped_step_metrics(
        self,
        policy_loss: torch.Tensor,
        wdl_loss: torch.Tensor,
        lr: float,
        full_mask: torch.Tensor,
        is_full: torch.Tensor,
        reason: str,
    ) -> dict[str, Any]:
        """Metrics for a step whose optimizer update was skipped (audit RL-04).

        The reported ``step`` is the counter of the last successful update — a
        skipped batch is not optimizer progress and must not advance it.
        """
        n_full_int = int(full_mask.sum().item())
        return {
            "step": self.step_num,
            "policy_loss": float(policy_loss.item()),
            "wdl_loss": float(wdl_loss.item()),
            "total_loss": float("nan"),
            "lr": float(lr),
            "policy_entropy": float("nan"),
            "target_entropy": float("nan"),
            "n_full": n_full_int,
            "n_total": int(is_full.numel()),
            "full_search_fraction": float(n_full_int) / max(1, int(is_full.shape[0])),
            "skipped_batch": True,
            "skip_reason": reason,
            "skipped_step_count": self.skipped_step_count,
            "consecutive_failures": self.consecutive_failures,
            **self._last_sample_mixes,
            **self._last_sampling_stats,
        }

    def _train_step_impl(self, batch_dict: dict[str, Any]) -> dict[str, Any]:
        if self.device.type == "cuda":
            planes = batch_dict["planes"].to(
                self.device, memory_format=torch.channels_last, non_blocking=True
            )
        else:
            planes = batch_dict["planes"].to(self.device, non_blocking=True)
        visits = batch_dict["visits"].to(self.device, non_blocking=True)
        outcomes = batch_dict["outcomes"].to(self.device, non_blocking=True)
        is_full = batch_dict["is_full_search"].to(self.device, non_blocking=True)

        # LR is a pure function of the 1-based step being executed (step_num + 1);
        # the explicit-step call also keeps the shared counter in sync so scheduler
        # state stays consistent across save/resume.
        step_for_lr = self.step_num + 1
        self.scheduler.step(step_for_lr)
        lr = self.scheduler.get_lr(step_for_lr)
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

        self.optimizer.zero_grad(set_to_none=True)

        # bf16 autocast covers the forward pass only (matching the inference server
        # and the verified pre-regression configuration); losses are computed in fp32.
        with torch.autocast(
            device_type=self.device_type, dtype=torch.bfloat16, enabled=self.use_bfloat16
        ):
            # Adoption ADP-13: the net already ships a moves-left head; ask for
            # the auxiliary output only when the MLH term is actually enabled.
            moves_left_pred: Optional[torch.Tensor] = None
            if float(getattr(self, "mlh_weight", 0.0)) > 0.0 and hasattr(
                self.model, "forward_with_aux"
            ):
                policy_logits, wdl_logits, moves_left_pred = self.model.forward_with_aux(planes)
            else:
                policy_logits, wdl_logits = self.model(planes)

        # Policy cross-entropy over full-search positions only, with visit-count
        # temperature sharpening. A batch without full-search rows must yield a
        # zero (not NaN) policy loss so the optimizer step is not skipped.
        full_mask = is_full
        entropy_reg: torch.Tensor
        if full_mask.any():
            full_p_logits = policy_logits[full_mask].float()
            full_visits = visits[full_mask].float()

            with torch.no_grad():
                p_target_norm = full_visits / full_visits.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                target_entropy_t = (
                    -(p_target_norm * (p_target_norm + 1e-12).log()).sum(dim=-1).mean()
                )

            # Adoption ADP-10: exact built-in masks renormalise the softmax over
            # legal actions; visits-derived masks keep the legacy normalisation.
            _lm_loss = _legal_move_mask(full_visits)
            _batch_lm = batch_dict.get("legal_mask")
            if _batch_lm is not None and _batch_lm.shape[0] == full_mask.shape[0]:
                _lm_loss = _batch_lm.to(self.device, non_blocking=True)[full_mask].bool()
            _exact_loss = batch_dict.get("legal_mask_exact")
            if _exact_loss is not None:
                _exact_loss = _exact_loss.to(self.device, non_blocking=True)
                if _exact_loss.shape[0] == full_mask.shape[0]:
                    _exact_loss = _exact_loss[full_mask]
                _exact_loss = _exact_loss.bool()
            log_probs = exact_masked_log_softmax(full_p_logits, _lm_loss, _exact_loss)
            if self.policy_target_temp != 1.0:
                tau = self.policy_target_temp
                sharpened = full_visits.clamp_min(0) ** (1.0 / tau)
                target = sharpened / sharpened.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            else:
                # temp=1.0 keeps the historical raw-visit target (no normalization) per RL-29.
                target = full_visits

            if getattr(self, "normalize_policy_by_batch", False):
                batch_size = max(1, int(is_full.shape[0]))
                policy_loss = -(target * log_probs).sum() / batch_size
            else:
                policy_loss = -(target * log_probs).sum(dim=-1).mean()

            # Entropy regularizer over LEGAL moves (ZC-020).
            # If batch carries an explicit legal_mask, use it; otherwise derive from visits.
            if "legal_mask" in batch_dict and batch_dict["legal_mask"] is not None:
                lm = batch_dict["legal_mask"]
                if lm.device != self.device:
                    lm = lm.to(self.device, non_blocking=True)
                if lm.shape[0] == full_mask.shape[0]:
                    legal_mask = lm[full_mask].bool()
                else:
                    legal_mask = _legal_move_mask(full_visits)
            else:
                legal_mask = _legal_move_mask(full_visits)
            entropy_reg = _masked_policy_entropy(full_p_logits, legal_mask)
            if getattr(self, "normalize_policy_by_batch", False):
                # policy_loss divides by the FULL batch size, so the entropy
                # bonus must carry the same denominator. Left normalized by
                # n_full, entropy_reg was effectively scaled by B/n_full (up to
                # 4x when only a quarter of the batch was full-search) (ZC-064).
                entropy_reg = entropy_reg * (
                    int(full_mask.sum().item()) / max(1, int(is_full.shape[0]))
                )
        else:
            policy_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
            target_entropy_t = torch.tensor(0.0, device=self.device)
            entropy_reg = torch.tensor(0.0, device=self.device)

        # WDL cross-entropy over every sampled position. Handles both class
        # probability targets (N, 3) and class index targets (N,) or (N, 1);
        # ignore_index=255 guards OUTCOME_UNAVAILABLE rows in tactical/human data.
        has_value_targets = False
        if outcomes.is_floating_point() and outcomes.ndim >= 2 and outcomes.shape[-1] == 3:
            wdl_loss = F.cross_entropy(wdl_logits.float(), outcomes)
            has_value_targets = bool((outcomes.sum(dim=-1) > 0).any())
        else:
            outcomes_idx = outcomes.long()
            if outcomes_idx.ndim > 1 and outcomes_idx.shape[-1] == 1:
                outcomes_idx = outcomes_idx.squeeze(-1)
            # Safety gate (DI-06): RL WDL loss expects 3-class mover-relative targets or 255
            invalid_outcomes = (outcomes_idx != 255) & ((outcomes_idx < 0) | (outcomes_idx > 2))
            if invalid_outcomes.any():
                bad_vals = torch.unique(outcomes_idx[invalid_outcomes]).tolist()
                raise ValueError(
                    f"Outcomes contain invalid classes for 3-class WDL head: {bad_vals}. "
                    "Syzygy 5-class outcomes must be remapped to 3-class via remap_syzygy_outcomes."
                )
            if (outcomes_idx != 255).any():
                wdl_loss = F.cross_entropy(wdl_logits.float(), outcomes_idx, ignore_index=255)
                has_value_targets = True
            else:
                wdl_loss = torch.tensor(0.0, device=self.device, requires_grad=True)

        if not bool(full_mask.any()) and not has_value_targets:
            # Skip optimizer.step() on batches with zero policy and zero value
            # targets so weight decay does not shrink weights on empty signal (ZC-207).
            logger.warning("RL trainer batch has zero policy and zero value targets; skipping step")
            self.optimizer.zero_grad(set_to_none=True)
            self.skipped_step_count += 1
            return {
                "step": self.step_num,
                "loss": 0.0,
                "policy_loss": 0.0,
                "wdl_loss": 0.0,
                "entropy": 0.0,
                "target_entropy": 0.0,
                "entropy_bonus": self._current_entropy_bonus(step_for_lr),
                "lr": self.optimizer.param_groups[0]["lr"],
                "grad_norm": 0.0,
                "skipped_batch": True,
                "skip_reason": "empty targets",
                "skipped_empty_targets": True,
            }

        current_entropy_bonus = self._current_entropy_bonus(step_for_lr)
        total_loss = policy_loss + 0.5 * wdl_loss - current_entropy_bonus * entropy_reg
        _mlh_weight = float(getattr(self, "mlh_weight", 0.0))
        if moves_left_pred is not None and _mlh_weight > 0.0 and "plies_left" in batch_dict:
            _mlh = moves_left_loss(
                moves_left_pred,
                batch_dict["plies_left"].to(self.device),
                float(getattr(self, "mlh_max_effect", 0.0345)),
            )
            if _mlh is not None:
                total_loss = total_loss + _mlh_weight * _mlh

        # Guard against NaNs/Infs so a bad batch cannot corrupt the live model.
        if not torch.isfinite(total_loss):
            # Audit RL-04: a skipped batch is NOT optimizer progress. The RL
            # step counter counts successful optimizer updates only, so a
            # non-finite loss leaves step_num — and with it the schedule
            # position — untouched and is counted separately.
            logger.warning("RL trainer produced non-finite loss; skipping optimizer step")
            self.optimizer.zero_grad(set_to_none=True)
            self.skipped_step_count += 1
            # ZC-202: Preserve and increment failure counter across non-finite skips
            self.consecutive_failures += 1
            return self._skipped_step_metrics(
                policy_loss, wdl_loss, lr, full_mask, is_full, reason="non-finite loss"
            )

        total_loss.backward()
        # Audit RL-23: a finite loss can still produce non-finite gradients.
        # clip_grad_norm_'s returned total norm is the cheapest whole-model
        # finiteness signal and is checked before the optimizer step.
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            logger.warning(
                "RL trainer produced non-finite gradients (total norm %s); skipping optimizer step",
                float(grad_norm),
            )
            self.optimizer.zero_grad(set_to_none=True)
            self.skipped_step_count += 1
            # ZC-202: Preserve and increment failure counter across non-finite skips
            self.consecutive_failures += 1
            return self._skipped_step_metrics(
                policy_loss, wdl_loss, lr, full_mask, is_full, reason="non-finite gradients"
            )
        # ZC-065: never apply a second optimizer step while the previous weights
        # are still unpublished. A failed push leaves ``_weight_push_pending``
        # set; retry it BEFORE stepping, and abort this step (dropping the fresh
        # gradients) if it still fails. The run then fails loudly instead of
        # training ahead on weights the inference server never adopted.
        if getattr(self, "_weight_push_pending", False):
            try:
                self.push_weights()
            except Exception:
                self.optimizer.zero_grad(set_to_none=True)
                raise
        self.optimizer.step()
        # ZC-202: Reset consecutive failure counter on successful step
        self.consecutive_failures = 0

        # Reported entropy is a logging metric: the masked legal-move entropy when
        # full-search rows exist, otherwise the unmasked value (no legal-move signal).
        with torch.no_grad():
            if full_mask.any():
                entropy_metric_t = entropy_reg.detach()
            else:
                probs = F.softmax(policy_logits.float(), dim=-1)
                entropy_metric_t = -(probs * torch.log(probs + 1e-12)).sum(dim=-1).mean()

        # Single host-device sync for all scalar metrics.
        metrics_t = torch.stack(
            [
                total_loss.detach(),
                policy_loss.detach(),
                wdl_loss.detach(),
                entropy_metric_t.detach(),
                target_entropy_t.detach(),
                full_mask.sum().detach().float(),
            ]
        ).cpu()
        n_total = int(is_full.numel())

        self.step_num += 1

        # Weight push to the inference server every N steps or retry pending push (ZC-084).
        # Audit RL-22: ``last_push_step`` is advanced by push_weights itself on SUCCESS
        # only, so a failed push can no longer be recorded as done by a
        # failure-cleanup checkpoint.
        if (self.push_freq > 0 and self.step_num % self.push_freq == 0) or self._weight_push_pending:
            self.push_weights()

        # Periodic checkpoint (default every 30 minutes).
        now = time.time()
        if now - self.last_checkpoint_time >= self.checkpoint_interval_sec:
            self.save_checkpoint()
            if hasattr(self.replay_buffer, "flush_to_disk"):
                self.replay_buffer.flush_to_disk()
            self.last_checkpoint_time = now

        m = metrics_t.tolist()
        # Sampling provenance for this step (audit SR-13/SR-08): how many
        # self-play rows carried a producing game id, and how many distinct
        # games they came from. Human/tactical rows carry game id 0 and are
        # excluded from the distinct-game count. Cheap (one small unique()).
        sampled = self._last_sampling_stats
        n_full_int = int(m[5])
        return {
            "step": self.step_num,
            "policy_loss": float(m[1]),
            "wdl_loss": float(m[2]),
            "total_loss": float(m[0]),
            "lr": float(lr),
            "grad_norm": float(grad_norm),
            "policy_entropy": float(m[3]),
            "target_entropy": float(m[4]),
            "n_full": n_full_int,
            "n_total": n_total,
            "full_search_fraction": float(n_full_int) / max(1, int(is_full.shape[0])),
            "skipped_batch": False,
            "consecutive_failures": self.consecutive_failures,
            **self._last_sample_mixes,
            **sampled,
        }

    def push_weights(self) -> Any:
        """Push current model weights to the inference server and disk sync path.

        Returns the CUDA event recorded on the training stream (so callers and the
        server can order the weight swap behind in-flight training kernels), or None
        on CPU / when no dedicated training stream exists.

        The server's weight-loading contract is to return the new model version on
        a successful swap and the *unchanged* version on failure. A push whose
        version does not advance is therefore a failed push, not a success.

        Raises:
            WeightPushError: when the connected inference server fails to adopt
                the new weights or exposes no weight-loading API. The trainer's
                ``model_version`` mirrors the server and advances only after a
                successful push, so versions and served weights never diverge.
            ArtifactPathError: when the disk sync destination is refused by the
                artifact guard (configuration/authorization error).
            Exception: when the disk sync write itself fails (audit S2-04) —
                the failure is counted and propagated, never swallowed, so
                ``last_push_step`` records successful pushes only.
        """
        num_blocks = getattr(self.model, "num_blocks", 12)
        num_filters = getattr(self.model, "num_filters", 128)

        # Record synchronization event on the training stream.
        sync_event = None
        if self.train_stream is not None:
            sync_event = self.train_stream.record_event()

        # Direct in-memory synchronization if an inference server is connected.
        if self.direct_server is not None:
            state = {k: v.detach() for k, v in self.model.state_dict().items()}
            prev_version = int(getattr(self.direct_server, "model_version", 0) or 0)
            try:
                if hasattr(self.direct_server, "load_state_dict_weights"):
                    new_version = self.direct_server.load_state_dict_weights(
                        state, sync_event=sync_event
                    )
                elif hasattr(self.direct_server, "load_checkpoint"):
                    new_version = self.direct_server.load_checkpoint(
                        str(self.sync_weights_path), sync_event=sync_event
                    )
                else:
                    raise WeightPushError(
                        "direct server exposes no weight-loading API "
                        "(expected load_state_dict_weights or load_checkpoint)"
                    )
            except WeightPushError:
                self.push_failure_count += 1
                self._weight_push_pending = True
                raise
            except Exception as e:
                self.push_failure_count += 1
                self._weight_push_pending = True
                logger.error(
                    "RL weight push failed at step %d (%d failures so far): %s",
                    self.step_num,
                    self.push_failure_count,
                    e,
                    exc_info=True,
                )
                raise WeightPushError(
                    f"inference server rejected weight push at step {self.step_num}: {e}"
                ) from e

            try:
                new_version = int(new_version)
            except (TypeError, ValueError):
                new_version = prev_version
            if new_version <= prev_version:
                self.push_failure_count += 1
                self._weight_push_pending = True
                raise WeightPushError(
                    f"inference server did not adopt new weights "
                    f"(model_version {prev_version} -> {new_version}) at step {self.step_num}"
                )
            self.push_success_count += 1
            self.model_version = new_version
            logger.info(
                "Pushed weights to inference server: model_version %d -> %d "
                "(step %d, pushes ok=%d failed=%d)",
                prev_version,
                new_version,
                self.step_num,
                self.push_success_count,
                self.push_failure_count,
            )

        if self.sync_weights_path is not None:
            payload = {
                "model": self.model.state_dict(),
                "model_version": self.model_version,
                "step": self.step_num,
                "num_blocks": num_blocks,
                "num_filters": num_filters,
            }
            try:
                from python.common.artifacts import (
                    ArtifactPathError,
                    assert_safe_artifact_destination,
                )

                # The sync artifact is a protected production name: validate the
                # destination and the architecture BEFORE writing, so a
                # test-scale model can never replace the production
                # live_weights.pt (finding CKP-04). Guard refusals fail closed.
                assert_safe_artifact_destination(
                    self.sync_weights_path,
                    ticket=self.artifact_ticket,
                    arch=(int(num_blocks), int(num_filters)),
                    what="live weight-sync artifact",
                )
                _atomic_torch_save(
                    payload,
                    self.sync_weights_path,
                    ticket=self.artifact_ticket,
                    arch=(int(num_blocks), int(num_filters)),
                )
            except ArtifactPathError as e:
                # A refused destination is a configuration/authorization error,
                # not a retryable push failure: it propagates with its own type
                # (and is *never* swallowed like a transient disk error would be).
                self.push_failure_count += 1
                self._weight_push_pending = True
                logger.error("RL weight sync refused for %s: %s", self.sync_weights_path, e)
                raise
            except Exception as e:
                # Audit S2-04 (RL-22 residual): a failed disk-only sync is a
                # failed push. Count and re-raise like every other failure
                # path above, so a server-less run can neither swallow the
                # error nor record last_push_step for a sync that never
                # happened. The orchestrator's train_step guard (F-16) owns
                # the retry/abort policy.
                self.push_failure_count += 1
                self._weight_push_pending = True
                logger.error(
                    "RL weight sync write to %s failed: %s",
                    self.sync_weights_path,
                    e,
                    exc_info=True,
                )
                raise

        # Audit RL-22: record the push only after the whole push pipeline
        # succeeded (server version advanced and/or the disk sync artifact was
        # written). Any failure above raises or is counted before this line,
        # so failure-cleanup checkpoints can no longer carry a last_push_step
        # for a push that never happened.
        self.last_push_step = self.step_num
        self._weight_push_pending = False
        return sync_event


def _validate_checkpoint_optimizer_compatibility(
    ckpt: dict[str, Any],
    path_str: str,
    warm_start: bool = False,
) -> None:
    """Validate that a loaded checkpoint's optimizer state is compatible with the RL SGD optimizer.

    This is the fix for the Phase 4 `KeyError: 'momentum'` incident: a fine-tune checkpoint
    whose optimizer state is AdamW (or otherwise incompatible) must be rejected for full RL
    resume, or accepted only as a weights-only warm start. Checkpoints explicitly tagged as
    something other than "rl" (e.g. finetune, rnd) are rejected on every path: their
    provenance is not an RL training checkpoint even when their optimizer shape looks
    SGD-compatible.
    """
    ckpt_type = ckpt.get("checkpoint_type")
    if ckpt_type is not None and ckpt_type != "rl":
        if ckpt_type == "finetune":
            raise RuntimeError(
                f"Checkpoint '{path_str}' is a fine-tune checkpoint (checkpoint_type='finetune') "
                "and is not an RL training checkpoint. Use an RL checkpoint for resume."
            )
        if ckpt_type == "supervised":
            raise RuntimeError(
                f"Checkpoint '{path_str}' is a supervised training checkpoint "
                "(checkpoint_type='supervised'). Per project policy, explicitly typed foreign "
                "artifacts are refused on every path here: RL warm starts run through the "
                "registry designation gate (validate_warm_start) and the inference server, and "
                "the weight payload is transferred as a weights-only container. Export the "
                "weights (or use the designated baseline path) instead of loading this file "
                "directly."
            )
        raise RuntimeError(
            f"Checkpoint '{path_str}' has checkpoint_type={ckpt_type!r} and is "
            "not an RL training checkpoint."
        )

    optimizer_state = ckpt.get("optimizer")
    if optimizer_state is None:
        return

    param_groups = optimizer_state.get("param_groups")
    if not isinstance(param_groups, list) or not param_groups:
        raise RuntimeError(
            f"Checkpoint '{path_str}' has empty or malformed optimizer state; "
            "it cannot be resumed as an RL training checkpoint."
        )

    group_keys = set(param_groups[0].keys())
    has_momentum = "momentum" in group_keys

    if warm_start:
        # Weights-only warm start: do not restore optimizer state regardless.
        if has_momentum:
            logger.info(
                "Checkpoint '%s' contains optimizer state; ignoring it for weights-only warm start.",
                path_str,
            )
        return

    # Full-resume path: reject optimizer states that are not SGD-compatible.
    if not has_momentum:
        ckpt_type = ckpt.get("checkpoint_type")
        if ckpt_type == "finetune":
            raise RuntimeError(
                f"Checkpoint '{path_str}' is a fine-tune checkpoint (checkpoint_type='finetune') "
                "and is not an RL training checkpoint. Use a weights-only warm start or an RL checkpoint."
            )
        raise RuntimeError(
            f"Checkpoint '{path_str}' optimizer state is not an RL training checkpoint "
            "(missing SGD 'momentum' key in optimizer param_groups). "
            "It likely came from a different trainer (e.g. supervised AdamW) and must not be resumed here."
        )

    momentum = param_groups[0].get("momentum")
    if not isinstance(momentum, (int, float)) or momentum <= 0.0:
        raise RuntimeError(
            f"Checkpoint '{path_str}' optimizer 'momentum' is missing or non-positive "
            f"(got {momentum!r}); expected SGD momentum > 0 for RL training."
        )
