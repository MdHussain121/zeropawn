"""Multi-head Residual Network for ZeroPawn.

Contract Specifications:
- Input: 8x8x32 planes from side-to-move's perspective (T=2 history)
- Network: conv stem + 12 SE-residual blocks, 128 filters
- Policy head: 4672 outputs (8x8x73 AlphaZero encoding via conv73 or linear head)
- Value head: 3 outputs (WDL: Win, Draw, Loss softmax), 256-dim hidden layer
- Auxiliary head: moves-left scalar prediction
- Autocast: bfloat16 compatible, channels-last memory format
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from python.constants import NUM_ACTIONS, NUM_PLANES


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.mean(dim=(2, 3))
        scale = torch.sigmoid(self.fc2(F.relu(self.fc1(squeeze), inplace=True)))
        return x * scale.unsqueeze(-1).unsqueeze(-1)


class ResBlock(nn.Module):
    """Basic 2-convolution residual block with Batch Normalization and optional SE."""

    def __init__(self, channels: int = 128, se_reduction: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se: SEBlock | None = (
            SEBlock(channels, reduction=se_reduction) if se_reduction > 0 else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        if self.se is not None:
            out = self.se(out)
        out = F.relu(out + res, inplace=True)
        return out


class ChessNet(nn.Module):
    """Multi-head SE-ResNet matching the ZeroPawn architecture specification."""

    def __init__(
        self,
        in_channels: int = NUM_PLANES,
        num_filters: int = 128,
        num_blocks: int = 12,
        num_actions: int = NUM_ACTIONS,
        se_reduction: int = 8,
        policy_head_type: str = "conv73",
        value_hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        if policy_head_type not in ("conv73", "linear"):
            raise ValueError(
                f"Unsupported policy_head_type: {policy_head_type!r}. Expected 'conv73' or 'linear'."
            )
        self.num_actions = num_actions
        self.num_filters = num_filters
        self.num_blocks = num_blocks
        self.in_channels = in_channels
        self.se_reduction = se_reduction
        self.policy_head_type = policy_head_type
        self.value_hidden_dim = value_hidden_dim
        self._predict_lock = threading.RLock()

        # 1. Conv Stem
        self.stem_conv = nn.Conv2d(in_channels, num_filters, kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(num_filters)

        # 2. Residual Backbone
        self.blocks = nn.ModuleList(
            [ResBlock(num_filters, se_reduction=se_reduction) for _ in range(num_blocks)]
        )

        # 3. Policy Head (conv73 8x8x73 spatial head or legacy linear head)
        if policy_head_type == "conv73":
            self.policy_conv1 = nn.Conv2d(
                num_filters, num_filters, kernel_size=3, padding=1, bias=False
            )
            self.policy_bn1 = nn.BatchNorm2d(num_filters)
            self.policy_conv2 = nn.Conv2d(num_filters, 73, kernel_size=1, bias=True)
        else:
            self.policy_conv = nn.Conv2d(num_filters, 16, kernel_size=1, bias=False)
            self.policy_bn = nn.BatchNorm2d(16)
            self.policy_fc = nn.Linear(16 * 8 * 8, num_actions)

        # 4. IMP-5 Value Head (WDL: 3 outputs for Win, Draw, Loss)
        self.value_conv = nn.Conv2d(num_filters, 32, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_fc1 = nn.Linear(32 * 8 * 8, value_hidden_dim)
        self.value_fc2 = nn.Linear(value_hidden_dim, 3)

        # 5. Moves-Left Auxiliary Head
        self.moves_left_conv = nn.Conv2d(num_filters, 8, kernel_size=1, bias=False)
        self.moves_left_bn = nn.BatchNorm2d(8)
        self.moves_left_fc1 = nn.Linear(8 * 8 * 8, 128)
        self.moves_left_fc2 = nn.Linear(128, 1)

    def __getstate__(self) -> dict[str, Any]:
        """Exclude unpicklable _predict_lock during pickle / copy.deepcopy."""
        state = self.__dict__.copy()
        state.pop("_predict_lock", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state and re-create a fresh _predict_lock after unpickling / deepcopy."""
        self.__dict__.update(state)
        self._predict_lock = threading.RLock()

    def _forward_impl(
        self,
        x: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
        include_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        # Conv stem
        out = F.relu(self.stem_bn(self.stem_conv(x)), inplace=True)

        # ResNet body
        for block in self.blocks:
            out = block(out)

        # Policy head
        if self.policy_head_type == "conv73":
            p = F.relu(self.policy_bn1(self.policy_conv1(out)), inplace=True)
            p = self.policy_conv2(p)
            policy_logits = p.permute(0, 2, 3, 1).contiguous().reshape(x.size(0), -1)
        else:
            p = F.relu(self.policy_bn(self.policy_conv(out)), inplace=True)
            p = p.flatten(1)
            policy_logits = self.policy_fc(p)

        if legal_mask is not None:
            # Mask illegal moves with large negative value before softmax
            if legal_mask.dtype is not torch.bool:
                raise ValueError(f"legal_mask must have dtype torch.bool, got {legal_mask.dtype}")
            if legal_mask.shape != policy_logits.shape:
                raise ValueError(
                    f"legal_mask shape {tuple(legal_mask.shape)} must match "
                    f"policy_logits shape {tuple(policy_logits.shape)}"
                )
            fill_val = -1e4 if policy_logits.dtype in (torch.bfloat16, torch.float16) else -1e9
            policy_logits = policy_logits.masked_fill(~legal_mask, fill_val)

        # Value head (WDL)
        v = F.relu(self.value_bn(self.value_conv(out)), inplace=True)
        v = v.flatten(1)
        v = F.relu(self.value_fc1(v), inplace=True)
        wdl_logits = self.value_fc2(v)

        moves_left: torch.Tensor | None = None
        if include_aux:
            ml = F.relu(self.moves_left_bn(self.moves_left_conv(out)), inplace=True)
            ml = ml.flatten(1)
            ml = F.relu(self.moves_left_fc1(ml), inplace=True)
            moves_left = self.moves_left_fc2(ml)

        return policy_logits, wdl_logits, moves_left

    def forward(
        self,
        x: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning policy and WDL value logits.

        Args:
            x: Input tensor of shape (B, in_channels, 8, 8)
            legal_mask: Optional boolean tensor of shape (B, 4672) where True = legal.

        Returns:
            policy_logits: (B, 4672)
            wdl_logits: (B, 3)
        """
        policy_logits, wdl_logits, _ = self._forward_impl(
            x, legal_mask=legal_mask, include_aux=False
        )
        return policy_logits, wdl_logits

    def forward_with_aux(
        self,
        x: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning policy, WDL value logits, and moves-left prediction.

        Args:
            x: Input tensor of shape (B, in_channels, 8, 8)
            legal_mask: Optional boolean tensor of shape (B, 4672) where True = legal.

        Returns:
            policy_logits: (B, 4672)
            wdl_logits: (B, 3)
            moves_left: (B, 1)
        """
        policy_logits, wdl_logits, moves_left = self._forward_impl(
            x, legal_mask=legal_mask, include_aux=True
        )
        assert moves_left is not None
        return policy_logits, wdl_logits, moves_left

    def get_arch_config(self) -> dict[str, Any]:
        """Return architecture configuration metadata for checkpoint serialization."""
        return {
            "in_channels": self.in_channels,
            "num_filters": self.num_filters,
            "num_blocks": self.num_blocks,
            "num_actions": self.num_actions,
            "se_reduction": self.se_reduction,
            "policy_head_type": self.policy_head_type,
            "value_hidden_dim": self.value_hidden_dim,
        }

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @staticmethod
    def wdl_logits_to_value(wdl_logits: torch.Tensor) -> torch.Tensor:
        """Canonical WDL logits -> scalar value: ``P(win) - P(loss)``.

        WDL class order is ``[win, draw, loss]`` relative to the side to move,
        so the result is a side-to-move-relative value in [-1, 1].  This is
        the single softmax of the consumption chain — callers must not apply
        another one.  All production consumers (UCI, match, puzzles, CLI,
        self-play aggregator) compute this same quantity from probabilities.

        Upcasts to float32 before computing softmax and value to prevent bfloat16/float16
        quantization jitter (ZC-174).
        """
        probs = F.softmax(wdl_logits.float(), dim=-1)
        return probs[..., 0] - probs[..., 2]

    def predict_value(self, x: torch.Tensor) -> torch.Tensor:
        """Compute scalar search value = P(win) - P(loss) from WDL logits.

        Preserves model training state and executes under torch.no_grad()
        in eval mode so BatchNorm running statistics are not corrupted
        by evaluation passes.
        """
        with self._predict_lock:
            was_training = self.training
            try:
                if was_training:
                    self.eval()
                with torch.no_grad():
                    _, wdl_logits = self.forward(x)
                    return self.wdl_logits_to_value(wdl_logits)
            finally:
                if was_training:
                    self.train()

    def load_state_dict_weights(
        self,
        state_dict: dict[str, Any],
        strict: bool = True,
    ) -> None:
        """Load weights into this model with explicit architecture validation.

        Args:
            state_dict: A state dictionary or checkpoint mapping containing
                model parameters and optional architecture metadata.
            strict: Whether to strictly enforce key matching in PyTorch.
        """
        load_state_dict_weights(self, state_dict, strict=strict)


def log_softmax_fp32(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Execute log_softmax in float32 to prevent underflow in autocast bfloat16/float16 (ZC-176)."""
    return F.log_softmax(logits.float(), dim=dim)


def _validate_arch(
    checkpoint: dict[str, Any],
    model: ChessNet | nn.Module,
    num_blocks: int,
    num_filters: int,
    path: str | Path = "",
    in_channels: int | None = None,
) -> None:
    """Validate checkpoint architecture against target model specifications (ZC-175)."""
    expected_in_channels = in_channels if in_channels is not None else getattr(model, "in_channels", None)
    ckpt_in_channels = checkpoint.get("in_channels", checkpoint.get("arch_in_channels"))
    if ckpt_in_channels is not None and expected_in_channels is not None:
        if int(ckpt_in_channels) != int(expected_in_channels):
            raise ValueError(
                f"Architecture mismatch loading '{path}': checkpoint in_channels={ckpt_in_channels} "
                f"!= expected in_channels={expected_in_channels}."
            )
    ckpt_blocks = checkpoint.get("arch_blocks", checkpoint.get("num_blocks"))
    if ckpt_blocks is not None and int(ckpt_blocks) != int(num_blocks):
        raise ValueError(
            f"Architecture mismatch loading '{path}': checkpoint num_blocks={ckpt_blocks} "
            f"!= requested num_blocks={num_blocks}."
        )
    ckpt_filters = checkpoint.get("arch_filters", checkpoint.get("num_filters"))
    if ckpt_filters is not None and int(ckpt_filters) != int(num_filters):
        raise ValueError(
            f"Architecture mismatch loading '{path}': checkpoint num_filters={ckpt_filters} "
            f"!= requested num_filters={num_filters}."
        )
    weights = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    if isinstance(weights, dict):
        stem_w = weights.get("stem_conv.weight")
        if stem_w is not None and hasattr(stem_w, "shape") and len(stem_w.shape) == 4:
            if expected_in_channels is not None and int(stem_w.shape[1]) != int(expected_in_channels):
                raise ValueError(
                    f"Architecture mismatch loading '{path}': checkpoint stem_conv has "
                    f"{stem_w.shape[1]} input channels != expected {expected_in_channels}."
                )
            if int(stem_w.shape[0]) != int(num_filters):
                raise ValueError(
                    f"Architecture mismatch loading '{path}': checkpoint stem_conv has "
                    f"{stem_w.shape[0]} filters != expected {num_filters}."
                )

    expected_se = getattr(model, "se_reduction", None)
    ckpt_se = checkpoint.get("se_reduction", checkpoint.get("arch_se_reduction"))
    if ckpt_se is not None and expected_se is not None and int(ckpt_se) != int(expected_se):
        raise ValueError(
            f"Architecture mismatch loading '{path}': checkpoint se_reduction={ckpt_se} "
            f"!= expected se_reduction={expected_se}."
        )

    expected_policy = getattr(model, "policy_head_type", None)
    ckpt_policy = checkpoint.get("policy_head_type", checkpoint.get("arch_policy_head_type"))
    if ckpt_policy is not None and expected_policy is not None and str(ckpt_policy) != str(expected_policy):
        raise ValueError(
            f"Architecture mismatch loading '{path}': checkpoint policy_head_type={ckpt_policy!r} "
            f"!= expected policy_head_type={expected_policy!r}."
        )

    expected_val_dim = getattr(model, "value_hidden_dim", None)
    ckpt_val_dim = checkpoint.get("value_hidden_dim", checkpoint.get("arch_value_hidden_dim"))
    if ckpt_val_dim is not None and expected_val_dim is not None and int(ckpt_val_dim) != int(expected_val_dim):
        raise ValueError(
            f"Architecture mismatch loading '{path}': checkpoint value_hidden_dim={ckpt_val_dim} "
            f"!= expected value_hidden_dim={expected_val_dim}."
        )


def load_state_dict_weights(
    model: ChessNet,
    state_dict: dict[str, Any],
    strict: bool = True,
) -> None:
    """Load weights into a ChessNet instance with architecture validation.

    Validates that the source state_dict or checkpoint metadata (arch_blocks,
    arch_filters, num_blocks, num_filters, in_channels, se_reduction,
    policy_head_type, value_hidden_dim) matches the target model before loading.
    Raises ValueError with descriptive architectural diagnostics on mismatch rather than
    unhandled shape errors.

    Args:
        model: Target ChessNet model instance.
        state_dict: Model state_dict or checkpoint dictionary.
        strict: Whether to strictly enforce key matching.
    """
    if not isinstance(state_dict, dict):
        raise TypeError(
            f"Expected state_dict or checkpoint mapping, got {type(state_dict).__name__}"
        )

    # Extract raw weights if wrapped inside a checkpoint dictionary
    weights = state_dict.get("model", state_dict.get("state_dict", state_dict))
    if not isinstance(weights, dict):
        raise TypeError(f"Extracted weights payload is {type(weights).__name__}, not a dict")

    # 1. Metadata check: in_channels (ZC-175)
    arch_in_channels = state_dict.get("arch_in_channels", state_dict.get("in_channels"))
    if arch_in_channels is not None and int(arch_in_channels) != model.in_channels:
        raise ValueError(
            f"Architecture mismatch: checkpoint metadata specifies arch_in_channels={arch_in_channels}, "
            f"but target model has in_channels={model.in_channels}."
        )

    # 2. Metadata check: arch_blocks / num_blocks
    arch_blocks = state_dict.get("arch_blocks", state_dict.get("num_blocks"))
    if arch_blocks is not None and int(arch_blocks) != model.num_blocks:
        raise ValueError(
            f"Architecture mismatch: checkpoint metadata specifies arch_blocks={arch_blocks}, "
            f"but target model has num_blocks={model.num_blocks}."
        )

    # 3. Metadata check: arch_filters / num_filters
    arch_filters = state_dict.get("arch_filters", state_dict.get("num_filters"))
    if arch_filters is not None and int(arch_filters) != model.num_filters:
        raise ValueError(
            f"Architecture mismatch: checkpoint metadata specifies arch_filters={arch_filters}, "
            f"but target model has num_filters={model.num_filters}."
        )

    # 4. Metadata checks: se_reduction, policy_head_type, value_hidden_dim
    arch_se = state_dict.get("arch_se_reduction", state_dict.get("se_reduction"))
    if arch_se is not None and int(arch_se) != model.se_reduction:
        raise ValueError(
            f"Architecture mismatch: checkpoint metadata specifies se_reduction={arch_se}, "
            f"but target model has se_reduction={model.se_reduction}."
        )

    arch_policy = state_dict.get("arch_policy_head_type", state_dict.get("policy_head_type"))
    if arch_policy is not None and str(arch_policy) != model.policy_head_type:
        raise ValueError(
            f"Architecture mismatch: checkpoint metadata specifies policy_head_type={arch_policy!r}, "
            f"but target model has policy_head_type={model.policy_head_type!r}."
        )

    arch_val_dim = state_dict.get("arch_value_hidden_dim", state_dict.get("value_hidden_dim"))
    if arch_val_dim is not None and int(arch_val_dim) != model.value_hidden_dim:
        raise ValueError(
            f"Architecture mismatch: checkpoint metadata specifies value_hidden_dim={arch_val_dim}, "
            f"but target model has value_hidden_dim={model.value_hidden_dim}."
        )

    arch_num_actions = state_dict.get("arch_num_actions", state_dict.get("num_actions"))
    if arch_num_actions is not None and int(arch_num_actions) != model.num_actions:
        raise ValueError(
            f"Architecture mismatch: checkpoint metadata specifies num_actions={arch_num_actions}, "
            f"but target model has num_actions={model.num_actions}."
        )

    # 5. Shape/structure inference validation from weights tensors
    block_indices = [
        int(k.split(".")[1])
        for k in weights.keys()
        if k.startswith("blocks.") and len(k.split(".")) > 1 and k.split(".")[1].isdigit()
    ]
    if block_indices:
        inferred_blocks = max(block_indices) + 1
        if inferred_blocks != model.num_blocks:
            raise ValueError(
                f"Architecture mismatch: weights contain {inferred_blocks} residual blocks, "
                f"but target model has num_blocks={model.num_blocks}."
            )

    stem_weight = weights.get("stem_conv.weight")
    if stem_weight is not None and hasattr(stem_weight, "shape") and len(stem_weight.shape) == 4:
        inferred_filters = int(stem_weight.shape[0])
        if inferred_filters != model.num_filters:
            raise ValueError(
                f"Architecture mismatch: weights specify stem_conv with {inferred_filters} filters, "
                f"but target model has num_filters={model.num_filters}."
            )
        inferred_in_channels = int(stem_weight.shape[1])
        if inferred_in_channels != model.in_channels:
            raise ValueError(
                f"Architecture mismatch: weights specify stem_conv with {inferred_in_channels} input channels, "
                f"but target model has in_channels={model.in_channels}."
            )

    if "policy_conv2.weight" in weights and model.policy_head_type != "conv73":
        raise ValueError(
            f"Architecture mismatch: weights use 'conv73' policy head, "
            f"but target model has policy_head_type={model.policy_head_type!r}."
        )
    if "policy_fc.weight" in weights and model.policy_head_type != "linear":
        raise ValueError(
            f"Architecture mismatch: weights use 'linear' policy head, "
            f"but target model has policy_head_type={model.policy_head_type!r}."
        )

    policy_conv2_w = weights.get("policy_conv2.weight")
    if policy_conv2_w is not None and hasattr(policy_conv2_w, "shape") and len(policy_conv2_w.shape) == 4:
        inferred_actions = int(policy_conv2_w.shape[0]) * 64
        if inferred_actions != model.num_actions:
            raise ValueError(
                f"Architecture mismatch: weights specify policy_conv2 with {inferred_actions} actions, "
                f"but target model has num_actions={model.num_actions}."
            )
    policy_conv2_b = weights.get("policy_conv2.bias")
    if policy_conv2_b is not None and hasattr(policy_conv2_b, "shape") and len(policy_conv2_b.shape) == 1:
        inferred_actions = int(policy_conv2_b.shape[0]) * 64
        if inferred_actions != model.num_actions:
            raise ValueError(
                f"Architecture mismatch: weights specify policy_conv2 bias with {inferred_actions} actions, "
                f"but target model has num_actions={model.num_actions}."
            )

    policy_fc_w = weights.get("policy_fc.weight")
    if policy_fc_w is not None and hasattr(policy_fc_w, "shape") and len(policy_fc_w.shape) == 2:
        inferred_actions = int(policy_fc_w.shape[0])
        if inferred_actions != model.num_actions:
            raise ValueError(
                f"Architecture mismatch: weights specify policy_fc with {inferred_actions} actions, "
                f"but target model has num_actions={model.num_actions}."
            )
    policy_fc_b = weights.get("policy_fc.bias")
    if policy_fc_b is not None and hasattr(policy_fc_b, "shape") and len(policy_fc_b.shape) == 1:
        inferred_actions = int(policy_fc_b.shape[0])
        if inferred_actions != model.num_actions:
            raise ValueError(
                f"Architecture mismatch: weights specify policy_fc bias with {inferred_actions} actions, "
                f"but target model has num_actions={model.num_actions}."
            )

    value_fc1_w = weights.get("value_fc1.weight")
    if value_fc1_w is not None and hasattr(value_fc1_w, "shape") and len(value_fc1_w.shape) == 2:
        inferred_val_dim = int(value_fc1_w.shape[0])
        if inferred_val_dim != model.value_hidden_dim:
            raise ValueError(
                f"Architecture mismatch: weights specify value_hidden_dim={inferred_val_dim}, "
                f"but target model has value_hidden_dim={model.value_hidden_dim}."
            )

    se_fc1_w = weights.get("blocks.0.se.fc1.weight")
    if se_fc1_w is not None and model.se_reduction <= 0:
        raise ValueError(
            "Architecture mismatch: weights contain SE blocks, "
            f"but target model has se_reduction={model.se_reduction}."
        )
    if "blocks.0.conv1.weight" in weights and se_fc1_w is None and model.se_reduction > 0:
        raise ValueError(
            "Architecture mismatch: weights do not contain SE blocks, "
            f"but target model has se_reduction={model.se_reduction}."
        )

    model.load_state_dict(weights, strict=strict)
