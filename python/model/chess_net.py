"""Dual-head Residual Network for ZeroPawn.

Contract Specifications:
- Input: 8x8x19 planes from side-to-move's perspective
- Network: conv stem + 12 residual blocks, 128 filters
- Policy head: 4672 outputs (8x8x73 AlphaZero encoding)
- Value head: 3 outputs (WDL: Win, Draw, Loss softmax)
- Parameters: 5M to 10M
- Autocast: bfloat16 compatible, channels-last memory format
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from python.constants import NUM_ACTIONS, NUM_PLANES


class ResBlock(nn.Module):
    """Basic 2-convolution residual block with Batch Normalization."""

    def __init__(self, channels: int = 128) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + res, inplace=True)
        return out


class ChessNet(nn.Module):
    """Dual-head ResNet matching the Project Contract specification."""

    def __init__(
        self,
        in_channels: int = NUM_PLANES,
        num_filters: int = 128,
        num_blocks: int = 12,
        num_actions: int = NUM_ACTIONS,
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.num_filters = num_filters
        self.num_blocks = num_blocks

        # 1. Conv Stem
        self.stem_conv = nn.Conv2d(in_channels, num_filters, kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(num_filters)

        # 2. Residual Backbone (12 blocks)
        self.blocks = nn.ModuleList([ResBlock(num_filters) for _ in range(num_blocks)])

        # 3. Policy Head (conv 1x1 to 16 channels, then linear to 4672 actions)
        self.policy_conv = nn.Conv2d(num_filters, 16, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(16)
        self.policy_fc = nn.Linear(16 * 8 * 8, num_actions)

        # 4. Value Head (WDL: 3 outputs for Win, Draw, Loss)
        self.value_conv = nn.Conv2d(num_filters, 32, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_fc1 = nn.Linear(32 * 8 * 8, 128)
        self.value_fc2 = nn.Linear(128, 3)

    def forward(
        self,
        x: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, 19, 8, 8)
            legal_mask: Optional boolean tensor of shape (B, 4672) where True = legal.

        Returns:
            policy_logits: (B, 4672)
            wdl_logits: (B, 3)
        """
        # Conv stem
        out = F.relu(self.stem_bn(self.stem_conv(x)), inplace=True)

        # ResNet body
        for block in self.blocks:
            out = block(out)

        # Policy head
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

        return policy_logits, wdl_logits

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
        """
        probs = F.softmax(wdl_logits, dim=-1)
        return probs[..., 0] - probs[..., 2]

    def predict_value(self, x: torch.Tensor) -> torch.Tensor:
        """Compute scalar search value = P(win) - P(loss) from WDL logits.

        Preserves model training state and executes under torch.no_grad()
        in eval mode so BatchNorm running statistics are not corrupted
        by evaluation passes.
        """
        was_training = self.training
        try:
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


def load_state_dict_weights(
    model: ChessNet,
    state_dict: dict[str, Any],
    strict: bool = True,
) -> None:
    """Load weights into a ChessNet instance with architecture validation.

    Validates that the source state_dict or checkpoint metadata (arch_blocks,
    arch_filters, num_blocks, num_filters) matches the target model's actual
    filter width and residual block depth before loading. Raises ValueError with
    descriptive architectural diagnostics on mismatch rather than unhandled shape
    errors.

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

    # 1. Metadata check: arch_blocks / num_blocks
    arch_blocks = state_dict.get("arch_blocks", state_dict.get("num_blocks"))
    if arch_blocks is not None and int(arch_blocks) != model.num_blocks:
        raise ValueError(
            f"Architecture mismatch: checkpoint metadata specifies arch_blocks={arch_blocks}, "
            f"but target model has num_blocks={model.num_blocks}."
        )

    # 2. Metadata check: arch_filters / num_filters
    arch_filters = state_dict.get("arch_filters", state_dict.get("num_filters"))
    if arch_filters is not None and int(arch_filters) != model.num_filters:
        raise ValueError(
            f"Architecture mismatch: checkpoint metadata specifies arch_filters={arch_filters}, "
            f"but target model has num_filters={model.num_filters}."
        )

    # 3. Shape/structure inference validation from weights tensors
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

    model.load_state_dict(weights, strict=strict)
