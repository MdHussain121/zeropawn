import os

import pytest
import torch
from python.constants import NUM_PLANES
from python.model.chess_net import ChessNet, SEBlock


def test_chess_net_parameter_count():
    model_10 = ChessNet(in_channels=NUM_PLANES, num_filters=128, num_blocks=10, num_actions=4672)
    params_10 = model_10.count_parameters()
    print(f"Total parameters (10 blocks): {params_10:,}")
    assert 3_000_000 <= params_10 <= 10_000_000, f"Param count {params_10} outside [3M, 10M]"

    model_12 = ChessNet(in_channels=NUM_PLANES, num_filters=128, num_blocks=12, num_actions=4672)
    params_12 = model_12.count_parameters()
    print(f"Total parameters (12 blocks): {params_12:,}")
    assert 3_000_000 <= params_12 <= 10_000_000, f"Param count {params_12} outside [3M, 10M]"


def test_chess_net_output_shapes():
    model = ChessNet(in_channels=NUM_PLANES, num_filters=128, num_blocks=12, num_actions=4672)
    model.eval()

    batch_size = 4
    x = torch.randn(batch_size, NUM_PLANES, 8, 8)
    with torch.no_grad():
        policy, wdl = model(x)

    assert policy.shape == (batch_size, 4672), (
        f"Policy shape {policy.shape} != ({batch_size}, 4672)"
    )
    assert wdl.shape == (batch_size, 3), f"WDL shape {wdl.shape} != ({batch_size}, 3)"

    # Test search value calculation
    search_val = model.predict_value(x)
    assert search_val.shape == (batch_size,)
    assert (search_val >= -1.0).all() and (search_val <= 1.0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    os.environ.get("ZEROPAWN_VRAM_TEST") != "1",
    reason=(
        "GPU VRAM benchmark is opt-in (set ZEROPAWN_VRAM_TEST=1): it allocates "
        "multi-GB transiently on cuda:0 and its peak-memory bound is unreliable "
        "on a device shared with a training run (S20-F05)"
    ),
)
def test_chess_net_peak_vram_batch_256_bfloat16():
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = ChessNet(in_channels=NUM_PLANES, num_filters=128, num_blocks=12, num_actions=4672)
    model = model.to(device=device, memory_format=torch.channels_last)

    batch_size = 256
    x = torch.randn(batch_size, NUM_PLANES, 8, 8, device=device).to(
        memory_format=torch.channels_last
    )

    # Perform forward + backward pass under bfloat16 autocast to measure peak training VRAM
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    target_p = torch.randint(0, 4672, (batch_size,), device=device)
    target_v = torch.randn(batch_size, 3, device=device).softmax(dim=-1)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        policy, wdl = model(x)
        loss = torch.nn.functional.cross_entropy(
            policy, target_p
        ) + 0.5 * torch.nn.functional.cross_entropy(wdl, target_v)

    loss.backward()
    optimizer.step()

    peak_bytes = torch.cuda.max_memory_allocated()
    peak_gb = peak_bytes / (1024**3)
    print(
        f"\n[VRAM TEST] Peak memory allocated at batch 256 (bfloat16): {peak_gb:.3f} GB ({peak_bytes:,} bytes)"
    )

    # Must be under 6 GB as mandated by the Contract
    assert peak_gb < 6.0, f"Peak memory {peak_gb:.2f} GB exceeds 6 GB limit!"


def test_checkpoint_architecture_and_autodetection(tmp_path):
    import os
    from python.selfplay.inference_server import InferenceServer

    default_model = ChessNet()
    assert default_model.in_channels == NUM_PLANES == 32
    assert default_model.num_blocks == 12
    assert default_model.num_filters == 128
    assert default_model.se_reduction == 8
    assert default_model.policy_head_type == "conv73"
    assert default_model.value_hidden_dim == 256
    assert default_model.count_parameters() == 4_386_525
    assert sum(p.numel() for p in default_model.state_dict().values()) == 4_393_289

    server = InferenceServer()

    candidate_paths = [
        "models/checkpoints_scaled/best_model.pt",
        "models/checkpoints_rl/latest_checkpoint.pt",
        "models/checkpoints_rl/phase4_final_checkpoint.pt",
    ]
    test_paths = [p for p in candidate_paths if os.path.isfile(p)]
    if not test_paths:
        fixture_path = tmp_path / "fixture_checkpoint.pt"
        torch.save(
            {
                "model": default_model.state_dict(),
                "num_blocks": 12,
                "num_filters": 128,
                "step": 0,
            },
            fixture_path,
        )
        test_paths = [str(fixture_path)]

    for ckpt_path in test_paths:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt.get("model", ckpt.get("state_dict", ckpt))

        block_indices = {
            int(k.split(".")[1])
            for k in sd.keys()
            if k.startswith("blocks.") and k.split(".")[1].isdigit()
        }
        assert len(block_indices) == 12
        assert min(block_indices) == 0 and max(block_indices) == 11

        stem_weight = sd["stem_conv.weight"]
        assert stem_weight.shape == (128, 32, 3, 3)

        total_sd_elements = sum(v.numel() for v in sd.values() if isinstance(v, torch.Tensor))
        assert total_sd_elements == 4_393_289

        auto_model = server._create_model_from_checkpoint(ckpt_path)
        assert auto_model.num_blocks == default_model.num_blocks == 12
        assert auto_model.num_filters == default_model.num_filters == 128
        assert auto_model.count_parameters() == default_model.count_parameters() == 4_386_525
        assert sum(p.numel() for p in auto_model.state_dict().values()) == 4_393_289


def test_predict_value_preserves_train_mode_and_bn_stats():
    """ZC-054: predict_value must run in eval mode and not corrupt BatchNorm running stats."""
    model = ChessNet(num_blocks=2, num_filters=32)
    model.train()

    # Pre-populate running statistics
    x_init = torch.randn(4, NUM_PLANES, 8, 8)
    _ = model(x_init)
    running_mean_before = model.stem_bn.running_mean.clone()
    running_var_before = model.stem_bn.running_var.clone()

    # Single-sample prediction while model is in training mode
    x_test = torch.randn(1, NUM_PLANES, 8, 8)
    search_val = model.predict_value(x_test)

    # Invariants
    assert model.training is True, "Model training mode was not restored"
    assert search_val.requires_grad is False, "predict_value tracked gradients"
    assert torch.equal(model.stem_bn.running_mean, running_mean_before), (
        "BatchNorm running_mean mutated during predict_value"
    )
    assert torch.equal(model.stem_bn.running_var, running_var_before), (
        "BatchNorm running_var mutated during predict_value"
    )

    # When model is already in eval mode, it must remain in eval mode
    model.eval()
    search_val2 = model.predict_value(x_test)
    assert model.training is False
    assert search_val2.requires_grad is False


def test_load_state_dict_weights_heterogeneous_arch():
    """ZC-055: load_state_dict_weights validates blocks/filters and raises descriptive errors."""
    from python.model.chess_net import load_state_dict_weights

    # Target model: 16 blocks, 192 filters
    target_model = ChessNet(num_blocks=16, num_filters=192)

    # Source model: 12 blocks, 128 filters
    src_model = ChessNet(num_blocks=12, num_filters=128)
    src_sd = src_model.state_dict()

    # 1. Metadata check: arch_blocks mismatch
    ckpt_meta_blocks = {
        "arch_blocks": 12,
        "arch_filters": 192,
        "model": src_sd,
    }
    with pytest.raises(ValueError, match="Architecture mismatch.*arch_blocks=12.*num_blocks=16"):
        target_model.load_state_dict_weights(ckpt_meta_blocks)

    # 2. Metadata check: arch_filters mismatch
    ckpt_meta_filters = {
        "arch_blocks": 16,
        "arch_filters": 128,
        "model": src_sd,
    }
    with pytest.raises(
        ValueError, match="Architecture mismatch.*arch_filters=128.*num_filters=192"
    ):
        load_state_dict_weights(target_model, ckpt_meta_filters)

    # 3. Shape inference check on raw state_dict without metadata (blocks mismatch)
    with pytest.raises(ValueError, match="Architecture mismatch.*12 residual blocks.*16"):
        target_model.load_state_dict_weights(src_sd)

    # 4. Shape inference check: stem filter mismatch
    same_blocks_diff_filters = ChessNet(num_blocks=16, num_filters=64).state_dict()
    with pytest.raises(ValueError, match="Architecture mismatch.*64 filters.*192"):
        target_model.load_state_dict_weights(same_blocks_diff_filters)

    # 5. Matching architecture succeeds
    matching_model = ChessNet(num_blocks=16, num_filters=192)
    matching_sd = matching_model.state_dict()
    target_model.load_state_dict_weights(matching_sd)


def test_forward_fp16_policy_mask_no_nan():
    """ZC-056: -1e4 mask in float16 avoids overflow, -inf, and NaN logits."""
    model = ChessNet(num_blocks=2, num_filters=32).half()
    model.eval()

    batch_size = 2
    x = torch.randn(batch_size, NUM_PLANES, 8, 8, dtype=torch.float16)

    # Create legal move mask where first 5 actions are legal, others illegal
    legal_mask = torch.zeros(batch_size, 4672, dtype=torch.bool)
    legal_mask[:, :5] = True

    policy_logits, wdl_logits = model(x, legal_mask=legal_mask)

    assert policy_logits.dtype == torch.float16
    assert not torch.isnan(policy_logits).any(), "policy_logits contains NaN in float16"
    assert not torch.isnan(wdl_logits).any(), "wdl_logits contains NaN in float16"

    # Verify illegal moves are filled with -1e4 (finite in float16, max is 65504)
    assert (policy_logits[:, 5:] == -1e4).all(), "Masked illegal moves must be -1e4"

    # Softmax must be well-behaved
    probs = torch.softmax(policy_logits, dim=-1)
    assert not torch.isnan(probs).any(), "Softmax output contains NaN"
    assert (probs[:, 5:] == 0.0).all(), "Illegal moves must have 0 probability"
    assert torch.allclose(
        probs.sum(dim=-1), torch.ones(batch_size, dtype=torch.float16), atol=1e-3
    ), "Probabilities must sum to 1"


def test_wdl_logits_to_value_bfloat16_precision():
    """ZC-174: wdl_logits_to_value upcasts to float32, preventing bfloat16 quantization jitter."""
    # Subtle logits where bfloat16 rounding error causes jitter
    logits_f32 = torch.tensor([[1.2345, -0.4567, 0.7891]], dtype=torch.float32)
    logits_bf16 = logits_f32.to(dtype=torch.bfloat16)

    # Calling ChessNet.wdl_logits_to_value
    val = ChessNet.wdl_logits_to_value(logits_bf16)
    assert val.dtype == torch.float32, "wdl_logits_to_value should return float32"

    # Compare with pure float32 expected value
    expected_probs = torch.softmax(logits_f32, dim=-1)
    expected_val = expected_probs[..., 0] - expected_probs[..., 2]

    # Without upcast, bfloat16 softmax and subtraction introduces +- 0.02 error.
    # With upcast, the expected error is < 0.005 (only initial representation error)
    diff = (val - expected_val).abs().item()
    assert diff < 0.005, f"Value error {diff} exceeds threshold"


def test_validate_arch_in_channels():
    """ZC-175: load_state_dict_weights and train_supervised._validate_arch validate in_channels.

    Retargeted (audit 2026-11-28 §8 item 34): the duplicate chess_net._validate_arch
    copy was removed; the live validators are load_state_dict_weights and
    train_supervised._validate_arch.
    """
    from python.model.chess_net import load_state_dict_weights
    from python.train.train_supervised import _validate_arch as _validate_arch_sl

    model = ChessNet(in_channels=NUM_PLANES, num_blocks=4, num_filters=64)
    assert hasattr(model, "in_channels"), "ChessNet must expose in_channels attribute"
    assert model.in_channels == 32

    sd = model.state_dict()

    # 1. Metadata in_channels mismatch
    ckpt_mismatch = {
        "model": sd,
        "num_blocks": 4,
        "num_filters": 64,
        "in_channels": 3,
    }
    with pytest.raises(ValueError, match="Architecture mismatch.*in_channels=3.*32"):
        load_state_dict_weights(model, ckpt_mismatch)

    with pytest.raises(RuntimeError, match="in_channels"):
        _validate_arch_sl(ckpt_mismatch, model, 4, 64, "dummy_path")

    # 2. Weights stem_conv.weight in_channels mismatch (e.g. 3 channels instead of 32)
    sd_wrong_stem = {k: v.clone() for k, v in sd.items()}
    sd_wrong_stem["stem_conv.weight"] = torch.randn(64, 3, 3, 3)

    with pytest.raises(ValueError, match="Architecture mismatch.*3 input channels.*32"):
        load_state_dict_weights(model, sd_wrong_stem)

    with pytest.raises(RuntimeError, match="input channels"):
        _validate_arch_sl({"model": sd_wrong_stem}, model, 4, 64, "dummy_path")


def test_log_softmax_fp32_underflow():
    """ZC-176: log_softmax executed in float32 avoids gradient underflow on large negative logits."""
    from python.model.chess_net import log_softmax_fp32
    from python.train.train_rl import _masked_policy_entropy

    # Create bfloat16 logits with large negative masked value (-1e9)
    logits_bf16 = torch.randn(2, 64, dtype=torch.bfloat16)
    mask = torch.ones(2, 64, dtype=torch.bool)
    mask[:, 32:] = False  # Mask half of the actions

    entropy = _masked_policy_entropy(logits_bf16, mask)
    assert torch.isfinite(entropy), "Masked policy entropy must be finite"
    assert entropy.item() > 0.0, "Entropy must be positive"

    # Direct log_softmax_fp32 check
    logits_with_mask = logits_bf16.float().masked_fill(~mask, -1e9)
    log_probs = log_softmax_fp32(logits_with_mask)
    assert log_probs.dtype == torch.float32
    assert torch.isfinite(log_probs[:, :32]).all(), "Unmasked log probabilities must be finite"


def test_forward_with_aux_shapes_and_mask():
    """forward_with_aux returns (policy_logits, wdl_logits, moves_left) and respects legal_mask."""
    model = ChessNet(in_channels=NUM_PLANES, num_blocks=2, num_filters=32)
    model.eval()

    batch_size = 3
    x = torch.randn(batch_size, NUM_PLANES, 8, 8)
    legal_mask = torch.zeros(batch_size, 4672, dtype=torch.bool)
    legal_mask[:, :10] = True

    with torch.no_grad():
        policy_aux, wdl_aux, moves_left = model.forward_with_aux(x, legal_mask=legal_mask)
        policy_std, wdl_std = model.forward(x, legal_mask=legal_mask)

    assert policy_aux.shape == (batch_size, 4672)
    assert wdl_aux.shape == (batch_size, 3)
    assert moves_left.shape == (batch_size, 1)
    assert torch.allclose(policy_aux, policy_std)
    assert torch.allclose(wdl_aux, wdl_std)
    assert (policy_aux[:, 10:] <= -1e8).all()


def test_conv73_se_block_and_arch_config():
    """Verify conv73 policy head, SEBlock toggle, linear fallback, and get_arch_config/validation."""
    from python.model.chess_net import load_state_dict_weights

    model_conv73 = ChessNet(
        in_channels=NUM_PLANES,
        num_blocks=2,
        num_filters=32,
        se_reduction=8,
        policy_head_type="conv73",
        value_hidden_dim=256,
    )
    assert isinstance(model_conv73.blocks[0].se, SEBlock)
    assert model_conv73.policy_conv2.weight.shape == (73, 32, 1, 1)
    assert model_conv73.value_fc1.out_features == 256
    assert model_conv73.get_arch_config() == {
        "in_channels": NUM_PLANES,
        "num_filters": 32,
        "num_blocks": 2,
        "num_actions": 4672,
        "se_reduction": 8,
        "policy_head_type": "conv73",
        "value_hidden_dim": 256,
    }

    # Verify spatial mapping: (B, 73, 8, 8) -> permute(0, 2, 3, 1) -> from_sq * 73 + plane
    with torch.no_grad():
        model_conv73.eval()
        x = torch.randn(1, NUM_PLANES, 8, 8)
        out = torch.relu(model_conv73.stem_bn(model_conv73.stem_conv(x)))
        for block in model_conv73.blocks:
            out = block(out)
        p_map = model_conv73.policy_conv2(
            torch.relu(model_conv73.policy_bn1(model_conv73.policy_conv1(out)))
        )
        policy_logits, _ = model_conv73(x)
        # Square (r=2, c=3) -> from_sq = 19, plane = 5 -> index = 19 * 73 + 5
        assert torch.isclose(policy_logits[0, 19 * 73 + 5], p_map[0, 5, 2, 3])

    # Backward-compatible linear policy head & disabled SE
    model_linear = ChessNet(
        in_channels=NUM_PLANES,
        num_blocks=2,
        num_filters=32,
        se_reduction=0,
        policy_head_type="linear",
        value_hidden_dim=128,
    )
    assert model_linear.blocks[0].se is None
    p_lin, v_lin, ml_lin = model_linear.forward_with_aux(x)
    assert p_lin.shape == (1, 4672)
    assert v_lin.shape == (1, 3)
    assert ml_lin.shape == (1, 1)

    # Architecture mismatch checks via load_state_dict_weights
    with pytest.raises(ValueError, match="policy_head_type|conv73"):
        load_state_dict_weights(model_linear, model_conv73.state_dict())

    with pytest.raises(ValueError, match="se_reduction"):
        load_state_dict_weights(
            model_conv73,
            {**model_conv73.get_arch_config(), "se_reduction": 4, "model": model_conv73.state_dict()},
        )

    with pytest.raises(ValueError, match="value_hidden_dim"):
        load_state_dict_weights(
            model_conv73,
            {**model_conv73.get_arch_config(), "value_hidden_dim": 128, "model": model_conv73.state_dict()},
        )
