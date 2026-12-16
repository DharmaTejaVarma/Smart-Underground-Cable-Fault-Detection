"""Phase 8 unit and integration tests for the CNN–BiLSTM–SE deep learning architecture."""

from __future__ import annotations

import math

from fastapi.testclient import TestClient
import pytest
import torch

from src.core.config import load_settings
from src.core.exceptions import DomainValidationError
from src.dataset.labeling import CLASS_TO_INDEX, OperatingClass
from src.models.deep_learning import (
    HEALTHY_CLASS_INDEX,
    HIGH_R_CLASS_INDEX,
    BiLSTMBranch,
    BiLSTMBranchConfig,
    CNNBiLSTMFeatureFusion,
    CNNBiLSTMSEModel,
    CNNBranch,
    CNNBranchConfig,
    FeatureFusionConfig,
    MultiTaskCableFaultLoss,
    MultiTaskModelConfig,
    SEAttentionConfig,
    SqueezeExcitation1D,
    derive_multitask_targets,
    resolve_torch_device,
)


@pytest.mark.unit
def test_cnn_branch_shapes_and_layouts() -> None:
    """Verify Branch A output shapes for btc/bct layouts, custom dims, and B=1 training."""
    branch = CNNBranch(
        CNNBranchConfig(
            input_channels=6,
            conv_channels=(32, 64, 128),
            kernel_sizes=(7, 5, 3),
            pool_kernel_size=2,
            dropout_rate=0.1,
            input_layout="btc",
        )
    )
    branch.train()

    x_btc = torch.randn(4, 1024, 6)
    out_btc = branch(x_btc)
    assert out_btc.pooled_features.shape == (4, 128)
    assert out_btc.sequence_features.shape == (4, 128, 128)

    x_bct = torch.randn(3, 6, 512)
    out_bct = branch(x_bct, input_layout="bct")
    assert out_bct.pooled_features.shape == (3, 128)
    assert out_bct.sequence_features.shape == (3, 128, 64)

    # Single-sample batch in training mode must remain valid for BatchNorm1d.
    x_single = torch.randn(1, branch.config.min_sequence_length, 6)
    out_single = branch(x_single)
    assert out_single.pooled_features.shape == (1, 128)

    custom_branch = CNNBranch(
        CNNBranchConfig(
            conv_channels=(16, 48),
            kernel_sizes=(5, 3),
            pool_kernel_size=4,
            dropout_rate=0.0,
        )
    )
    assert custom_branch.output_dim == 48
    assert custom_branch(torch.randn(2, 64, 6)).pooled_features.shape == (2, 48)


@pytest.mark.unit
@pytest.mark.parametrize("pooling_strategy", ["mean", "last", "mean_last_proj"])
def test_bilstm_branch_shapes_and_pooling_strategies(pooling_strategy: str) -> None:
    """Verify Branch B bidirectional temporal outputs across pooling modes."""
    branch = BiLSTMBranch(
        BiLSTMBranchConfig(
            input_channels=6,
            hidden_dim=32,
            num_layers=2,
            dropout_rate=0.2,
            input_projection_dim=16,
            temporal_downsample_stride=2,
            pooling_strategy=pooling_strategy,  # type: ignore[arg-type]
        )
    )
    x = torch.randn(4, 128, 6)
    out = branch(x)
    assert branch.output_dim == 64
    assert out.pooled_features.shape == (4, 64)
    assert out.sequence_features.shape == (4, 64, 64)
    assert out.last_hidden_state.shape == (4, 64)

    out_bct = branch(x.transpose(1, 2).contiguous(), input_layout="bct")
    assert out_bct.pooled_features.shape == (4, 64)


@pytest.mark.unit
def test_se_attention_and_feature_fusion_shapes() -> None:
    """Verify SE attention on 2D/3D tensors and dual-branch feature fusion."""
    se = SqueezeExcitation1D(SEAttentionConfig(channels=96, reduction_ratio=8))

    out_2d = se(torch.randn(5, 96))
    assert out_2d.attended_features.shape == (5, 96)
    assert out_2d.channel_weights.shape == (5, 96)
    assert bool(((out_2d.channel_weights >= 0.0) & (out_2d.channel_weights <= 1.0)).all())

    out_3d = se(torch.randn(5, 96, 32))
    assert out_3d.attended_features.shape == (5, 96, 32)
    assert out_3d.channel_weights.shape == (5, 96)

    fusion = CNNBiLSTMFeatureFusion(
        FeatureFusionConfig(
            cnn_feature_dim=64,
            bilstm_feature_dim=32,
            fusion_dim=80,
            se_reduction_ratio=8,
            dropout_rate=0.1,
        )
    )
    fusion_out = fusion(torch.randn(5, 64), torch.randn(5, 32))
    assert fusion_out.concatenated_features.shape == (5, 96)
    assert fusion_out.attended_features.shape == (5, 96)
    assert fusion_out.attention_weights.shape == (5, 96)
    assert fusion_out.shared_features.shape == (5, 80)

    with pytest.raises(DomainValidationError, match="Batch size mismatch"):
        fusion(torch.randn(4, 64), torch.randn(5, 32))


@pytest.mark.unit
def test_input_shape_and_device_validation() -> None:
    """Reject invalid shapes, channel counts, non-finite inputs, and bad device specs."""
    model = CNNBiLSTMSEModel()

    with pytest.raises(DomainValidationError, match="3-dimensional"):
        model(torch.randn(1024, 6))

    with pytest.raises(DomainValidationError, match="Expected 6 channels"):
        model(torch.randn(2, 128, 5))

    with pytest.raises(DomainValidationError, match="smaller than required minimum"):
        model(torch.randn(2, 4, 6))

    with pytest.raises(DomainValidationError, match="floating-point"):
        model(torch.ones(2, 64, 6, dtype=torch.int64))

    bad_nan = torch.randn(2, 64, 6)
    bad_nan[0, 10, 2] = float("nan")
    with pytest.raises(DomainValidationError, match="NaN or infinite"):
        model(bad_nan)

    assert resolve_torch_device("cpu") == torch.device("cpu")
    auto_dev = resolve_torch_device("auto")
    assert auto_dev.type == ("cuda" if torch.cuda.is_available() else "cpu")

    with pytest.raises(DomainValidationError, match="Unsupported device"):
        resolve_torch_device("tpu:9")


@pytest.mark.unit
def test_target_derivation_consistency_and_healthy_masking() -> None:
    """Verify binary targets and Healthy distance masking match class conventions."""
    y_class = torch.tensor(
        [
            CLASS_TO_INDEX[OperatingClass.HEALTHY],
            CLASS_TO_INDEX[OperatingClass.LG],
            CLASS_TO_INDEX[OperatingClass.LL],
            CLASS_TO_INDEX[OperatingClass.LLG],
            CLASS_TO_INDEX[OperatingClass.LLL],
            CLASS_TO_INDEX[OperatingClass.HIGH_R],
        ],
        dtype=torch.long,
    )
    y_dist = torch.tensor([float("nan"), 1.2, 3.4, 5.6, 7.8, 9.1], dtype=torch.float32)

    targets = derive_multitask_targets(y_class, y_dist)
    assert HEALTHY_CLASS_INDEX == 0
    assert HIGH_R_CLASS_INDEX == 5
    assert targets.is_healthy.tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert targets.is_faulted.tolist() == [0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert targets.is_high_r.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert targets.distance_mask.tolist() == [False, True, True, True, True, True]
    assert math.isfinite(float(targets.distance_km[0].item()))
    assert float(targets.distance_km[0].item()) == 0.0

    # Fault sample with NaN distance must raise DomainValidationError.
    with pytest.raises(DomainValidationError, match="finite distance_km"):
        derive_multitask_targets(
            torch.tensor([1, 2], dtype=torch.long),
            torch.tensor([1.0, float("nan")], dtype=torch.float32),
        )


@pytest.mark.unit
def test_complete_multitask_model_forward_backward_and_masked_gradients() -> None:
    """Verify full model shapes, parameter breakdown, forward/backward pass, and zero Healthy distance grads."""
    torch.manual_seed(42)
    settings = load_settings()
    model = CNNBiLSTMSEModel.from_app_settings(settings, move_to_device=True)
    loss_fn = model.build_loss_fn()

    summary = model.architecture_summary()
    params = summary["parameters"]
    assert params["total_parameters"] > 0
    assert params["trainable_parameters"] == params["total_parameters"]
    breakdown_sum = (
        params["breakdown"]["cnn_branch"]["total_parameters"]
        + params["breakdown"]["bilstm_branch"]["total_parameters"]
        + params["breakdown"]["feature_fusion_total"]["total_parameters"]
        + params["breakdown"]["fault_classifier_head"]["total_parameters"]
        + params["breakdown"]["distance_regressor_head"]["total_parameters"]
        + params["breakdown"]["high_r_head"]["total_parameters"]
        + params["breakdown"]["cable_health_head"]["total_parameters"]
    )
    assert breakdown_sum == params["total_parameters"]

    # Mixed 6-class small batch on target device (default 1024 timesteps x 6 channels)
    device = model.device
    batch_x = torch.randn(6, settings.model.sequence_length, 6, device=device)
    y_class = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long, device=device)
    y_dist = torch.tensor([float("nan"), 1.5, 3.0, 5.2, 7.4, 8.9], dtype=torch.float32, device=device)

    model.train()
    model.zero_grad(set_to_none=True)
    outputs = model(batch_x)

    assert outputs.fault_class_logits.shape == (6, 6)
    assert outputs.distance_km.shape == (6,)
    assert outputs.high_r_logit.shape == (6,)
    assert outputs.cable_health_logit.shape == (6,)
    assert outputs.shared_features.shape == (6, model.config.fusion_dim)
    assert outputs.cnn_features.shape == (6, model.cnn_branch.output_dim)
    assert outputs.bilstm_features.shape == (6, model.bilstm_branch.output_dim)
    assert outputs.attention_weights.shape == (
        6,
        model.cnn_branch.output_dim + model.bilstm_branch.output_dim,
    )

    probs = outputs.predict_probabilities()
    assert torch.allclose(probs["fault_class_probs"].sum(dim=-1), torch.ones(6, device=device), atol=1e-5)
    assert torch.allclose(
        probs["cable_healthy_prob"] + probs["cable_faulted_prob"],
        torch.ones(6, device=device),
        atol=1e-5,
    )

    targets = derive_multitask_targets(y_class, y_dist)
    loss_out = loss_fn(outputs, targets)
    assert loss_out.num_fault_samples == 5
    assert loss_out.num_healthy_samples == 1
    assert math.isfinite(float(loss_out.total_loss.item()))

    loss_out.total_loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"

    # Healthy-only batch: distance_loss MUST be exact 0.0 and produce zero gradient on distance head!
    healthy_x = torch.randn(4, 128, 6, device=device)
    healthy_cls = torch.zeros(4, dtype=torch.long, device=device)
    healthy_dist = torch.full((4,), float("nan"), dtype=torch.float32, device=device)

    model.zero_grad(set_to_none=True)
    healthy_out = model(healthy_x)
    healthy_targets = derive_multitask_targets(healthy_cls, healthy_dist)
    healthy_loss = loss_fn(healthy_out, healthy_targets)
    assert healthy_loss.num_fault_samples == 0
    assert healthy_loss.num_healthy_samples == 4
    assert float(healthy_loss.distance_loss.item()) == 0.0

    healthy_loss.total_loss.backward()
    for name, param in model.distance_regressor_head.named_parameters():
        assert param.grad is not None, f"Expected zero tensor grad on distance head param {name}"
        assert torch.all(param.grad == 0.0), f"Non-zero distance gradient on Healthy-only batch for {name}"

    # Verify arbitrary Healthy placeholder distance value does not affect distance_loss.
    mixed_x = torch.randn(4, 128, 6, device=device)
    mixed_cls = torch.tensor([0, 1, 0, 5], dtype=torch.long, device=device)
    mixed_dist_a = torch.tensor([float("nan"), 2.5, float("nan"), 8.0], device=device)
    mixed_dist_b = torch.tensor([999.0, 2.5, -50.0, 8.0], device=device)
    out_mixed = model(mixed_x)
    loss_a = loss_fn(out_mixed, derive_multitask_targets(mixed_cls, mixed_dist_a))
    loss_b = loss_fn(out_mixed, derive_multitask_targets(mixed_cls, mixed_dist_b))
    assert float(loss_a.distance_loss.item()) == pytest.approx(float(loss_b.distance_loss.item()), abs=1e-7)


@pytest.mark.integration
def test_api_model_architecture_endpoint(api_client: TestClient) -> None:
    """Verify GET /api/v1/model/architecture returns complete Phase 8 model specification."""
    resp = api_client.get("/api/v1/model/architecture")
    assert resp.status_code == 200
    data = resp.json()
    assert data["architecture"] == "multitask_1d_cnn_bilstm_se"
    assert data["framework"] == "pytorch"
    assert data["input"]["channels"] == ["Va", "Vb", "Vc", "Ia", "Ib", "Ic"]
    assert set(data["output_heads"].keys()) == {
        "fault_classification",
        "fault_distance_regression",
        "high_r_detection",
        "cable_health_classification",
    }
    assert data["parameters"]["total_parameters"] > 0

    info_resp = api_client.get("/api/v1/system/info")
    assert info_resp.status_code == 200
    assert info_resp.json()["modules"]["deep_learning"] == "ready"
