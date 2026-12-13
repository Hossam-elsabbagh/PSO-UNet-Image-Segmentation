import pytest
import torch

from enhanced.metrics import per_image_metrics
from enhanced.model import build_model, segmentation_loss
from src.losses import combined_segmentation_loss
from src.unet import CompactUNet


def test_historical_configuration_matches_original():
    torch.manual_seed(7)
    original = CompactUNet()
    torch.manual_seed(7)
    candidate = build_model()
    inputs = torch.randn(1, 3, 32, 36)
    original.eval()
    candidate.eval()
    torch.testing.assert_close(candidate(inputs), original(inputs))


@pytest.mark.parametrize("upsampling", ["bilinear", "transpose"])
def test_residual_model_handles_odd_shapes_and_backpropagates(upsampling):
    model = build_model(
        "residual", base_channels=4, depth=3, normalization="group", upsampling=upsampling
    )
    inputs = torch.randn(1, 3, 17, 21)
    output = model(inputs)
    assert output.shape == (1, 1, 17, 21)
    output.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    restored = build_model(**model.get_config())
    restored.load_state_dict(model.state_dict())
    model.eval()
    restored.eval()
    torch.testing.assert_close(restored(inputs), model(inputs))


@pytest.mark.parametrize("kind", ["bce", "dice", "bce_dice", "focal", "tversky", "focal_tversky"])
def test_loss_ignores_void_pixels_and_retains_gradient(kind):
    logits = torch.tensor([[[[0.3, -0.5, float("nan")]]]], requires_grad=True)
    targets = torch.tensor([[[[1.0, 0.0, float("nan")]]]])
    valid = torch.tensor([[[[1.0, 1.0, 0.0]]]])
    loss = segmentation_loss(logits, targets, valid, kind=kind)
    expected = segmentation_loss(logits[..., :2], targets[..., :2], valid[..., :2], kind=kind)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[..., 2].item() == 0.0


def test_historical_bce_dice_values_are_unchanged():
    logits = torch.tensor([[[[0.3, -0.5, 5.0]]]])
    targets = torch.tensor([[[[1.0, 0.0, 1.0]]]])
    valid = torch.tensor([[[[1.0, 1.0, 0.0]]]])
    torch.testing.assert_close(
        segmentation_loss(logits, targets, valid),
        combined_segmentation_loss(logits, targets, valid),
    )


def test_all_ignored_batch_is_finite_and_has_zero_gradient():
    logits = torch.full((1, 1, 1, 2), float("nan"), requires_grad=True)
    zero = torch.zeros_like(logits)
    loss = segmentation_loss(logits, zero, zero, kind="bce_dice")
    assert loss.item() == 0.0
    loss.backward()
    torch.testing.assert_close(logits.grad, zero)


def test_overlap_is_computed_per_image_over_valid_pixels():
    logits = torch.tensor([[[[2.0, 2.0, 2.0, -2.0, 2.0]]]])
    targets = torch.tensor([[[[1.0, 0.0, 1.0, 1.0, 0.0]]]])
    valid = torch.tensor([[[[1.0, 1.0, 0.0, 1.0, 1.0]]]])
    scores = per_image_metrics(logits, targets, valid)
    assert scores["included"].item()
    assert scores["dice"].item() == pytest.approx(2 / 5)
    assert scores["iou"].item() == pytest.approx(1 / 4)
    assert scores["precision"].item() == pytest.approx(1 / 3)
    assert scores["recall"].item() == pytest.approx(1 / 2)


def test_one_pixel_boundary_displacement_is_matched_with_tolerance():
    targets = torch.tensor([[[[0.0, 0.0, 1.0, 1.0, 1.0]]]])
    logits = torch.tensor([[[[-2.0, -2.0, -2.0, 2.0, 2.0]]]])
    valid = torch.ones_like(targets)

    exact = per_image_metrics(logits, targets, valid, boundary_tolerance=0)
    tolerant = per_image_metrics(logits, targets, valid, boundary_tolerance=1)

    assert exact["boundary_included"].item()
    assert exact["boundary_f1"].item() == pytest.approx(0.5)
    assert tolerant["boundary_f1"].item() == 1.0
    assert tolerant["boundary_precision"].item() == 1.0
    assert tolerant["boundary_recall"].item() == 1.0


def test_ignored_trimap_band_does_not_create_a_scorable_target_boundary():
    targets = torch.tensor([[[[0.0, 0.0, 0.0, 1.0, 1.0]]]])
    logits = torch.tensor([[[[-2.0, -2.0, 2.0, 2.0, 2.0]]]])
    valid = torch.tensor([[[[1.0, 1.0, 0.0, 1.0, 1.0]]]])
    scores = per_image_metrics(logits, targets, valid)
    assert scores["dice"].item() == 1.0
    assert not scores["boundary_included"].item()
    assert torch.isnan(scores["boundary_f1"]).item()
