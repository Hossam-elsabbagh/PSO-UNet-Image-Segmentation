from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from enhanced.ablate import ARMS, _validation, compile_arms


def test_plan_keeps_factor_contrasts_matched():
    args = SimpleNamespace(
        train=128, validation=96, resolution=64, epochs=3, batch=16,
        base_channels=8, arms=["fixed", "group_norm", "residual", "focal", "cosine"],
    )
    plan = compile_arms(args)
    baseline = plan["fixed"]
    for key, field in (("group_norm", "model"), ("residual", "model"),
                       ("focal", "loss"), ("cosine", "scheduler")):
        arm = plan[key]
        comparator = plan[ARMS[key]["reference"]]
        assert {name for name in baseline if arm[name] != comparator[name]} == {field}
    assert plan["residual"]["model"]["normalization"] == "group"


def test_plan_rejects_missing_reference():
    args = SimpleNamespace(
        train=128, validation=96, resolution=64, epochs=3, batch=16,
        base_channels=8, arms=["fixed", "residual"],
    )
    with pytest.raises(ValueError, match="group_norm"):
        compile_arms(args)


def test_validation_reports_common_bce_dice_under_focal_training():
    x = torch.tensor([[[[-9.0, 9.0, 0.0], [-9.0, 9.0, 0.0]]]])
    y = torch.tensor([[[[0.0, 1.0, 1.0], [0.0, 1.0, 0.0]]]])
    valid = torch.tensor([[[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]]])
    loader = DataLoader(TensorDataset(x, y, valid))
    model = torch.nn.Identity()
    baseline = _validation(model, loader, torch.device("cpu"), "bce_dice")
    focal = _validation(model, loader, torch.device("cpu"), "focal")
    assert focal["loss"] == baseline["loss"]
    assert focal["objective_loss"] < baseline["objective_loss"]
    assert focal["dice"] == 1.0
    assert focal["boundary_f1"] == 1.0
    assert focal["boundary_valid_images"] == 1
