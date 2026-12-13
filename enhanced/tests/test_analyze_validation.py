import numpy as np
import pytest
import torch

from enhanced.analyze_validation import fixed_panel, score_batch


def test_scoring_reports_errors_and_foreground_only_inside_valid_mask():
    logits = torch.tensor([[[[2.0, 2.0, -2.0, 2.0]]]])
    labels = torch.tensor([[[[1.0, 0.0, 1.0, 0.0]]]])
    valid = torch.tensor([[[[1.0, 1.0, 1.0, 0.0]]]])
    rows, predictions = score_batch(logits, labels, valid, ["pet_001"], 0.5)
    row = rows[0]
    assert (row["tp"], row["fp"], row["fn"], row["valid_pixels"]) == (1, 1, 1, 3)
    assert row["sample_id"] == "pet_001"
    assert row["predicted_foreground_fraction"] == pytest.approx(2 / 3)
    assert row["dice"] == pytest.approx(0.5)
    assert not predictions[0, 0, -1]


def test_panel_uses_fixed_label_quantiles_and_id_breaks_ties():
    panel = fixed_panel(["E", "F", "C", "D", "B", "A", "G", "H"],
                        np.array([.6, .65, .25, .4, .12, .1, .85, .85]))
    assert panel == [4, 3, 1, 7]
