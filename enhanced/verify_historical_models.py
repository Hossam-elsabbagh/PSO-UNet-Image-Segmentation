"""Replay the archived Phase 1 checkpoints on validation only."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math

import torch

from scripts._common import build_model
from src.dataset import create_dataloaders
from src.train import run_epoch
from src.utils import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    torch.set_num_threads(1)
    config = read(ROOT / "enhanced/configs/phase1.json")
    config["dataset"]["root"] = str(ROOT / "data/raw")
    meta = read(ROOT / "results/experiment_metadata.json")
    evidence = []
    with TemporaryDirectory(prefix="nic-historical-val-") as directory:
        _, val, test = create_dataloaders(
            config, download=False, include_test=False, project_root=Path(directory),
        )
        assert test is None
        for recipe, record, filename in (("fixed", "baseline", "baseline_best.pt"),
                                         ("pso", "pso_final", "pso_best.pt")):
            path = ROOT / "checkpoints" / filename
            checksum = sha256_file(path)
            historical = meta[record]
            assert checksum == historical["checkpoint_sha256"]
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model = build_model(config, dropout=checkpoint["model_config"]["dropout"])
            model.load_state_dict(checkpoint["model_state_dict"])
            settings = checkpoint["training_settings"]
            score = run_epoch(model, val, "cpu", threshold=settings["threshold"],
                              bce_weight=settings["bce_weight"], dice_weight=settings["dice_weight"])
            for key in ("dice", "iou", "loss"):
                original = checkpoint["validation_metrics"][key]
                if not math.isclose(score[key], original, abs_tol=1e-6):
                    raise ValueError(f"{recipe} {key} differs from registered validation.")
            evidence.append({"recipe": recipe, "best_epoch": checkpoint["epoch"],
                             "checkpoint_sha256": checksum, **score})
            print(f"{recipe}: validation Dice {score['dice']:.6f} on {score['valid_images']} images", flush=True)
    output = ROOT / "enhanced/evidence/historical_checkpoint_validation.json"
    output.write_text(json.dumps({"test_access": False, "replayed_validation": evidence},
                                 indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
