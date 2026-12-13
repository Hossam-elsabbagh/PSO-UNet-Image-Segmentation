"""Validation-only retraining of a frozen Phase 1 recipe in an isolated run."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import torch

from scripts._common import build_model
from src.dataset import create_dataloaders
from src.train import fit_model
from src.utils import runtime_context, select_device, set_seed, sha256_file

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=("fixed", "pso"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("Epochs and threads must be positive.")
    output = args.output.resolve()
    protected = [ROOT / name for name in ("results", "checkpoints", "data", "splits", "reports")]
    if any(output.is_relative_to(path) for path in protected):
        parser.error("Choose a new output directory outside the historical evidence directories.")
    output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(args.threads)
    config = json.loads((ROOT / "enhanced/configs/phase1.json").read_text(encoding="utf-8"))
    config["training"]["epochs"] = args.epochs
    config["dataset"]["root"] = str(args.data_root.resolve())
    settings = config["training"]
    parameters = {
        "learning_rate": settings["learning_rate"],
        "weight_decay": settings["weight_decay"],
        "dropout": config["model"]["dropout"],
    }
    if args.recipe == "pso":
        parameters = json.loads((ROOT / "results/best_pso_parameters.json").read_text(encoding="utf-8"))
    device = select_device(args.device)
    set_seed(args.seed)
    train, validation, test = create_dataloaders(
        config, download=False, include_test=False, project_root=output,
    )
    assert test is None
    # Dataset partition seed stays at 42. Model and shuffle seeds can vary.
    train.generator.manual_seed(args.seed)
    checkpoint = output / "best.pt"
    manifest = {
        "recipe": args.recipe,
        "parameters": parameters,
        "config": config,
        "environment": runtime_context(device, args.seed),
        "threads": args.threads,
        "test_access": False,
        "split_sha256": {kind: sha256_file(output / "splits" / (kind + ".txt"))
                         for kind in ("train", "validation")},
    }
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    (output / "protocol.json").write_text(json.dumps({"sha256": digest, **manifest}, indent=2), encoding="utf-8")
    try:
        summary = fit_model(
            build_model(config, dropout=parameters["dropout"]), train, validation,
            epochs=args.epochs, learning_rate=parameters["learning_rate"],
            weight_decay=parameters["weight_decay"], device=device,
            checkpoint_path=checkpoint, history_path=output / "history.csv",
            threshold=settings["prediction_threshold"], bce_weight=settings["bce_weight"],
            dice_weight=settings["dice_weight"],
        )
    except Exception as exc:
        (output / "failure.json").write_text(json.dumps({"error": repr(exc)}), encoding="utf-8")
        raise
    summary["checkpoint_path"] = checkpoint.name
    summary["checkpoint_sha256"] = sha256_file(checkpoint)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
