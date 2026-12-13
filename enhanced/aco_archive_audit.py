"""Replay archived ACOR traces and reconstruct refit metrics from stored masks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from enhanced.optimizers import optimize


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(path):
    record = read_json(path)
    protocol = record["protocol"]
    trace = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
    rows = iter(trace)

    def objective(point):
        row = next(rows)
        if row["point"] != point.tolist() or row["protocol"] != protocol["campaign"]:
            raise ValueError(f"Trace point or protocol mismatch in {path.name}")
        return row["dice"]

    result = optimize("ACO", objective, seed=protocol["optimizer_seed"], budget=protocol["budget"],
                      population=protocol["population"], settings=protocol["settings"])
    if next(rows, None) is not None or result["queries"] != record["result"]["queries"]:
        raise ValueError(f"Trace disagreement in {path.name}")
    rank = np.arange(protocol["population"])
    weights = np.exp(-.5 * (rank / (protocol["population"] * protocol["settings"]["q"])) ** 2)
    probabilities = weights / weights.sum()
    if not np.isfinite(probabilities).all() or not np.isclose(probabilities.sum(), 1):
        raise ValueError(f"Invalid rank weights in {path.name}")
    return {
        "name": path.stem,
        "training_seed": protocol["seed"],
        "settings": protocol["settings"],
        "queries": len(trace),
        "cache_hits": sum(row["cache"] for row in trace),
        "floor_dice_queries": sum(row["dice"] <= 1 / 96 for row in trace),
        "best_validation_dice": result["score"],
        "best_rank_probability": float(probabilities[0]),
        "parameter_ranges": {
            name: [min(row[name] for row in trace), max(row[name] for row in trace)]
            for name in ("learning_rate", "dropout", "weight_decay")
        },
    }


def refit_metrics(archive, record_path):
    refit = read_json(record_path)["result"]
    stem = record_path.stem.removeprefix("refit_")
    checkpoint = archive / refit["checkpoint"]
    prediction = read_json(archive / "predictions" / (stem + ".json"))
    mask_archive = archive / prediction["path"]
    if sha256(checkpoint) != refit["sha256"] or refit["sha256"] != prediction["model_sha256"]:
        raise ValueError(f"Checkpoint digest mismatch in {stem}")
    if sha256(mask_archive) != prediction["prediction_sha256"]:
        raise ValueError(f"Prediction digest mismatch in {stem}")
    with np.load(mask_archive, allow_pickle=False) as masks:
        shape = tuple(int(dimension) for dimension in masks["shape"])
        count = int(np.prod(shape))
        valid = np.unpackbits(masks["valid"], count=count).reshape(shape).astype(bool)
        pred = np.unpackbits(masks["prediction"], count=count).reshape(shape).astype(bool) & valid
        truth = np.unpackbits(masks["target"], count=count).reshape(shape).astype(bool) & valid
        axes = (1, 2, 3)
        intersection = (truth & pred).sum(axis=axes)
        truth_count = truth.sum(axis=axes)
        pred_count = pred.sum(axis=axes)
        total = truth_count + pred_count
        union = total - intersection
        dice = np.divide(2 * intersection, total, out=np.ones(shape[0]), where=total > 0)
        iou = np.divide(intersection, union, out=np.ones(shape[0]), where=union > 0)
        np.testing.assert_allclose(dice, masks["dice"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(iou, masks["iou"], rtol=0, atol=1e-12)
        np.testing.assert_allclose([dice.mean(), iou.mean()], [prediction["dice"], prediction["iou"]],
                                   rtol=0, atol=1e-12)

    history = read_csv(checkpoint.with_suffix(".csv"))
    fields = ("train_loss", "train_dice", "val_loss", "val_dice", "val_iou")
    curves = {key: [float(row[key]) for row in history] for key in fields}
    if not all(np.isfinite(values).all() for values in curves.values()):
        raise ValueError(f"Nonfinite refit history in {stem}")
    if max(curves["val_dice"]) != refit["validation_dice"]:
        raise ValueError(f"Refit checkpoint validation Dice mismatch in {stem}")
    return {
        "track": refit["track"],
        "seed": refit["seed"],
        "parameters": refit["parameters"],
        "curves": curves,
        "test_images": shape[0],
        "test_dice": float(dice.mean()),
        "test_iou": float(iou.mean()),
        "empty_predicted_foregrounds": int((pred_count == 0).sum()),
        "empty_reference_foregrounds": int((truth_count == 0).sum()),
        "predicted_foreground_fraction": float(pred.sum() / valid.sum()),
        "reference_foreground_fraction": float(truth.sum() / valid.sum()),
        "dice_quantiles": np.quantile(dice, [0, .25, .5, .75, 1]).tolist(),
        "iou_quantiles": np.quantile(iou, [0, .25, .5, .75, 1]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("results/optimizer_campaign"))
    parser.add_argument("--output", type=Path, required=True, help="A new JSON file")
    args = parser.parse_args()
    searches = [replay(path) for path in sorted(args.archive.glob("ACO_*.json"))]
    refits = [refit_metrics(args.archive, path)
              for path in sorted(args.archive.glob("refit_ACO_*.json"))]
    if not searches or not refits:
        raise ValueError(f"Missing ACO searches or refits under {args.archive}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps({"searches": searches, "refits": refits}, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(report + "\n")
    print(f"Replayed {sum(row['queries'] for row in searches)} queries and audited {len(refits)} refits")


if __name__ == "__main__":
    main()
