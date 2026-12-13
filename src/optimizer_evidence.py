"""Final frozen evaluation, saved masks, paired comparisons, and report."""
import csv
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import OxfordPetBinaryDataset, prepare_data
from src.evaluate import load_checkpoint_model
from src.metrics import per_image_scores
from src.optimizers import REFERENCES, VARIANTS
from src.utils import sha256_file


def json_write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)


def csv_write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(figure, stem):
    for suffix in (".png", ".svg"):
        figure.savefig(stem.with_suffix(suffix), dpi=250, bbox_inches="tight")
    plt.close(figure)


@torch.inference_mode()
def predict(checkpoint, loader, device, threshold):
    model, _ = load_checkpoint_model(checkpoint, device)
    output = []
    started = time.perf_counter()
    for images, targets, valid in loader:
        logits = model(images.to(device))
        targets, valid = targets.to(device), valid.to(device)
        dice, iou, included = per_image_scores(logits, targets, valid, threshold=threshold)
        cls = logits.sigmoid() >= threshold
        actual = targets > .5
        good = valid > 0
        output.append((dice.cpu().numpy(), iou.cpu().numpy(), included.cpu().numpy(),
                       cls.cpu().numpy(), actual.cpu().numpy(), good.cpu().numpy()))
    return [np.concatenate(column) for column in zip(*output)], time.perf_counter() - started


def score_checkpoint(out, row, dataset, ids, device, threshold):
    checkpoint = out / row["checkpoint"]
    if sha256_file(checkpoint) != row["sha256"]:
        raise RuntimeError(f"Frozen checkpoint differs: {checkpoint}")
    prefix = out / "predictions" / checkpoint.stem
    masks = prefix.with_suffix(".npz")
    done = prefix.with_suffix(".json")
    if done.exists():
        result = json.loads(done.read_text(encoding="utf-8"))
        if result["model_sha256"] != row["sha256"] or not masks.exists():
            raise RuntimeError(f"Prediction provenance mismatch: {prefix}")
        if sha256_file(masks) != result["prediction_sha256"]:
            raise RuntimeError(f"Prediction checksum differs: {masks}")
        return result
    values, elapsed = predict(checkpoint, DataLoader(dataset, batch_size=16), device, threshold)
    dice, iou, included, prediction, actual, valid = values
    if not included.all():
        raise RuntimeError("An evaluation image has zero valid pixels")
    axis = (1, 2, 3)
    tp = (prediction & actual & valid).sum(axis=axis)
    fn = (~prediction & actual & valid).sum(axis=axis)
    fp = (prediction & ~actual & valid).sum(axis=axis)
    csv_write(prefix.with_suffix(".csv"), [
        {"sample_id": id_, "dice": float(d), "iou": float(j), "tp": int(t),
         "fp": int(f), "fn": int(n)} for id_, d, j, t, f, n in zip(ids, dice, iou, tp, fp, fn)
    ])
    np.savez_compressed(masks, ids=ids, dice=dice, iou=iou, shape=prediction.shape,
                        prediction=np.packbits(prediction), target=np.packbits(actual),
                        valid=np.packbits(valid))
    data = {"model_sha256": row["sha256"], "prediction_sha256": sha256_file(masks),
            "dice": float(dice.mean()), "iou": float(iou.mean()), "seconds": elapsed,
            "images": len(ids), "path": masks.relative_to(out).as_posix()}
    json_write(done, data)
    print(f"test {checkpoint.stem}: Dice {data['dice']:.4f}", flush=True)
    return data


def interval(array, comparisons):
    # Paired resampling uses the same seed indices and image indices for both models.
    rng = np.random.default_rng(7420)
    samples = np.empty(3000)
    for i in range(len(samples)):
        seeds = rng.integers(0, array.shape[0], array.shape[0])
        images = rng.integers(0, array.shape[1], array.shape[1])
        samples[i] = array[np.ix_(seeds, images)].mean()
    return np.quantile(samples, [.025 / comparisons, 1 - .025 / comparisons])


def labeled_groups(frozen):
    yield "FIXED", "baseline", frozen["baseline"]
    for method in frozen["methods"]:
        for track in ("equal", "extended"):
            yield method["method"], track, method[track]


def finish(out, config, device, frozen):
    if not (out / "frozen_selection.json").exists():
        raise RuntimeError("Missing frozen validation-selected checkpoints")
    (out / "predictions").mkdir(exist_ok=True)
    data = prepare_data(config, download=False, include_test=True)
    digest = hashlib.sha256()
    for image, target in zip(data.test_source._images, data.test_source._segs):
        for file in (image, target):
            digest.update(bytes.fromhex(sha256_file(file)))
    test_registration = {"freeze": sha256_file(out / "frozen_selection.json"),
                         "test_files_sha256": digest.hexdigest(), "images": len(data.test_ids)}
    test_path = out / "final_test_registration.json"
    if test_path.exists() and json.loads(test_path.read_text(encoding="utf-8")) != test_registration:
        raise RuntimeError("Final test data or frozen selection changed")
    if not test_path.exists():
        json_write(test_path, test_registration)
    dataset = OxfordPetBinaryDataset(data.test_source, range(len(data.test_ids)), 96)
    groups = {}
    for method, track, rows in labeled_groups(frozen):
        groups[method, track] = [
            {"training": row, "test": score_checkpoint(
                out, row, dataset, data.test_ids, device, config["training"]["prediction_threshold"]
            )} for row in rows
        ]
    arrays = {}
    for key, runs in groups.items():
        scores = []
        for row in runs:
            with np.load(out / row["test"]["path"]) as saved:
                scores.append(saved["dice"])
        arrays[key] = np.array(scores)
    comparison_count = 2 * (len(groups) - 2)
    test_rows = []
    for key, runs in groups.items():
        method, track = key
        dice = arrays[key]
        fixed = arrays["FIXED", "baseline"]
        random = arrays["RANDOM", track] if method != "FIXED" else arrays["RANDOM", "equal"]
        delta = dice - fixed
        against_random = dice - random
        low, high = interval(delta, comparison_count)
        random_low, random_high = interval(against_random, comparison_count)
        gain = float(delta.mean())
        if method == "FIXED":
            outcome = "reference"
        elif low >= .01:
            outcome = "demonstrated improvement over fixed"
        elif high < .01:
            outcome = "no demonstrated meaningful improvement over fixed"
        else:
            outcome = "inconclusive vs fixed"
        test_rows.append({"method": method, "track": track, "repeats": len(runs),
                          "mean_validation_dice": float(np.mean([r["training"]["validation_dice"] for r in runs])),
                          "test_dice": float(dice.mean()), "seed_sd_dice": float(dice.mean(axis=1).std(ddof=1)),
                          "test_iou": float(np.mean([r["test"]["iou"] for r in runs])),
                          "mean_inference_seconds": float(np.mean([r["test"]["seconds"] for r in runs])),
                          "delta_fixed": gain, "relative_fixed": gain / float(fixed.mean()) if fixed.mean() else None,
                          "delta_fixed_ci_low": float(low), "delta_fixed_ci_high": float(high),
                          "delta_random": float(against_random.mean()),
                          "delta_random_ci_low": float(random_low), "delta_random_ci_high": float(random_high),
                          "images_regressed_vs_fixed": int((delta.mean(axis=0) < -1e-9).sum()),
                          "outcome": outcome})
    csv_write(out / "leaderboard.csv", test_rows)
    run_rows = []
    for method in frozen["methods"]:
        for run in method["searches"]:
            row = {k: v for k, v in run.items() if k != "queries"}
            row["settings"] = json.dumps(row["settings"], sort_keys=True)
            row["params"] = json.dumps(row["params"], sort_keys=True)
            row["training_epochs"] = 2 * run["actual_fits"]
            run_rows.append(row)
    csv_write(out / "search_runs.csv", run_rows)
    figures(out, dataset, groups, arrays, frozen, test_rows)
    report(out)


def figures(out, dataset, groups, arrays, frozen, rows):
    r = [row for row in rows if row["track"] in ("baseline", "equal")]
    position = np.arange(len(r))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    axes[0].bar(position, [t["test_dice"] for t in r], yerr=[t["seed_sd_dice"] for t in r],
                capsize=3, color="#235889")
    axes[0].set(xticks=position, xticklabels=[t["method"] for t in r],
                xlabel="Search method", ylabel="Mean Dice (± seed SD)", title="Equal-budget test reassessment")
    axes[0].tick_params(axis="x", rotation=45)
    for method in frozen["methods"]:
        cohort = [run for run in method["searches"] if run["stage"] == "extended"]
        mean = np.mean([[q["best"] for q in run["queries"]] for run in cohort], axis=0)
        axes[1].plot(np.arange(1, len(mean) + 1), mean, label=method["method"])
    axes[1].set(xlabel="Objective queries per extension run", ylabel="Mean best proxy Dice",
                title="Extended search convergence")
    axes[1].legend(ncol=2, fontsize=7)
    save_plot(fig, out / "comparison")
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for method in frozen["methods"]:
        name = method["method"]
        equal = sum(run["candidate_seconds"] for run in method["searches"] if run["stage"] != "extended")
        extra = sum(run["candidate_seconds"] for run in method["searches"] if run["stage"] == "extended")
        scores = [next(row["test_dice"] for row in rows if row["method"] == name and row["track"] == t)
                  for t in ("equal", "extended")]
        ax.plot([equal, equal + extra], scores, marker="o", label=name)
    ax.set(xlabel="Recorded candidate evaluation time (seconds)", ylabel="Mean test Dice",
           title="Equal and extended search cost")
    ax.legend(ncol=3, fontsize=8)
    save_plot(fig, out / "cost_performance")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    for method in frozen["methods"]:
        name = method["method"]
        broad = [run for run in method["searches"] if run["stage"] == "broad"]
        # Broad records are emitted in registered configuration order, then seed order.
        repeats = len({run["seed"] for run in broad})
        cells = np.array([run["score"] for run in broad]).reshape(-1, repeats)
        axes[0].plot([0, 1, 2], cells.mean(axis=1), marker=".", label=name)
        axes[1].plot([204, 276], [method["equal_best_mean"], method["extended_best_mean"]],
                     marker=".", label=name)
    axes[0].set(title="Broad optimizer-control sensitivity", xticks=[0, 1, 2],
                xticklabels=["Reference", "Variant 1", "Variant 2"], ylabel="Mean best proxy Dice")
    axes[1].set(title="Additional search vs proxy validation performance",
                xlabel="Total objective queries per method", xticks=[204, 276],
                ylabel="Best configuration, mean proxy Dice")
    axes[1].legend(ncol=2, fontsize=8)
    save_plot(fig, out / "sensitivity_scaling")
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for (method, track), runs in groups.items():
        if track == "extended":
            continue
        histories = []
        for run in runs:
            history = (out / run["training"]["checkpoint"]).with_suffix(".csv")
            with history.open(encoding="utf-8") as stream:
                entries = list(csv.DictReader(stream))
            histories.append([[float(r["train_dice"]), float(r["val_dice"])] for r in entries])
        mean = np.mean(histories, axis=0)
        epochs = np.arange(1, len(mean) + 1)
        line, = ax.plot(epochs, mean[:, 1], label=method)
        ax.plot(epochs, mean[:, 0], color=line.get_color(), alpha=.4, linestyle="--")
    ax.set(title="Matched refits: train (dashed), validation (solid)",
           xlabel="Epoch", ylabel="Mean Dice across seeds")
    ax.legend(ncol=3, fontsize=8)
    save_plot(fig, out / "training_curves")
    baseline = arrays["FIXED", "baseline"]
    common = np.random.default_rng(310).choice(baseline.shape[1], 3, replace=False)
    def labels(path, indices):
        with np.load(path) as archived:
            shape = tuple(archived["shape"])
            return np.unpackbits(archived["prediction"], count=int(np.prod(shape))).reshape(shape)[indices, 0]
    for key, runs in groups.items():
        method, track = key
        if method == "FIXED":
            continue
        change = (arrays[key] - baseline).mean(axis=0)
        worst = int(np.argmin(change))
        indices = list(dict.fromkeys([*map(int, common), worst]))
        baseline_masks = labels(out / groups["FIXED", "baseline"][0]["test"]["path"], indices)
        model_masks = labels(out / runs[0]["test"]["path"], indices)
        fig, axes = plt.subplots(len(indices), 4, figsize=(9, 2.15 * len(indices)), squeeze=False,
                                 layout="constrained")
        fig.suptitle(f"{method} / {track} | first seed | last row includes largest mean Dice regression")
        for i, idx in enumerate(indices):
            image, target, valid = dataset[idx]
            rendered = [image.permute(1, 2, 0),
                        np.where(valid[0], target[0], .5),
                        np.where(valid[0], baseline_masks[i], .5),
                        np.where(valid[0], model_masks[i], .5)]
            for col, axis in enumerate(axes[i]):
                axis.imshow(rendered[col], cmap="gray", vmin=0, vmax=1)
                axis.set_title(("Input", "Target", "Fixed U-Net", method)[col], fontsize=8)
                axis.axis("off")
        save_plot(fig, out / f"predictions_{method}_{track}")


def report(out):
    from reports import _export_pdf as pdf

    with (out / "leaderboard.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    frozen = json.loads((out / "frozen_selection.json").read_text(encoding="utf-8"))
    text = """# Phase 2 - Eleven optimizers for U-Net pet segmentation

DSAI 403 | Project 08 | Oxford-IIIT Pet

## 1. Objective and baselines

The objective was to maximize foreground overlap with a common Compact U-Net and masked BCE + Dice loss. The fixed AdamW recipe and equal-budget random search are the primary references. The original full-size checkpoints remain separate historical evidence (test Dice 0.8084 baseline and 0.8547 PSO). The new campaign uses a narrower model and its own common training protocol.

## 2. Frozen protocol and limitations

All methods searched log learning rate, dropout and log weight decay under identical model bounds. Proxy training used 96 images and 96 disjoint development examples. Refits used the same 512 training and 640 additional validation examples for every method, with three independent training seeds. Three seeds balance CPU cost and coverage. Previously inspected Oxford official test images were accessed for this campaign only after freezing selection. The result is a reassessment, and a separate untouched dataset is still required for external confirmation. Average Dice is the primary metric, a gain of at least 0.01 is the practical threshold, and IoU and computational cost are secondary.

## 3. Methods and optimizer controls

"""
    for name, variant in VARIANTS.items():
        citation = f" [Primary source]({REFERENCES[name]})" if name in REFERENCES else ""
        text += f"{name} uses {variant}.{citation}\n\n"
    text += """## 4. Equal budget and additional search

Three broad control variants received 12 queries per seed, two focused variants received 16, and the separately reported extension received 24. For three seeds this gives 204 equal-budget and 72 additional queries per method. The control options are registered in protocol.json. Final configurations were chosen using development scores and a median-performing search seed, before frozen checkpoint evaluation. Repeated points inside a run can reuse exact compatible evaluations, so recorded fits may be fewer than queries. The study stops at fixed budgets, including one extension per method. The recorded eight-query plateau window is descriptive.

## 5. Results

| Method | Track | Val Dice | Test Dice | Seed SD | Test IoU | Dice gain vs fixed |
|---|---|---|---|---|---|---|
"""
    for row in rows:
        text += (f"| {row['method']} | {row['track']} | {float(row['mean_validation_dice']):.4f} | "
                 f"{float(row['test_dice']):.4f} | {float(row['seed_sd_dice']):.4f} | "
                 f"{float(row['test_iou']):.4f} | {100*float(row['delta_fixed']):+.2f} pp |\n")
    location = Path(__file__).resolve().parents[1] / "reports"
    relative = out.relative_to(location.parent).as_posix()
    text += (f"\n![Equal-budget performance and extension convergence](../{relative}/comparison.png)\n\n"
             f"![Performance against observed search cost](../{relative}/cost_performance.png)\n\n"
             f"![Optimizer control sensitivity and search budget scaling](../{relative}/sensitivity_scaling.png)\n\n"
             f"![Training and validation learning curves](../{relative}/training_curves.png)\n")
    text += "\n## 6. Configuration and compute\n\n"
    for method in frozen["methods"]:
        equal = method["equal"][0]["parameters"]
        extended = method["extended"][0]["parameters"]
        results = method["searches"]
        calls = sum(r["query_count"] for r in results)
        fits = sum(r["actual_fits"] for r in results)
        time_used = sum(r["candidate_seconds"] for r in results)
        text += f"{method['method']} used {calls} queries and {fits} actual fits in {time_used:.1f} candidate seconds. Equal model: {equal}. Extended model: {extended}.\n\n"
    text += "\n## 7. Results discussion and errors\n\n"
    text += ("Paired bounds in the leaderboard resample image and seed indices jointly, with a "
             "multiple-comparison adjustment. Three seeds limit precision. Best-score changes use "
             "percentage points. Regression counts use the mean paired change for each image. "
             "Per-image CSVs record Dice, IoU, true positives, false positives and false negatives. "
             "NPZ files store stable identifiers, foreground masks and valid pixels. Example panels "
             "include three fixed random cases and the largest paired regression. Photos are from "
             "[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) under CC BY-SA 4.0.\n\n")
    for row in rows:
        if row["track"] != "baseline":
            text += (f"{row['method']} ({row['track']}): {row['outcome']}; "
                     f"{row['images_regressed_vs_fixed']} images regressed vs fixed. "
                     f"Dice difference vs random {100*float(row['delta_random']):+.2f} points.\n\n")
    text += ("## 8. Reproduce\n\nInstall requirements in Python 3.11, prepare Oxford-IIIT Pet, "
             "then run python run_optimizer_campaign.py --no-download --resume. Use --algorithm NAME "
             "for one method or --report-only to rebuild this report. The full experiment protocol, "
             "convergence, and validation-selected parameters are saved as JSON.\n")
    (out / "Phase_2_Report.md").write_text(text.replace(f"../{relative}/", ""), encoding="utf-8")
    pdf.ROOT = location
    doc = pdf.ReportDoc(out / "Phase_2_Report.pdf", phase_label="Phase 2 optimizer campaign")
    doc.build(pdf.parse_markdown(text, phase1_diagrams=False))


def predict_file(checkpoint, source, output, *, device="cpu"):
    from PIL import Image
    from src.preprocessing import preprocess_pair

    with Image.open(source) as image:
        trimap = Image.new("L", image.size, 2)
        rgb, _, _ = preprocess_pair(image, trimap, 96)
    model, _ = load_checkpoint_model(checkpoint, device)
    with torch.inference_mode():
        prediction = (model(rgb[None].to(device)).sigmoid()[0, 0].cpu().numpy() >= .5).astype(np.uint8) * 255
    Image.fromarray(prediction).save(output)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Predict a binary 96 by 96 pet mask")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    predict_file(options.checkpoint, options.image, options.output)
