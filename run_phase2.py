"""Run Phase 2 PSO sensitivity and paired segmentation error analysis."""
import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts._common import build_model, initialize
from src.dataset import OxfordPetBinaryDataset, prepare_data
from src.evaluate import load_checkpoint_model
from src.metrics import per_image_scores
from src.pso import ParticleSwarmOptimizer, bounds_from_config
from src.train import fit_model
from src.utils import set_seed, sha256_file

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/phase2"
SEEDS = (42, 137, 271)
ARMS = {"wide": (4, 2, 0.7, 1.5, 1.5),
        "deep": (2, 4, 0.7, 1.5, 1.5),
        "low_inertia": (2, 4, 0.35, 1.5, 1.5)}


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def sensitivity(config, data, device, smoke=False):
    # Use a fixed real-data subset for the low-cost study. Only RNG changes by seed.
    sample = random.Random(2026)
    train_ids = sorted(sample.sample(data.train_indices, 256 if not smoke else 16))
    val_ids = sorted(sample.sample(data.validation_indices, 128 if not smoke else 16))
    size = 64
    dataset = OxfordPetBinaryDataset(data.train_source, train_ids, size, augment=True)
    validation = DataLoader(OxfordPetBinaryDataset(data.train_source, val_ids, size), batch_size=16)
    study_config = copy.deepcopy(config)
    study_config["model"].update(encoder_channels=[8, 16, 32, 64], bottleneck_channels=128)
    all_runs = []
    for seed in (SEEDS[:1] if smoke else SEEDS):
        def objective(params, _index):
            set_seed(seed)
            loader = DataLoader(dataset, batch_size=16, shuffle=True,
                                generator=torch.Generator().manual_seed(seed))
            settings = config["training"]
            return fit_model(
                build_model(study_config, dropout=params["dropout"]),
                loader, validation, epochs=1 if smoke else 2, learning_rate=params["learning_rate"],
                weight_decay=params["weight_decay"], device=device,
                threshold=settings["prediction_threshold"], bce_weight=settings["bce_weight"],
                dice_weight=settings["dice_weight"],
            )["best_validation_dice"]

        for name, arm in ARMS.items():
            particles, rounds, inertia, cognitive, social = arm
            signature = dict(protocol=1, seed=seed, name=name, particles=particles,
                             rounds=rounds, inertia=inertia, cognitive=cognitive, social=social,
                             train_indices=train_ids, validation_indices=val_ids,
                             image_size=size, candidate_epochs=1 if smoke else 2,
                             config=study_config, torch_version=str(torch.__version__),
                             device=str(device), threads=torch.get_num_threads())
            path = OUT / f"{name}_{seed}.json"
            if not smoke and path.is_file():
                cached = json.loads(path.read_text(encoding="utf-8"))
                if cached["protocol"] == signature:
                    all_runs.append(cached)
                    continue
            optimizer = ParticleSwarmOptimizer(
                bounds_from_config(config), 2 if smoke else particles, 2 if smoke else rounds,
                inertia, cognitive, social, seed,
            )
            result = {"protocol": signature, **optimizer.optimize(objective)}
            if not smoke:
                save_json(path, result)
            all_runs.append(result)
            print(name, seed, result["best_candidate_validation_dice"], flush=True)
    return all_runs


def train_study_pair(config, data, device, runs):
    """Refit the winning study arm and an equally trained baseline for each seed."""
    arm = max(ARMS, key=lambda key: np.mean([
        run["best_candidate_validation_dice"] for run in runs if run["protocol"]["name"] == key
    ]))
    rows = []
    for run in (item for item in runs if item["protocol"]["name"] == arm):
        protocol = run["protocol"]
        seed = protocol["seed"]
        size = protocol["image_size"]
        train = OxfordPetBinaryDataset(data.train_source, protocol["train_indices"], size, augment=True)
        validation = DataLoader(OxfordPetBinaryDataset(
            data.train_source, protocol["validation_indices"], size), batch_size=16)
        settings = config["training"]
        baseline = dict(learning_rate=settings["learning_rate"],
                        weight_decay=settings["weight_decay"], dropout=config["model"]["dropout"])
        for name, params in (("baseline", baseline), ("pso", run["best_parameters"])):
            stem = f"refit_{name}_{seed}"
            checkpoint = OUT / (stem + ".pt")
            record = OUT / (stem + ".json")
            signature = {"protocol": protocol, "epochs": 4, "parameters": params}
            if checkpoint.is_file() and record.is_file():
                cached = json.loads(record.read_text(encoding="utf-8"))
                if cached["signature"] == signature and cached["sha256"] == sha256_file(checkpoint):
                    rows.append(cached["row"])
                    continue
            set_seed(seed)
            loader = DataLoader(train, batch_size=16, shuffle=True,
                                generator=torch.Generator().manual_seed(seed))
            summary = fit_model(
                build_model(protocol["config"], dropout=params["dropout"]), loader, validation,
                epochs=4, learning_rate=params["learning_rate"], weight_decay=params["weight_decay"],
                device=device, checkpoint_path=checkpoint, history_path=OUT / (stem + ".csv"),
                threshold=settings["prediction_threshold"], bce_weight=settings["bce_weight"],
                dice_weight=settings["dice_weight"],
            )
            load_checkpoint_model(checkpoint, device)
            row = {"model": name, "seed": seed, "arm": arm,
                   "dice": summary["best_validation_dice"], "iou": summary["best_validation_iou"],
                   "seconds": summary["training_seconds"], **params}
            save_json(record, {"signature": signature, "sha256": sha256_file(checkpoint), "row": row})
            rows.append(row)
    save_csv(OUT / "study_refits.csv", rows)


@torch.inference_mode()
def errors(data, config, device, evidence_root, metadata):
    models = {}
    for name, section in [("baseline", "baseline"), ("pso", "pso_final")]:
        checkpoint = evidence_root / "checkpoints" / f"{name}_best.pt"
        if sha256_file(checkpoint) != metadata[section]["checkpoint_sha256"]:
            raise RuntimeError(f"Checkpoint provenance mismatch: {name}")
        models[name], _ = load_checkpoint_model(checkpoint, device)

    loader = DataLoader(OxfordPetBinaryDataset(
        data.test_source, range(len(data.test_ids)), data.image_size), batch_size=data.batch_size)
    threshold = config["training"]["prediction_threshold"]
    rows = []
    for batch, (images, targets, masks) in enumerate(loader, 1):
        images, targets, masks = (item.to(device) for item in (images, targets, masks))
        valid = masks > 0
        actual = (targets > 0.5) & valid
        values = {"valid_pixels": valid.flatten(1).sum(1),
                  "foreground_pixels": actual.flatten(1).sum(1)}
        for name, model in models.items():
            logits = model(images)
            predicted = (logits.sigmoid() >= threshold) & valid
            dice, iou, _ = per_image_scores(logits, targets, masks, threshold=threshold)
            values.update({f"{name}_dice": dice, f"{name}_iou": iou,
                           f"{name}_fp": (predicted & ~actual).flatten(1).sum(1),
                           f"{name}_fn": (actual & ~predicted).flatten(1).sum(1)})
        matrix = zip(*(value.tolist() for value in values.values()))
        for metrics in matrix:
            row = dict(zip(values, metrics))
            row["id"] = data.test_ids[len(rows)]
            row["dice_delta"] = row["pso_dice"] - row["baseline_dice"]
            rows.append(row)
        if batch % 32 == 0 or batch == len(loader):
            print(f"Paired test inference: {len(rows)}/{len(data.test_ids)} images", flush=True)

    valid_rows = [row for row in rows if row["valid_pixels"]]
    assert len(valid_rows) == len(data.test_ids)
    for name in models:
        for metric in ("dice", "iou"):
            expected = metadata["test"]["models"][name][metric]
            measured = np.mean([r[f"{name}_{metric}"] for r in valid_rows])
            if abs(expected - measured) > 0.0001:
                raise RuntimeError(f"{name} {metric} does not reproduce: {measured} vs {expected}")
    save_csv(OUT / "paired_test.csv", rows)

    worst = sorted(range(len(rows)), key=lambda i: rows[i]["dice_delta"])
    weakest = sorted(range(len(rows)), key=lambda i: rows[i]["pso_dice"])
    examples = list(dict.fromkeys(worst[:3] + weakest[:3]))
    groups = [
        ("largest PSO regression", worst[:3]),
        ("lowest PSO Dice", weakest[:3]),
    ]
    save_csv(OUT / "failure_examples.csv", [
        {"group": label, **rows[i]} for label, indices in groups for i in indices
    ])
    figure, axes = plt.subplots(len(examples), 4, figsize=(9, 2.2 * len(examples)), squeeze=False,
                               layout="constrained")
    figure.suptitle("Held-out failure cases | gray = ignored trimap boundary")
    for index, grid in zip(examples, axes):
        image, target, mask = loader.dataset[index]
        # The input transform scales RGB to [0, 1].
        grid[0].imshow(image.permute(1, 2, 0).clamp(0, 1))
        grid[0].set_title(rows[index]["id"], fontsize=8)
        panels = [(target[0] > 0.5, "Target")]
        for name, model in models.items():
            prediction = model(image.unsqueeze(0).to(device)).sigmoid()[0, 0].cpu() >= threshold
            panels.append((prediction, f"{name} | Dice {rows[index][name + '_dice']:.3f}"))
        for axis, (panel, title) in zip(grid[1:], panels):
            axis.imshow(torch.where(mask[0].bool(), panel.float(), 0.5), cmap="gray", vmin=0, vmax=1)
            axis.set_title(title, fontsize=8)
        for axis in grid:
            axis.axis("off")
    save_figure(figure, "failure_examples")
    return rows


def save_figure(figure, name):
    for extension in ("png", "svg"):
        figure.savefig(OUT / f"{name}.{extension}", dpi=250)
    plt.close(figure)


def summarize(runs, rows, evidence_root):
    run_rows = []
    candidates = []
    for run in runs:
        protocol = run["protocol"]
        name, seed = protocol["name"], protocol["seed"]
        run_rows.append({"arm": name, "seed": seed, "particles": protocol["particles"],
                         "rounds": protocol["rounds"], "inertia": protocol["inertia"],
                         "best_dice": run["best_candidate_validation_dice"],
                         "best_fitness": 1 - run["best_candidate_validation_dice"],
                         "mean_candidate_fitness": np.mean([h["fitness"] for h in run["history"]]),
                         "seconds": run["search_seconds"], **run["best_parameters"]})
        candidates.extend({"arm": name, "seed": seed, **h} for h in run["history"])
    save_csv(OUT / "search_runs.csv", run_rows)
    save_csv(OUT / "candidates.csv", candidates)
    summary = []
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name in ARMS:
        subset = [run for run in runs if run["protocol"]["name"] == name]
        histories = np.array([[h["global_best_dice"] for h in run["history"]] for run in subset])
        times = [run["search_seconds"] for run in subset]
        axes[0].plot(range(1, 9), histories.mean(axis=0), marker="o", label=name)
        summary.append({"arm": name, "mean_best_dice": float(histories[:, -1].mean()),
                        "sd_best_dice": float(histories[:, -1].std(ddof=1)),
                        "mean_seconds": float(np.mean(times))})
    axes[0].set(title="PSO convergence across three seeds", xlabel="Candidate evaluations",
                ylabel="Mean best validation Dice", xticks=range(1, 9))
    axes[0].legend()
    axes[1].bar([r["arm"] for r in summary], [r["mean_best_dice"] for r in summary],
                yerr=[r["sd_best_dice"] for r in summary], capsize=4)
    axes[1].set(title="Validation sensitivity (mean ± sample SD)", ylabel="Best validation Dice",
                xlabel="PSO configuration")
    save_figure(figure, "search_study")
    save_csv(OUT / "search_summary.csv", summary)

    delta = np.array([row["dice_delta"] for row in rows])
    bins = []
    for lower, upper in [(0, .25), (.25, .5), (.5, .75), (.75, 1.01)]:
        group = [r for r in rows if lower <= r["foreground_pixels"] / r["valid_pixels"] < upper]
        if group:
            bins.append({"foreground_fraction_min": lower, "foreground_fraction_max_exclusive": upper,
                         "images": len(group), **{
                             f"mean_{metric}": float(np.mean([r[metric] for r in group]))
                             for metric in ("baseline_dice", "pso_dice", "baseline_fp", "baseline_fn",
                                            "pso_fp", "pso_fn", "dice_delta")}})
    save_csv(OUT / "foreground_groups.csv", bins)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].hist(delta, bins=40, color="#235889")
    axes[0].axvline(0, color="#a4333c", linestyle="--")
    axes[0].set(title="Paired held-out Dice changes", xlabel="PSO Dice − baseline Dice",
                ylabel="Images")
    comparison = list(csv.DictReader((evidence_root / "results/results.csv").open(encoding="utf-8")))
    for index, row in enumerate(r for r in comparison if r["split"] == "test"):
        pos = np.arange(2) + (index - .5) * .33
        scores = [float(row["dice"]), float(row["iou"])]
        bars = axes[1].bar(pos, scores, .33, label=row["model"])
        axes[1].bar_label(bars, fmt="%.3f", padding=2)
    axes[1].set(title="Full held-out comparison", ylabel="Mean per-image score",
                xticks=[0, 1], xticklabels=["Dice", "IoU"], ylim=(0, 1.04))
    axes[1].legend(loc="lower right")
    save_figure(figure, "test_comparison")
    save_json(OUT / "summary.json", {
        "images": len(rows), "improved": int((delta > 1e-9).sum()),
        "regressed": int((delta < -1e-9).sum()), "tied": int((abs(delta) <= 1e-9).sum()),
        "mean_dice_delta": float(delta.mean()),
        "dice_delta_quantiles_05_50_95": np.quantile(delta, [.05, .5, .95]).tolist(),
        "selected_study_arm": max(summary, key=lambda r: r["mean_best_dice"])["arm"],
        "study_seconds": sum(r["seconds"] for r in run_rows),
    })


def retrain(config_path, no_download):
    """Run the original full protocol in an isolated output directory."""
    import subprocess
    import sys

    evidence = OUT / "retrained"
    metadata = evidence / "results/experiment_metadata.json"
    # Each original CLI resolves these paths at import time from scripts._common.
    for module, completed_key in (("train_baseline", "baseline"), ("run_pso", "pso_final"),
                                  ("evaluate_models", "test"), ("generate_results", None)):
        existing = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else {}
        if completed_key and completed_key in existing:
            continue
        launcher = (
            "import sys,runpy; from pathlib import Path; import scripts._common as c; "
            "p=Path(sys.argv.pop(1)); c.RESULTS_DIR=p/'results'; "
            "c.CHECKPOINTS_DIR=p/'checkpoints'; c.FIGURES_DIR=p/'figures'; "
            "runpy.run_module(sys.argv.pop(1),run_name='__main__')"
        )
        flags = ["--config", str(config_path)] if config_path else []
        if no_download:
            flags.append("--no-download")
        if module == "generate_results":
            flags = []
        subprocess.run([sys.executable, "-c", launcher, str(evidence), f"scripts.{module}", *flags],
                       cwd=ROOT, check=True)
    return evidence


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-root", type=Path, help="External dataset directory for another copy")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--retrain", action="store_true", help="Reproduce full baseline and PSO training")
    parser.add_argument("--refit-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.retrain and (args.data_root or args.smoke):
        parser.error("--retrain uses the data root in the config and cannot be combined with --smoke")
    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    config, _, device = initialize(args.config)
    data_config = copy.deepcopy(config)
    if args.data_root:
        data_config["dataset"]["root"] = str(args.data_root.resolve())
    data = prepare_data(data_config, download=not args.no_download)
    if args.smoke:
        sensitivity(config, data, device, smoke=True)
        print("Smoke passed. No final results written.")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if args.retrain:
        previous = OUT / "retrained/results/experiment_metadata.json"
        if previous.exists():
            recorded = json.loads(previous.read_text(encoding="utf-8"))
            for stage in ("baseline", "pso_search", "pso_final"):
                if stage in recorded and recorded[stage]["config"] != config:
                    raise RuntimeError(f"Configuration changed since {stage}. Use fresh retrain outputs.")
    runs = sensitivity(config, data, device)
    train_study_pair(config, data, device, runs)
    if args.refit_only:
        return
    evidence = retrain(args.config, args.no_download) if args.retrain else ROOT
    if args.retrain:
        OUT = evidence / "results/phase2"
        OUT.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((evidence / "results/experiment_metadata.json").read_text(encoding="utf-8"))
    if any(metadata[section]["config"] != config for section in ("baseline", "pso_search", "pso_final")):
        raise RuntimeError("Config differs from the completed full experiment")
    data = prepare_data(data_config, download=False, include_test=True)
    rows = errors(data, config, device, evidence, metadata)
    summarize(runs, rows, evidence)
    if not args.retrain:
        from reports.build_phase2_report import main as build_report

        build_report()
    elapsed = time.perf_counter() - started
    print(f"Phase 2 outputs: {OUT} | elapsed {elapsed:.1f} s")


if __name__ == "__main__":
    main()
