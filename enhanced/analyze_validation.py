"""Recompute selected-checkpoint predictions on the registered development pool."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from enhanced.experiment import ROOT, CachedDataset, atomic_json, csv_records, digest, lock, read_json
from enhanced.metrics import per_image_metrics
from enhanced.model import build_model
from src.dataset import OxfordPetBinaryDataset, prepare_data
from src.utils import select_device, sha256_file

METRICS = ("dice", "iou", "precision", "recall", "boundary_f1", "boundary_precision", "boundary_recall")
INPUT_FILES = ("protocol.json", "selection.json", "completed.json", "validation_leaderboard.csv",
               "validation_per_seed.csv", "search.csv", "promotion.csv")


def fixed_panel(ids, fractions):
    """Pick the median foreground-area example from each area quartile."""
    if len(ids) != len(fractions) or len(ids) < 4:
        raise ValueError("A fixed panel requires four or more labeled development examples.")
    ordered = sorted(range(len(ids)), key=lambda i: (fractions[i], ids[i]))
    return [ordered[(2 * quartile + 1) * len(ordered) // 8] for quartile in range(4)]


def score_batch(logits, labels, valid, ids, threshold):
    """Return valid-pixel image metrics, counts and the valid-pixel prediction masks."""
    if logits.shape[0] != len(ids) or logits.shape[1] != 1:
        raise ValueError("Expected one sample ID and one binary-logit channel per image.")
    usable = valid > 0
    if not torch.isfinite(logits[usable]).all():
        raise ValueError("Non-finite logits on labeled validation pixels.")
    metrics = per_image_metrics(logits, labels, valid, threshold=threshold)
    prediction = (logits.sigmoid() >= threshold) & usable
    target = (labels > 0.5) & usable
    counts = {
        "valid_pixels": usable,
        "tp": prediction & target,
        "fp": prediction & ~target,
        "fn": ~prediction & target,
    }
    count_arrays = {key: values.flatten(1).sum(1).tolist() for key, values in counts.items()}
    values = {key: vector.tolist() for key, vector in metrics.items()}
    rows = []
    for i, identifier in enumerate(ids):
        row = {"sample_id": identifier, **{key: counts[i] for key, counts in count_arrays.items()}}
        row.update({key: values[key][i] if values["boundary_included" if key.startswith("boundary") else "included"][i]
                    else None for key in METRICS})
        valid_count = row["valid_pixels"]
        row["predicted_foreground_fraction"] = (row["tp"] + row["fp"]) / valid_count if valid_count else None
        row["target_foreground_fraction"] = (row["tp"] + row["fn"]) / valid_count if valid_count else None
        rows.append(row)
    return rows, prediction[:, 0].cpu().numpy()


def _registry(run):
    protocol = read_json(run / "protocol.json")
    signature = protocol["sha256"]
    verified_signature = digest({key: value for key, value in protocol.items() if key != "sha256"})
    selection = read_json(run / "selection.json")
    complete = read_json(run / "completed.json")
    if (signature != verified_signature or selection["protocol"] != signature or complete["protocol"] != signature
            or complete["selection_sha256"] != sha256_file(run / "selection.json")
            or not selection.get("frozen_before_refits")
            or selection.get("test_access") is not False or complete.get("test_access") is not False):
        raise ValueError("Protocol, frozen selection, or completion record does not match.")
    if protocol["profile"]["dataset"] != "Oxford-IIIT Pet":
        raise ValueError("This analysis requires a completed Oxford-IIIT Pet development run.")
    for path in ("enhanced/model.py", "src/dataset.py", "src/preprocessing.py", "src/unet.py"):
        if protocol["code"].get(path) != sha256_file(ROOT / path):
            raise ValueError(f"Inference source differs from the registered code for {path}.")

    methods = ["FIXED", *protocol["profile"]["methods"]]
    if set(methods) != set(complete["methods"]) or set(methods) != set(selection["configurations"]):
        raise ValueError("Completed methods do not match registered cohorts.")
    seeds = protocol["profile"]["refit_seeds"]
    records = {}
    for method in methods:
        for seed in seeds:
            relative = f"refit/{method}/{seed}/best.pt"
            checkpoint = run / relative
            record = read_json(checkpoint.with_name("summary.json"))
            if (record["checkpoint_path"] != relative or record["seed"] != seed
                    or record["parameters"] != selection["configurations"][method]
                    or record["checkpoint_sha256"] != complete["checkpoints"].get(relative)
                    or sha256_file(checkpoint) != record["checkpoint_sha256"]):
                raise ValueError(f"Invalid or modified refit for {method}/{seed}.")
            records[method, seed] = record
    if len(records) != len(complete["checkpoints"]):
        raise ValueError("Completed checkpoints differ from the registered matrix.")
    return protocol, methods, seeds, records


def _registered_pool(protocol, data_root):
    config = read_json(ROOT / "enhanced/configs/phase1.json")
    config["dataset"]["root"] = str(data_root.resolve())
    with TemporaryDirectory(prefix="nic-validation-analysis-") as directory:
        data = prepare_data(config, download=False, include_test=False, project_root=Path(directory))
    source = data.train_source
    id_to_index = {path.stem: i for i, path in enumerate(source._images)}
    holdout = set(data.validation_ids)
    all_train = set(data.train_ids)
    chosen = set()
    for section in protocol["splits"].values():
        train, validation = section["train"], section["validation"]
        if (not set(train) <= all_train or not set(validation) <= holdout
                or len(train) != len(set(train)) or len(validation) != len(set(validation))):
            raise ValueError("Registered IDs differ from the official development partition.")
        chosen.update(id_to_index[sample_id] for sample_id in (*train, *validation))
    checksum = hashlib.sha256()
    for i in sorted(chosen):
        for path in (source._images[i], source._segs[i]):
            checksum.update(bytes.fromhex(sha256_file(path)))
    if checksum.hexdigest() != protocol["data_sha256"]:
        raise ValueError("Development image or trimap bytes differ from the frozen protocol.")

    identifiers = protocol["splits"]["refit"]["validation"]
    level = protocol["profile"]["refit"]
    if len(identifiers) != level["validation"]:
        raise ValueError("Refit validation count differs from the protocol.")
    indices = [id_to_index[value] for value in identifiers]
    dataset = CachedDataset(OxfordPetBinaryDataset(source, indices, level["resolution"], augment=False), False)
    return identifiers, dataset


def _infer(run, output, protocol, methods, seeds, records, ids, dataset, panel, panel_seed, device):
    loader = DataLoader(dataset, batch_size=protocol["profile"]["refit"]["batch"], shuffle=False)
    threshold = protocol["threshold"]
    panel_set = set(panel)
    predictions = {}
    all_rows = []
    summaries = []
    for method in methods:
        for seed in seeds:
            record = records[method, seed]
            checkpoint = run / record["checkpoint_path"]
            model = build_model(**record["model"]).to(device)
            state = torch.load(checkpoint, map_location=device, weights_only=True)
            model.load_state_dict(state["model_state_dict"])
            model.eval()
            rows = []
            panel_predictions = {}
            start = time.perf_counter()
            with torch.inference_mode():
                for images, labels, valid in loader:
                    offset = len(rows)
                    logits = model(images.to(device))
                    entries, masks = score_batch(
                        logits, labels.to(device), valid.to(device),
                        ids[offset:offset + len(images)], threshold,
                    )
                    rows.extend(entries)
                    if seed == panel_seed:
                        for index in panel_set.intersection(range(offset, offset + len(entries))):
                            panel_predictions[index] = masks[index - offset]
            seconds = time.perf_counter() - start
            means = {}
            for metric in (*METRICS, "predicted_foreground_fraction", "target_foreground_fraction"):
                values = [row[metric] for row in rows if row[metric] is not None]
                means[metric] = math.fsum(values) / len(values) if values else None
            if not math.isclose(means["dice"], record["best_validation_dice"], abs_tol=1e-5):
                raise RuntimeError(f"Recomputed validation Dice differs from the selected history for {method}/{seed}.")
            if not math.isclose(means["iou"], record["best_validation_iou"], abs_tol=1e-5):
                raise RuntimeError(f"Recomputed validation IoU differs from the selected history for {method}/{seed}.")
            summaries.append({
                "method": method, "seed": seed, **means,
                "validation_images": sum(row["dice"] is not None for row in rows),
                "boundary_eligible_images": sum(row["boundary_f1"] is not None for row in rows),
                "prediction_and_scoring_seconds": seconds,
            })
            all_rows.extend({"method": method, "seed": seed, **row} for row in rows)
            if seed == panel_seed:
                predictions[method] = [panel_predictions[index] for index in panel]
            print(f"Development validation {method}/{seed}: Dice {means['dice']:.4f}", flush=True)
    csv_records(output / "validation_per_image.csv", all_rows)
    csv_records(output / "validation_inference_per_seed.csv", summaries)
    return pd.DataFrame(all_rows), predictions


def _save(output, name, figure):
    figure.savefig(output / f"{name}.png", dpi=230, bbox_inches="tight")
    figure.savefig(output / f"{name}.pdf", dpi=180, bbox_inches="tight")
    plt.close(figure)


def _panels(output, dataset, ids, panel, predictions, seed, threshold):
    rgb = [dataset[i][0].permute(1, 2, 0).numpy() for i in panel]
    target = [dataset[i][1][0].numpy() > 0.5 for i in panel]
    valid = [dataset[i][2][0].numpy() > 0 for i in panel]
    titles = ("Image", "Trimap target", *predictions)
    panel_ids = [ids[i] for i in panel]
    np.savez_compressed(
        output / "fixed_panel_masks.npz", sample_ids=panel_ids, target=np.stack(target),
        valid=np.stack(valid), methods=list(predictions),
        prediction=np.stack([np.stack(masks) for masks in predictions.values()]),
    )
    fp_color = np.array([0.93, 0.22, 0.17])
    fn_color = np.array([0.16, 0.78, 0.93])
    for overlay in (False, True):
        fig, axes = plt.subplots(
            len(panel), len(titles), figsize=(1.13 * len(titles), 1.25 * len(panel) + .42),
            squeeze=False, gridspec_kw={"wspace": 0.06, "hspace": .14},
        )
        fig.suptitle(
            f"Oxford-IIIT Pet development validation | refit seed {seed} | threshold {threshold:g}",
            fontsize=13, y=.985,
        )
        for row, identifier in enumerate(panel_ids):
            display_ids = identifier.rsplit("_", 1)
            axes[row, 0].imshow(rgb[row])
            axes[row, 0].set_ylabel("\n".join(display_ids), size=7, rotation=0, ha="right", va="center")
            axes[row, 1].imshow(np.where(valid[row], target[row], .5), vmin=0, vmax=1, cmap="gray")
            for col, method in enumerate(predictions, start=2):
                predicted = predictions[method][row]
                if overlay:
                    image = rgb[row].copy()
                    fp = valid[row] & predicted & ~target[row]
                    fn = valid[row] & ~predicted & target[row]
                    image[fp] = .26 * image[fp] + .74 * fp_color
                    image[fn] = .26 * image[fn] + .74 * fn_color
                    axes[row, col].imshow(image)
                else:
                    axes[row, col].imshow(np.where(valid[row], predicted, .5), vmin=0, vmax=1, cmap="gray")
        for col, axis in enumerate(axes[0]):
            axis.set_title(titles[col], fontsize=8)
        for axis in axes.ravel():
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        if overlay:
            fig.legend(handles=[Patch(color=fp_color, label="False positive"),
                                Patch(color=fn_color, label="False negative")],
                       loc="lower center", ncol=2, frameon=False, fontsize=9)
        else:
            fig.text(.5, .04, "White = foreground   Black = background   Gray = ignored trimap pixels",
                     ha="center", fontsize=9)
        fig.subplots_adjust(top=.87, bottom=.1, left=.09, right=.995)
        _save(output, "segmentation_errors" if overlay else "segmentation_masks", fig)


def _paired_cases(output, images, methods):
    paired = images.groupby(["method", "sample_id"], sort=True)["dice"].mean().unstack("method")
    cases = []
    for method in methods:
        if method == "FIXED":
            continue
        changes = (paired[method] - paired["FIXED"]).dropna().sort_values(kind="stable")
        if changes.empty:
            continue
        entries = {"largest_loss": changes.index[0], "median_change": changes.index[len(changes) // 2],
                   "largest_gain": changes.index[-1]}
        for label, sample in entries.items():
            cases.append({
                "method": method, "case": label, "sample_id": sample,
                "mean_fixed_dice": float(paired.at[sample, "FIXED"]),
                "mean_method_dice": float(paired.at[sample, method]),
                "mean_delta": float(changes.at[sample]),
            })
    if cases:
        csv_records(output / "paired_cases.csv", cases)


def _plots(run, output, images, methods):
    leaderboard = pd.read_csv(run / "validation_leaderboard.csv").sort_values("mean_dice")
    method_colors = {method: plt.get_cmap("tab20")(i) for i, method in enumerate(methods)}
    method_colors["FIXED"] = "#404040"
    method_colors["RANDOM"] = "#9b6a29"
    colors = leaderboard["method"].map(method_colors).tolist()
    y = np.arange(len(leaderboard))
    fig, (overlap, distributions) = plt.subplots(
        1, 2, figsize=(11.2, 6.1), layout="constrained", sharey=True,
    )
    overlap.scatter(leaderboard["mean_iou"], y, marker="^", color=colors, s=23, zorder=4, label="Mean IoU")
    for position, (_, row) in enumerate(leaderboard.iterrows()):
        overlap.errorbar(
            row["mean_dice"], position + .16, xerr=0 if pd.isna(row["sd_dice"]) else row["sd_dice"],
            color=colors[position], fmt="o", ms=4, capsize=2, zorder=3,
            label="Mean Dice and seed SD" if position == 0 else None,
        )
    overlap.set(yticks=y, yticklabels=leaderboard["method"], xlim=(0, 1),
                xlabel="Overlap score", title="Selected refits across matched seeds")
    overlap.legend(loc="lower right", frameon=False, fontsize=8)
    per_image = images.groupby(["method", "sample_id"], sort=True)["dice"].mean()
    by_method = [per_image.loc[method].dropna().to_numpy() for method in leaderboard["method"]]
    distributions.boxplot(by_method, positions=y, vert=False, manage_ticks=False,
                          showfliers=False, widths=.54, medianprops={"color": "#145e80"})
    distributions.set(xlim=(0, 1), xlabel="Per-image Dice averaged across seeds",
                      title="Distribution across development images")
    for axis in (overlap, distributions):
        axis.grid(axis="x", alpha=.25)
        axis.spines[["right", "top"]].set_visible(False)
    _save(output, "validation_comparison", fig)

    search = pd.read_csv(run / "search.csv")
    promotion = pd.read_csv(run / "promotion.csv")
    proxy_column = "proxy_cohort_dice" if "proxy_cohort_dice" in promotion else "proxy_dice"
    proxy_label = "Mean proxy Dice" if proxy_column == "proxy_cohort_dice" else "Archived proxy Dice"
    fig, (convergence, transfer, cost) = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    for method, group in search.groupby("method", sort=False):
        traces = []
        for row in group.itertuples():
            summary = read_json(run / "search" / method / str(row.variant) / str(row.seed) / "summary.json")
            traces.append([query["best"] for query in summary["queries"]])
        curve = np.asarray(traces).mean(axis=0)
        color = method_colors[method]
        convergence.plot(np.arange(1, len(curve) + 1), curve, label=method, color=color, linewidth=1.35)
        cohort = promotion[promotion["method"] == method]
        transfer.scatter(cohort[proxy_column], cohort["promotion_dice"], color=color, s=30, alpha=.85)
        model_row = leaderboard[leaderboard["method"] == method].iloc[0]
        cost.scatter(group["candidate_seconds"].sum(), model_row["mean_dice"], color=color, s=31)
    convergence.set(xlabel="Objective queries per cohort run", ylabel="Mean best-so-far Dice",
                    title="Proxy optimization")
    transfer.set(xlim=(0, 1), ylim=(0, 1), xlabel=proxy_label, ylabel="Promotion Dice",
                 title="Ranking transfer across fidelities")
    cost.set(xlabel="Proxy candidate runtime (s)", ylabel="Mean refit validation Dice",
             title="Proxy cost and refit score")
    convergence.legend(loc="lower right", ncol=2, fontsize=7, frameon=False)
    for axis in (convergence, transfer, cost):
        axis.grid(alpha=.22)
        axis.spines[["right", "top"]].set_visible(False)
    _save(output, "search_and_promotion", fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed enhanced experiment folder.")
    parser.add_argument("--output", type=Path, help="Analysis folder, default RUN/validation_analysis.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--panel-seed", type=int, default=501)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Threads must be positive.")
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    if args.device == "cuda" and device.type != "cuda":
        parser.error("CUDA was requested and is unavailable.")
    run = args.run.resolve()
    output = (args.output or run / "validation_analysis").resolve()
    protected = (
        *(ROOT / name for name in ("results", "checkpoints", "data", "splits", "reports", "enhanced/archive")),
        *(run / name for name in ("refit", "promote", "search", "splits", "test")),
    )
    if output == run or any(output.is_relative_to(path) for path in protected):
        parser.error("Use a dedicated analysis folder outside protocol, refit, test, and historical evidence paths.")
    protocol, methods, seeds, records = _registry(run)
    if args.panel_seed not in seeds:
        parser.error("Panel seed must be registered as a refit seed.")

    ids, dataset = _registered_pool(protocol, args.data_root)
    valid_values = {
        i: float(((sample[1] > .5) & (sample[2] > 0)).sum() / (sample[2] > 0).sum())
        for i, sample in enumerate(dataset) if bool((sample[2] > 0).any())
    }
    labeled = list(valid_values)
    panel = [labeled[i] for i in fixed_panel([ids[i] for i in labeled], list(valid_values.values()))]
    with lock(output):
        manifest = {
            "scope": "official trainval, registered refit validation subset",
            "official_test_access": False,
            "registered_protocol_sha256": protocol["sha256"],
            "input_sha256": {name: sha256_file(run / name) for name in INPUT_FILES},
            "analysis_code_sha256": sha256_file(Path(__file__)),
            "metric_code_sha256": sha256_file(ROOT / "enhanced/metrics.py"),
            "panel_rule": "Midpoint of each area quartile under valid ground-truth foreground fraction, ties by ID.",
            "panel_seed": args.panel_seed,
            "panel_ids": [ids[i] for i in panel],
            "threshold": protocol["threshold"], "boundary_tolerance_pixels": 2,
            "device": str(device), "threads": args.threads,
        }
        if (output / "analysis_manifest.json").is_file() and read_json(output / "analysis_manifest.json") != manifest:
            raise ValueError("Analysis inputs changed. Use a new output directory.")
        atomic_json(output / "analysis_manifest.json", manifest)
        images, predictions = _infer(run, output, protocol, methods, seeds, records, ids, dataset,
                                     panel, args.panel_seed, device)
        _panels(output, dataset, ids, panel, predictions, args.panel_seed, protocol["threshold"])
        _paired_cases(output, images, methods)
        _plots(run, output, images, methods)
        files = sorted(path for path in output.iterdir() if path.is_file()
                       and path.name not in {"running.lock", "analysis_checksums.json"})
        atomic_json(output / "analysis_checksums.json", {path.name: sha256_file(path) for path in files})
    print(f"Validation-only evidence saved to {output}", flush=True)


if __name__ == "__main__":
    main()
