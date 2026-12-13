"""Matched, validation-only ablations of the enhancement controls."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import platform
import random
import statistics
import time

import numpy as np
from PIL import __version__ as pillow_version
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision

from enhanced.experiment import (
    ROOT, CachedDataset, atomic_json, csv_records, lock, paired_summary,
    read_json, register, subset,
)
from enhanced.metrics import per_image_metrics
from enhanced.model import build_model, segmentation_loss
from src.dataset import OxfordPetBinaryDataset, prepare_data
from src.utils import select_device, set_seed, sha256_file

ARMS = {
    "fixed": {"reference": None},
    "batch_norm": {"reference": "fixed", "model": {"architecture": "plain", "normalization": "batch"}},
    "group_norm": {"reference": "fixed", "model": {"architecture": "plain", "normalization": "group"}},
    "residual": {"reference": "group_norm", "model": {"architecture": "residual", "normalization": "group"}},
    "focal": {"reference": "fixed", "loss": "focal"},
    "cosine": {"reference": "fixed", "scheduler": "cosine"},
    "wider": {"reference": "fixed", "doubled": "base_channels"},
    "higher_resolution": {"reference": "fixed", "doubled": "resolution"},
    "more_data": {"reference": "fixed", "doubled": "train"},
    "more_epochs": {"reference": "fixed", "doubled": "epochs"},
    "no_flip": {"reference": "fixed", "augment": False},
}
DEFAULT_ARMS = tuple(ARMS)[:6]
VALIDATION_OFFSET = 384
TRAIN_ORDER_SEED = 2319
VALIDATION_ORDER_SEED = 24601
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
MIN_COSINE_RATE = LEARNING_RATE / 10


def compile_arms(args):
    if len(set(args.arms)) != len(args.arms) or "fixed" not in args.arms:
        raise ValueError("Arms must be unique and include fixed.")
    base = {
        "train": args.train,
        "validation": args.validation,
        "resolution": args.resolution,
        "epochs": args.epochs,
        "batch": args.batch,
        "model": {"architecture": "historical", "base_channels": args.base_channels},
        "loss": "bce_dice",
        "scheduler": "constant",
        "augment": True,
    }
    arms = {}
    for name in args.arms:
        settings = ARMS[name]
        reference = settings["reference"]
        if reference is not None and reference not in args.arms:
            raise ValueError(f"{name} requires {reference} with the same seed and dataset.")
        arm = base | {key: value for key, value in settings.items()
                      if key not in {"reference", "model", "doubled"}}
        arm["model"] = base["model"] | settings.get("model", {})
        doubled = settings.get("doubled")
        if doubled == "base_channels":
            arm["model"][doubled] *= 2
        elif doubled is not None:
            arm[doubled] *= 2
        arms[name] = arm
    return arms


class _PairedHorizontalFlip(Dataset):
    """One per-arm generator decouples augmentation from model RNG use."""

    def __init__(self, source, seed):
        self.source = source
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        sample = self.source[index]
        if torch.rand((), generator=self.generator) < 0.5:
            return tuple(tensor.flip(-1) for tensor in sample)
        return sample


def _train_epoch(model, loader, optimizer, device, kind):
    model.train()
    losses = images = 0
    for data in loader:
        inputs, targets, valid = (tensor.to(device) for tensor in data)
        count = int((valid > 0).flatten(1).any(dim=1).sum())
        if count == 0:
            continue
        optimizer.zero_grad(set_to_none=True)
        loss = segmentation_loss(model(inputs), targets, valid, kind=kind)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")
        loss.backward()
        optimizer.step()
        losses += float(loss.detach()) * count
        images += count
    if not images:
        raise ValueError("No training images with labeled pixels.")
    return losses / images


@torch.inference_mode()
def _validation(model, loader, device, kind):
    model.eval()
    scores = {key: 0.0 for key in ("loss", "objective_loss", "dice", "iou", "precision", "recall")}
    boundary = {key: 0.0 for key in ("boundary_f1", "boundary_precision", "boundary_recall")}
    n_images = n_edges = 0
    for data in loader:
        inputs, targets, valid = (tensor.to(device) for tensor in data)
        logits = model(inputs)
        result = per_image_metrics(logits, targets, valid)
        included, edge_included = result["included"], result["boundary_included"]
        count = int(included.sum())
        if count == 0:
            continue
        if not torch.isfinite(logits[valid > 0]).all():
            raise RuntimeError("Non-finite validation logits on labeled pixels.")
        common_loss = segmentation_loss(logits, targets, valid)
        objective_loss = (
            common_loss if kind == "bce_dice"
            else segmentation_loss(logits, targets, valid, kind=kind)
        )
        scores["loss"] += float(common_loss) * count
        scores["objective_loss"] += float(objective_loss) * count
        for key in ("dice", "iou", "precision", "recall"):
            scores[key] += float(result[key][included].sum())
        for key in boundary:
            boundary[key] += float(result[key][edge_included].sum())
        n_images += count
        n_edges += int(edge_included.sum())
    if not n_images:
        raise ValueError("No validation images with labeled pixels.")
    return {
        **{key: value / n_images for key, value in scores.items()},
        **{key: value / n_edges if n_edges else None for key, value in boundary.items()},
        "valid_images": n_images,
        "boundary_valid_images": n_edges,
    }


def _fit(arm, seed, views, device, destination):
    directory = destination.parent
    checkpoint = directory / "best.pt"
    history = directory / "history.csv"
    if destination.is_file():
        prior = read_json(destination)
        if sha256_file(checkpoint) != prior["checkpoint_sha256"] or sha256_file(history) != prior["history_sha256"]:
            raise RuntimeError(f"Evidence changed for completed run {destination}.")
        return prior
    directory.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train, val = views
    if arm["augment"]:
        train = _PairedHorizontalFlip(train, seed + 10_000)
    train = DataLoader(train, batch_size=arm["batch"], shuffle=True,
                       generator=torch.Generator().manual_seed(seed))
    val = DataLoader(val, batch_size=arm["batch"])
    model = build_model(**arm["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=arm["epochs"], eta_min=MIN_COSINE_RATE)
        if arm["scheduler"] == "cosine" else None
    )

    started = time.perf_counter()
    rows = []
    best = None
    for epoch in range(1, arm["epochs"] + 1):
        epoch_started = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss = _train_epoch(model, train, optimizer, device, arm["loss"])
        metrics = _validation(model, val, device, arm["loss"])
        row = {
            "epoch": epoch, "learning_rate": learning_rate, "train_objective_loss": train_loss,
            **{f"val_{key}": value for key, value in metrics.items()},
            "epoch_seconds": time.perf_counter() - epoch_started,
        }
        rows.append(row)
        if best is None or row["val_dice"] > best["val_dice"]:
            best = row
            pending = checkpoint.with_suffix(".tmp")
            torch.save({"model_state_dict": model.state_dict(), "model": arm["model"],
                        "epoch": epoch, "seed": seed, "validation": metrics}, pending)
            pending.replace(checkpoint)
        csv_records(history, rows)
        if scheduler is not None:
            scheduler.step()

    result = {
        "seed": seed, **best, "training_seconds": time.perf_counter() - started,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_sha256": sha256_file(checkpoint), "history_sha256": sha256_file(history),
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
    atomic_json(destination, result)
    return result


def _prepare(args, arms, output, device):
    config = read_json(ROOT / "enhanced/configs/phase1.json")
    config["dataset"]["root"] = str(args.data_root.resolve())
    data = prepare_data(config, download=False, include_test=False, project_root=output)
    validation_order = list(data.validation_indices)
    random.Random(VALIDATION_ORDER_SEED).shuffle(validation_order)
    validation = sorted(validation_order[VALIDATION_OFFSET:VALIDATION_OFFSET + args.validation])
    if len(validation) != args.validation:
        raise ValueError("Not enough development validation examples in the ablation pool.")
    source = data.train_source
    training_order = random.Random(TRAIN_ORDER_SEED).sample(list(data.train_indices), len(data.train_indices))
    sizes = {arm["train"] for arm in arms.values()}
    if max(sizes) > len(training_order):
        raise ValueError("Training budget exceeds the size of the development training split.")
    train = {size: sorted(training_order[:size]) for size in sizes}
    chosen = sorted({*validation, *train[max(sizes)]})
    digest = hashlib.sha256()
    for index in chosen:
        for path in (source._images[index], source._segs[index]):
            digest.update(bytes.fromhex(sha256_file(path)))
    paths = (
        "enhanced/ablate.py", "enhanced/experiment.py", "enhanced/model.py", "enhanced/metrics.py",
        "src/dataset.py", "src/preprocessing.py", "src/losses.py", "src/unet.py", "src/utils.py",
    )
    manifest = {
        "dataset": "Oxford-IIIT Pet official trainval",
        "test_access": False,
        "data_sha256": digest.hexdigest(),
        "code": {path: sha256_file(ROOT / path) for path in paths},
        "seed_policy": {"fit_seeds": args.seeds, "train_order": TRAIN_ORDER_SEED,
                        "validation_order": VALIDATION_ORDER_SEED,
                        "validation_offset": VALIDATION_OFFSET},
        "splits": {"train": {str(size): [source._images[i].stem for i in ids]
                             for size, ids in train.items()},
                   "validation": [source._images[i].stem for i in validation]},
        "arms": arms,
        "comparators": {arm: ARMS[arm]["reference"] for arm in arms},
        "training": {"optimizer": "AdamW", "learning_rate": LEARNING_RATE,
                     "weight_decay": WEIGHT_DECAY, "bce_weight": 0.5,
                     "min_cosine_rate": MIN_COSINE_RATE},
        "evaluation": {"threshold": 0.5, "boundary_tolerance": 2,
                       "checkpoint_rule": "earliest epoch at maximum mean valid-image validation Dice",
                       "common_validation_loss": "masked BCE plus soft Dice, equal weights"},
        "environment": {"python": platform.python_version(), "system": platform.platform(),
                        "processor": platform.processor(), "torch": str(torch.__version__),
                        "torchvision": str(torchvision.__version__), "pillow": pillow_version,
                        "numpy": np.__version__, "device": str(device), "threads": args.threads},
    }
    register(output, manifest)
    return source, train, validation


def _summarize(arms, records):
    rows = []
    for name, arm in arms.items():
        observations = records[name]
        reference = ARMS[name]["reference"]
        paired = paired_summary([
            run["val_dice"] - baseline["val_dice"]
            for run, baseline in zip(observations, records[reference])
        ]) if reference else {}
        boundary = [row["val_boundary_f1"] for row in observations if row["val_boundary_f1"] is not None]
        rows.append({
            "arm": name, "reference_arm": reference, "seeds": len(observations),
            "train_images": arm["train"], "resolution": arm["resolution"], "epochs": arm["epochs"],
            "parameters": observations[0]["model_parameters"],
            "mean_validation_dice": statistics.mean(row["val_dice"] for row in observations),
            "sd_validation_dice": statistics.stdev(row["val_dice"] for row in observations) if len(observations) > 1 else None,
            "mean_validation_iou": statistics.mean(row["val_iou"] for row in observations),
            "mean_validation_bce_dice": statistics.mean(row["val_loss"] for row in observations),
            "mean_validation_boundary_f1": statistics.mean(boundary) if boundary else None,
            "boundary_eligible_images": observations[0]["val_boundary_valid_images"],
            "mean_paired_dice_delta": paired.get("mean"),
            "paired_dice_delta_sd": paired.get("sd"),
            "descriptive_sign_flip_p": paired.get("exact_two_sided_p"),
            "total_seconds": sum(row["training_seconds"] for row in observations),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--train", type=int, default=128)
    parser.add_argument("--validation", type=int, default=96)
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--base-channels", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1301, 1302, 1303])
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(DEFAULT_ARMS))
    args = parser.parse_args()
    if min(args.train, args.validation, args.epochs, args.batch, args.threads, args.base_channels) < 1:
        parser.error("Training, validation, epochs, batch, threads and width must be positive.")
    if args.resolution < 32:
        parser.error("Resolution must be at least 32 pixels for a four-level U-Net.")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Use unique seeds in NumPy's nonnegative 32-bit range.")
    try:
        arms = compile_arms(args)
    except ValueError as exc:
        parser.error(str(exc))

    output = args.output.resolve()
    protected = (ROOT / name for name in ("results", "checkpoints", "data", "splits", "reports"))
    if any(output.is_relative_to(path) for path in protected):
        parser.error("Use an output directory outside historical evidence directories.")

    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    if args.device == "cuda" and device.type != "cuda":
        parser.error("CUDA was requested and is unavailable.")
    with lock(output):
        source, train, validation = _prepare(args, arms, output, device)
        cache = {}
        records = {}
        for name, arm in arms.items():
            key = (arm["train"], arm["resolution"])
            if key not in cache:
                cache[key] = tuple(
                    CachedDataset(OxfordPetBinaryDataset(source, indices, arm["resolution"]), False)
                    for indices in (train[arm["train"]], validation)
                )
            records[name] = []
            for seed in args.seeds:
                destination = output / name / str(seed) / "summary.json"
                try:
                    record = _fit(arm, seed, cache[key], device, destination)
                except Exception as exc:
                    atomic_json(output / "failure.json", {"arm": name, "seed": seed, "error": repr(exc)})
                    raise
                records[name].append(record)
                print(f"{name}/{seed}: Dice {record['val_dice']:.4f} ({record['training_seconds']:.1f} s)", flush=True)
        csv_records(output / "seed_metrics.csv", [
            {"arm": name, "reference_arm": ARMS[name]["reference"], **record}
            for name, rows in records.items() for record in rows
        ])
        csv_records(output / "ablation_summary.csv", _summarize(arms, records))
        print(f"Validation ablation evidence saved to {output}", flush=True)


if __name__ == "__main__":
    main()
