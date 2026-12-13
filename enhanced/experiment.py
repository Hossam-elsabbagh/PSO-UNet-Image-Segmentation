"""Validation-only paired optimizer experiments and explicit frozen test evaluation."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import json
import logging
import math
import os
import platform
from pathlib import Path
import random
import statistics
import time

import numpy as np
from PIL import __version__ as pillow_version
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset, TensorDataset

from enhanced.metrics import per_image_metrics
from enhanced.model import build_model
from enhanced.optimizers import optimize
from run_optimizer_campaign import BROAD
from src.dataset import OxfordPetBinaryDataset, prepare_data
from src.optimizers import DEFAULTS
from src.train import fit_model
from src.utils import select_device, set_seed, sha256_file

ROOT = Path(__file__).resolve().parents[1]
SELECTION = Path("selection.json")
FIXED = {"learning_rate": .001, "dropout": .10, "weight_decay": .0001}


def atomic_json(path, value):
    data = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(data, encoding="utf-8")
    pending.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def register(output, manifest):
    signature = digest(manifest)
    current = output / "protocol.json"
    if current.exists():
        if read_json(current) != {"sha256": signature, **manifest}:
            raise ValueError("Output directory has a different protocol. Use a new output directory.")
    else:
        atomic_json(current, {"sha256": signature, **manifest})
    return signature


@contextmanager
def lock(output):
    output.mkdir(parents=True, exist_ok=True)
    token = output / "running.lock"
    with token.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        token.unlink()


def decode_point(point):
    if len(point) != 3 or any(not 0 <= coordinate <= 1 for coordinate in point):
        raise ValueError("Expected three finite coordinates in the unit cube.")
    lr, dropout, decay = map(float, point)
    return {"learning_rate": 10 ** (-5 + 3 * lr), "dropout": .5 * dropout,
            "weight_decay": 10 ** (-7 + 5 * decay)}


def paired_summary(deltas):
    """Descriptive percentile bootstrap and exact seed-paired sign-flip p."""
    from itertools import product
    if not deltas:
        raise ValueError("At least one paired delta is required.")
    center = statistics.mean(deltas)
    result = {"mean": center, "median": statistics.median(deltas),
              "min": min(deltas), "max": max(deltas), "n": len(deltas),
              "sd": statistics.stdev(deltas) if len(deltas) > 1 else None}
    if len(deltas) > 1:
        rng = np.random.default_rng(6421)
        indices = rng.integers(0, len(deltas), (10000, len(deltas)))
        bounds = np.quantile(np.asarray(deltas)[indices].mean(axis=1), [.025, .975])
        result["ci_low"], result["ci_high"] = map(float, bounds)
    if len(deltas) <= 12:
        count = sum(abs(statistics.mean(s * x for s, x in zip(signs, deltas))) + 1e-12 >= abs(center)
                    for signs in product((-1, 1), repeat=len(deltas)))
        result["exact_two_sided_p"] = count / (2 ** len(deltas))
    return result


class CachedDataset(Dataset):
    """Cache deterministic resized tensors and apply a paired training-only flip."""

    def __init__(self, dataset, augment):
        self.samples = tuple(dataset)
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        if self.augment and torch.rand(()) < .5:
            return tuple(t.flip(-1) for t in sample)
        return sample


def subset(indices, size, seed):
    return sorted(random.Random(seed).sample(list(indices), size))


def csv_records(path, rows):
    if not rows:
        raise ValueError("No records to write.")
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


class Experiment:
    def __init__(self, profile, output, args):
        self.profile = profile
        self.out = output
        self.args = args
        self.device = select_device(args.device)
        if args.device == "cuda" and self.device.type != "cuda":
            raise RuntimeError("CUDA was requested but is unavailable. Choose a CPU profile.")
        self.cache = {}
        self.source = None
        self.sections = ("proxy", "promote", "refit")
        self.config = read_json(ROOT / "enhanced/configs/phase1.json")
        self.config["dataset"]["root"] = str(args.data_root.resolve())
        if profile["dataset"] == "synthetic":
            self.indices = {key: list(range(profile[key]["train"] + profile[key]["validation"]))
                            for key in self.sections}
            self.pools = {}
            self.manifest_ids = {}
        else:
            self.source = prepare_data(self.config, download=False, project_root=output)
            val_order = list(self.source.validation_indices)
            random.Random(24601).shuffle(val_order)
            cursor = 0
            self.pools, self.manifest_ids = {}, {}
            for key in self.sections:
                levels = profile[key]
                end = cursor + levels["validation"]
                if end > len(val_order):
                    raise ValueError("Proxy, promotion, and refit validation pools must be disjoint.")
                train = subset(self.source.train_indices, levels["train"], 2319)
                val = sorted(val_order[cursor:end])
                self.pools[key] = (train, val)
                self.manifest_ids[key] = {
                    "train": [self.source.train_source._images[i].stem for i in train],
                    "validation": [self.source.train_source._images[i].stem for i in val],
                }
                cursor = end
        paths = [ROOT / "run_optimizer_campaign.py", *sorted((ROOT / "src").glob("*.py")),
                 *(ROOT / "enhanced" / name for name in ("experiment.py", "model.py", "metrics.py", "optimizers.py"))]
        code = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths}
        data_signature = self.dataset_signature()
        manifest = {
            "profile": profile, "splits": self.manifest_ids, "data_sha256": data_signature,
            "code": code, "threshold": .5, "metric": "maximum mean valid-image validation Dice",
            "environment": {"python": platform.python_version(), "system": platform.platform(),
                            "processor": platform.processor(), "torch": str(torch.__version__),
                            "torchvision": str(torchvision.__version__), "pillow": pillow_version,
                            "numpy": np.__version__, "device": str(self.device),
                            "accelerator": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
                            "threads": args.threads},
        }
        self.signature = register(output, manifest)

    def dataset_signature(self):
        if self.source is None:
            return None
        chosen = sorted({i for pools in self.pools.values() for pool in pools for i in pool})
        checksums = hashlib.sha256()
        dataset = self.source.train_source
        for i in chosen:
            for file in (dataset._images[i], dataset._segs[i]):
                checksums.update(bytes.fromhex(sha256_file(file)))
        return checksums.hexdigest()

    def datasets(self, phase):
        if phase not in self.cache:
            level = self.profile[phase]
            size = level["resolution"]
            if self.source is None:
                images = torch.rand((len(self.indices[phase]), 3, size, size),
                                    generator=torch.Generator().manual_seed(893 + self.sections.index(phase)))
                targets = (images[:, :1] > .55).float()
                valid = torch.ones_like(targets)
                cut = level["train"]
                self.cache[phase] = (TensorDataset(images[:cut], targets[:cut], valid[:cut]),
                                     TensorDataset(images[cut:], targets[cut:], valid[cut:]))
            else:
                train, val = self.pools[phase]
                views = [OxfordPetBinaryDataset(self.source.train_source, indices, size, augment=aug)
                         for indices, aug in ((train, True), (val, False))]
                if len(train) <= 512:
                    views = [
                        CachedDataset(OxfordPetBinaryDataset(self.source.train_source, indices, size), aug)
                        for indices, aug in ((train, True), (val, False))
                    ]
                self.cache[phase] = tuple(views)
        return self.cache[phase]

    def model_kwargs(self, phase, params, override=None):
        return {**self.profile[phase]["model"], **(override or {}), "dropout": params["dropout"]}

    def fit(self, phase, params, seed, path=None, override=None, bce_weight=.5):
        level = self.profile[phase]
        training, validation = self.datasets(phase)
        set_seed(seed)
        kwargs = self.model_kwargs(phase, params, override)
        model = build_model(**kwargs)
        train = DataLoader(training, batch_size=level["batch"],
                           shuffle=True, generator=torch.Generator().manual_seed(seed))
        val = DataLoader(validation, batch_size=level["batch"])
        directory = path.parent if path else None
        checkpoint = directory / "best.pt" if directory else None
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        record = fit_model(model, train, val, epochs=level["epochs"],
                           learning_rate=params["learning_rate"], weight_decay=params["weight_decay"],
                           device=self.device, checkpoint_path=checkpoint,
                           history_path=directory / "history.csv" if directory else None,
                           bce_weight=bce_weight, dice_weight=1 - bce_weight)
        if record["best_validation_dice"] == -math.inf:
            raise ValueError("Training produced no selected checkpoint.")
        record.update(model=kwargs, phase=phase, parameters=params, seed=seed,
                      bce_weight=bce_weight,
                      model_parameters=sum(value.numel() for value in model.parameters()),
                      peak_gpu_bytes=(torch.cuda.max_memory_allocated(self.device)
                                      if self.device.type == "cuda" else None))
        if checkpoint is not None:
            record.update(checkpoint_path=checkpoint.relative_to(self.out).as_posix(),
                          checkpoint_sha256=sha256_file(checkpoint))
        return record

    def search(self, method, variant, seed, settings):
        name = f"{method}/{variant}/{seed}"
        destination = self.out / "search" / name
        summary = destination / "summary.json"
        if summary.is_file():
            return read_json(summary)
        queries = destination / "queries"
        queries.mkdir(parents=True, exist_ok=True)
        current = 0
        cache = {}

        def objective(point):
            nonlocal current
            point = tuple(map(float, point))
            query = queries / f"{current:04d}.json"
            current += 1
            if query.exists():
                row = read_json(query)
                if row["point"] != list(point):
                    raise RuntimeError(f"Query replay diverged at {query}.")
            else:
                candidate = cache.get(point)
                actual = candidate is None
                if actual:
                    candidate = self.fit("proxy", decode_point(point), seed)
                row = {"point": list(point), "fit": candidate, "actual_fit": actual}
                atomic_json(query, row)
            cache[point] = row["fit"]
            return row["fit"]["best_validation_dice"]

        started = time.perf_counter()
        results = optimize(method, objective, seed=seed + variant * 10000,
                           budget=self.profile["budget"], population=self.profile["population"],
                           settings=settings)
        traces = [read_json(path) for path in sorted(queries.glob("*.json"))]
        if len(traces) != self.profile["budget"]:
            raise RuntimeError("Recorded query count differs from the registered budget.")
        results.update(method=method, variant=variant, seed=seed, settings=settings,
                       actual_fits=sum(row["actual_fit"] for row in traces),
                       unique_candidates=len(cache), query_count=len(traces),
                       candidate_seconds=sum(row["fit"]["training_seconds"] for row in traces if row["actual_fit"]),
                       finishing_session_seconds=time.perf_counter() - started)
        atomic_json(summary, results)
        print(f"{name}: proxy Dice {results['score']:.4f}, {results['actual_fits']} fits", flush=True)
        return results

    def fitted_record(self, phase, name, params, seed, **kwargs):
        destination = self.out / phase / name / str(seed) / "summary.json"
        if destination.is_file():
            record = read_json(destination)
            assert record["parameters"] == params and record["seed"] == seed
            if sha256_file(self.out / record["checkpoint_path"]) != record["checkpoint_sha256"]:
                raise RuntimeError(f"Checkpoint changed for {destination}.")
            return record
        result = self.fit(phase, params, seed, destination, **kwargs)
        atomic_json(destination, result)
        print(f"{phase}/{name}/{seed}: Dice {result['best_validation_dice']:.4f} "
              f"({result['training_seconds']:.1f} s)", flush=True)
        return result

    def run(self):
        chosen = {"FIXED": FIXED}
        search_rows, promoted = [], []
        for method in self.profile["methods"]:
            controls = ({}, *BROAD[method])
            if method == "ACO":
                controls = ({}, {"archive_update": "batch"}, BROAD[method][0])
            controls = controls[:self.profile["variants"]]
            candidates = []
            for variant, settings in enumerate(controls):
                cohort = [self.search(method, variant, seed, settings) for seed in self.profile["search_seeds"]]
                proxy_mean = statistics.mean(row["score"] for row in cohort)
                for row in cohort:
                    search_rows.append({k: row[k] for k in
                                        ("method", "variant", "seed", "score", "query_count",
                                         "actual_fits", "unique_candidates", "candidate_seconds")})
                typical = sorted(cohort, key=lambda row: (row["score"], row["seed"]))[len(cohort) // 2]
                params = decode_point(typical["point"])
                fits = [self.fitted_record("promote", f"{method}/variant-{variant}", params, seed)
                        for seed in self.profile["promotion_seeds"]]
                mean = statistics.mean(fit["best_validation_dice"] for fit in fits)
                promoted.append({"method": method, "variant": variant, "proxy_cohort_dice": proxy_mean,
                                 "proxy_dice_for_recipe": typical["score"],
                                 "promotion_dice": mean, **params})
                candidates.append((mean, -variant, params))
            chosen[method] = max(candidates, key=lambda row: row[:2])[2]
        freeze = {"protocol": self.signature, "configurations": chosen, "test_access": False,
                  "frozen_before_refits": True}
        destination = self.out / SELECTION
        if destination.exists() and read_json(destination) != freeze:
            raise RuntimeError("Recomputed configurations differ from the frozen selection.")
        atomic_json(destination, freeze)
        rows = []
        checkpoint_hashes = {}
        for method, params in chosen.items():
            for seed in self.profile["refit_seeds"]:
                record = self.fitted_record("refit", method, params, seed)
                checkpoint_hashes[record["checkpoint_path"]] = record["checkpoint_sha256"]
                rows.append({"method": method, "seed": seed, "dice": record["best_validation_dice"],
                             "iou": record["best_validation_iou"], "loss": record["best_validation_loss"],
                             "epoch": record["best_epoch"], "seconds": record["training_seconds"],
                             "peak_gpu_bytes": record["peak_gpu_bytes"],
                             "model_parameters": record["model_parameters"], **params})
        csv_records(self.out / "search.csv", search_rows)
        csv_records(self.out / "promotion.csv", promoted)
        csv_records(self.out / "validation_per_seed.csv", rows)
        write_leaderboard(self.out, "validation", rows)
        atomic_json(self.out / "completed.json", {"protocol": self.signature, "methods": list(chosen),
                                                "selection_sha256": sha256_file(destination),
                                                "checkpoints": checkpoint_hashes,
                                                "test_access": False})

    def test(self):
        if not self.profile["allow_test"] or self.source is None:
            raise ValueError("The registered profile is validation-only.")
        completion = read_json(self.out / "completed.json")
        selection = read_json(self.out / SELECTION)
        if (completion["protocol"] != self.signature or selection["protocol"] != self.signature or
                completion["selection_sha256"] != sha256_file(self.out / SELECTION)):
            raise RuntimeError("Completed validation protocol or frozen selection mismatch.")
        records = {}
        for method in selection["configurations"]:
            for seed in self.profile["refit_seeds"]:
                relative = f"refit/{method}/{seed}/best.pt"
                record = read_json((self.out / relative).with_name("summary.json"))
                if (record["parameters"] != selection["configurations"][method] or record["seed"] != seed
                        or record["checkpoint_path"] != relative
                        or completion["checkpoints"].get(relative) != record["checkpoint_sha256"]
                        or sha256_file(self.out / relative) != record["checkpoint_sha256"]):
                    raise RuntimeError(f"Unfrozen or modified refit for {method}/{seed}.")
                records[method, seed] = record
        if len(records) != len(completion["checkpoints"]):
            raise RuntimeError("Completed checkpoint matrix does not match the frozen selection.")
        data = prepare_data(self.config, download=False, project_root=self.out, include_test=True)
        fixed_panel = sorted(random.Random(5771).sample(range(len(data.test_ids)), 4))
        manifest = {"protocol": self.signature, "selection_sha256": completion["selection_sha256"],
                    "completion_sha256": sha256_file(self.out / "completed.json"),
                    "test_ids": list(data.test_ids), "panel": [data.test_ids[i] for i in fixed_panel],
                    "test_sha256": digest([(sha256_file(a), sha256_file(b))
                                           for a, b in zip(data.test_source._images, data.test_source._segs)]),
                    "previously_inspected": True}
        dest = self.out / "test"
        register(dest, manifest)
        level = self.profile["refit"]
        dataset = OxfordPetBinaryDataset(data.test_source, range(len(data.test_ids)), level["resolution"])
        loader = DataLoader(dataset, batch_size=level["batch"])
        rows = []
        for method in selection["configurations"]:
            for seed in self.profile["refit_seeds"]:
                record = records[method, seed]
                checkpoint = self.out / record["checkpoint_path"]
                model = build_model(**record["model"]).to(self.device)
                state = torch.load(checkpoint, map_location=self.device, weights_only=True)
                model.load_state_dict(state["model_state_dict"])
                model.eval()
                start = time.perf_counter()
                image_rows, masks = [], []
                with torch.inference_mode():
                    for images, targets, valid in loader:
                        logits = model(images.to(self.device))
                        metrics = per_image_metrics(logits, targets.to(self.device), valid.to(self.device))
                        for i in range(len(images)):
                            sample = len(image_rows)
                            row = {"sample_id": data.test_ids[sample]}
                            for key in ("dice", "iou", "precision", "recall", "boundary_f1"):
                                included = metrics["boundary_included" if key == "boundary_f1" else "included"][i]
                                row[key] = float(metrics[key][i]) if included else None
                            image_rows.append(row)
                            if sample in fixed_panel:
                                masks.append((logits[i].cpu().sigmoid() >= .5).numpy())
                seconds = time.perf_counter() - start
                csv_records(dest / f"{method}-{seed}.csv", image_rows)
                np.savez_compressed(dest / f"{method}-{seed}-panel.npz",
                                    ids=[data.test_ids[i] for i in fixed_panel], masks=np.asarray(masks))
                means = {}
                for key in ("dice", "iou", "precision", "recall", "boundary_f1"):
                    values = [row[key] for row in image_rows if row[key] is not None]
                    means[key] = statistics.mean(values) if values else None
                rows.append({"method": method, "seed": seed, **means,
                             "boundary_valid_images": sum(row["boundary_f1"] is not None for row in image_rows),
                             "evaluation_seconds": seconds})
        csv_records(dest / "test_per_seed.csv", rows)
        write_leaderboard(dest, "test", rows)
        atomic_json(dest / "completed.json", {"manifest_sha256": digest(manifest), "models": len(rows)})


def write_leaderboard(destination, label, rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["method"], []).append(row)
    fixed = {row["seed"]: row["dice"] for row in groups["FIXED"]}
    random_scores = {row["seed"]: row["dice"] for row in groups.get("RANDOM", [])}
    leaderboard = []
    for method, entries in groups.items():
        scores = [row["dice"] for row in entries]
        effect = paired_summary([row["dice"] - fixed[row["seed"]] for row in entries])
        if random_scores:
            effect_random = paired_summary([row["dice"] - random_scores[row["seed"]]
                                            for row in entries])
        else:
            effect_random = None
        leaderboard.append({"method": method,
                            "mean_dice": statistics.mean(scores),
                            "sd_dice": statistics.stdev(scores) if len(scores) > 1 else None,
                            "mean_iou": statistics.mean(row["iou"] for row in entries),
                            "median_dice": statistics.median(scores),
                            "min_dice": min(scores), "max_dice": max(scores),
                            "paired_mean_delta": effect["mean"],
                            "paired_ci_low": effect.get("ci_low"),
                            "paired_ci_high": effect.get("ci_high"),
                            "paired_p_fixed": effect.get("exact_two_sided_p"),
                            "paired_mean_delta_random": effect_random["mean"] if effect_random else None,
                            "n_training_seeds": len(scores)})
    comparisons = [row for row in leaderboard
                   if row["method"] != "FIXED" and row["paired_p_fixed"] is not None]
    adjusted = 0.
    for i, row in enumerate(sorted(comparisons, key=lambda row: row["paired_p_fixed"])):
        adjusted = min(1., max(adjusted, row["paired_p_fixed"] * (len(comparisons) - i)))
        row["holm_p_fixed"] = adjusted
    for row in leaderboard:
        row.setdefault("holm_p_fixed", None)
    leaderboard.sort(key=lambda row: row["mean_dice"], reverse=True)
    csv_records(destination / f"{label}_leaderboard.csv", leaderboard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "test"))
    parser.add_argument("--profile", choices=("smoke", "pilot", "full"), default="pilot")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Threads must be positive.")
    output = args.output.resolve()
    if any(output.is_relative_to(ROOT / name) for name in ("results", "checkpoints", "data", "splits", "reports")):
        parser.error("Use a new experiment output directory outside historical evidence.")
    torch.set_num_threads(args.threads)
    profile = read_json(ROOT / "enhanced/configs" / (args.profile + ".json"))
    with lock(output):
        experiment = Experiment(profile, output, args)
        try:
            if args.command == "test":
                experiment.test()
            else:
                experiment.run()
        except BaseException as exc:
            with (output / "failures.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"type": type(exc).__name__, "message": str(exc),
                                         "time_unix": time.time()}) + "\n")
            raise


if __name__ == "__main__":
    main()
