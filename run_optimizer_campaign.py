"""Resumable equal-budget and extended Oxford-IIIT Pet optimizer campaign."""
import argparse
import copy
import hashlib
import json
import logging
import platform
import random
import time
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from torch.utils.data import DataLoader

from run_phase2 import ROOT, save_csv, save_json
from scripts._common import build_model, initialize
from src.dataset import OxfordPetBinaryDataset, prepare_data
from src.optimizers import DEFAULTS, optimize
from src.pso import bounds_from_config, decode_position
from src.train import fit_model
from src.utils import set_seed, sha256_file

METHODS = tuple(DEFAULTS)
SEARCH_SEEDS = (42, 137, 271)
FINAL_SEEDS = (501, 502, 503)
MIN_GAIN = .01
BROAD = {
    "PSO": (dict(w=.45, c1=1.8, c2=1.1, vmax=.2, topology="ring"),
            dict(w=.85, c1=1.2, c2=1.9, vmax=.6)),
    "GWO": (dict(schedule=.65, repair="reflect"), dict(schedule=1.5)),
    "ACO": (dict(q=.2, xi=.6), dict(q=.8, xi=1.15)),
    "ABC": (dict(limit=2, phi=.65, bias=.6), dict(limit=9, phi=1.6, bias=1.7)),
    "FA": (dict(beta=.7, gamma=.4, alpha=.35, decay=.8), dict(beta=1.2, gamma=2., alpha=.12, decay=.98)),
    "WOA": (dict(schedule=.7, spiral=.5), dict(schedule=1.5, spiral=1.5)),
    "BA": (dict(fmax=1., loudness=.65, pulse=.85, alpha=.85, gamma=1.3, local=.06),
           dict(fmin=.1, fmax=3., loudness=.98, pulse=.25, alpha=.98, gamma=.5, local=.22)),
    "CS": (dict(discovery=.15, step=.025, levy=1.3), dict(discovery=.4, step=.15, levy=1.75)),
    "GA": (dict(tournament=2, crossover=.75, mutation=.5, sigma=.2, blend=.35, elites=1),
           dict(tournament=4, crossover=1., mutation=.2, sigma=.07, blend=.05, elites=2)),
    "DE": (dict(f=.55, cr=.65, strategy="best"), dict(f=.85, cr=.95, dither=.15)),
    "HS": (dict(hmcr=.75, par=.5, bandwidth=.14, decay=.9),
           dict(hmcr=.97, par=.2, bandwidth=.04, decay=.98)),
    "RANDOM": ({}, {}),
}


def sample_pool(ids, k, seed):
    return sorted(random.Random(seed).sample(list(ids), k))


def record(path, expected, compute):
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["protocol"] != expected:
            raise RuntimeError(f"Stale experiment record: {path}")
        return data["result"]
    result = compute()
    save_json(path, {"protocol": expected, "result": result})
    return result


class Campaign:
    def __init__(self, args):
        self.args = args
        torch.set_num_threads(args.threads)
        config, _, self.device = initialize(args.config)
        logging.getLogger().setLevel(logging.WARNING)
        self.config = config
        self.data = prepare_data(config, download=not args.no_download)
        self.bounds = bounds_from_config(config)
        self.model_config = copy.deepcopy(config)
        self.model_config["model"].update(encoder_channels=[8, 16, 32, 64], bottleneck_channels=128)
        self.out = ROOT / "results" / ("optimizer_smoke" if args.smoke else "optimizer_campaign")
        self.out.mkdir(parents=True, exist_ok=True)
        self.fit_paths = self.out / "checkpoints"
        self.fit_paths.mkdir(exist_ok=True)
        self.train_ids = sample_pool(self.data.train_indices, 512 if not args.smoke else 16, 2319)
        self.proxy_ids = sample_pool(self.train_ids, 96 if not args.smoke else 16, 911)
        vals = sample_pool(self.data.validation_indices, 736, 413)
        random.Random(876).shuffle(vals)
        self.proxy_val = sorted(vals[:96] if not args.smoke else vals[:16])
        self.confirm_val = sorted(vals[96:]) if not args.smoke else sorted(vals[96:112])
        self.seeds = SEARCH_SEEDS if not args.smoke else SEARCH_SEEDS[:1]
        self.final_seeds = FINAL_SEEDS if not args.smoke else FINAL_SEEDS[:1]
        self.budgets = (12, 16, 24) if not args.smoke else (5, 6, 7)
        self.protocol = self.register()

    def register(self):
        hash_paths = ["run_optimizer_campaign.py", "src/optimizers.py", "src/train.py", "src/unet.py",
                      "src/preprocessing.py", "src/metrics.py", "src/losses.py", "src/dataset.py", "src/pso.py"]
        if (ROOT / "src/optimizer_evidence.py").exists():
            hash_paths.append("src/optimizer_evidence.py")
        read = self.data.train_source
        spl = {k: sha256_file(ROOT / "splits" / (k + ".txt")) for k in ("train", "validation", "test")}
        # Include the actual training images and annotation bytes in the compatibility signature.
        digest = hashlib.sha256()
        for i in sorted(set(self.train_ids + self.proxy_val + self.confirm_val)):
            for file in (read._images[i], read._segs[i]):
                digest.update(bytes.fromhex(sha256_file(file)))
        manifest = {
            "metric": "mean per-image validation Dice (maximize)", "minimum_absolute_gain": MIN_GAIN,
            "test": "previously inspected Oxford official test, final reassessment only",
            "stage_budgets": list(self.budgets), "search_seeds": list(self.seeds),
            "final_seeds": list(self.final_seeds), "torch": str(torch.__version__),
            "numpy": str(np.__version__), "pillow": PIL.__version__,
            "torchvision": str(torchvision.__version__), "python": platform.python_version(),
            "platform": platform.platform(), "processor": platform.processor(),
            "threads": self.args.threads, "device": str(self.device),
            "config": self.model_config, "proxy_train_indices": self.proxy_ids,
            "proxy_validation_indices": self.proxy_val, "refit_train_indices": self.train_ids,
            "confirmation_indices": self.confirm_val, "proxy_epochs": 2 if not self.args.smoke else 1,
            "refit_epochs": 6 if not self.args.smoke else 1,
            "broad": BROAD, "defaults": DEFAULTS, "splits": spl, "training_content_sha256": digest.hexdigest(),
            "limits": {"broad_configurations": 3, "focused_configurations": 2,
                       "extended_configurations": 1, "max_expansion_rounds": 1,
                       "restart_count_per_stage_configuration": len(self.seeds) - 1,
                       "plateau_queries": 8, "automatic_retries": 0,
                       "max_refit_configurations_per_method": 2},
            "code_sha256": {p: sha256_file(ROOT / p) for p in hash_paths},
        }
        signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        path = self.out / "protocol.json"
        if path.is_file() and json.loads(path.read_text(encoding="utf-8"))["signature"] != signature:
            raise RuntimeError(f"Incompatible protocol or code. Preserve {self.out} before starting a new campaign.")
        if not path.is_file():
            save_json(path, {"signature": signature, **manifest})
        return signature

    def params(self, point):
        return decode_position(self.bounds[:, 0] + np.array(point) * np.ptp(self.bounds, axis=1))

    def fit(self, params, seed, full=False, checkpoint=None):
        training = self.config["training"]
        size = 96 if full and not self.args.smoke else 64
        train_indices = self.train_ids if full else self.proxy_ids
        val_indices = self.confirm_val if full else self.proxy_val
        epochs = (6 if full else 2) if not self.args.smoke else 1
        source = self.data.train_source
        train = OxfordPetBinaryDataset(source, train_indices, size, augment=True)
        validation = DataLoader(OxfordPetBinaryDataset(source, val_indices, size), batch_size=16)
        set_seed(seed)
        loader = DataLoader(train, batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(seed))
        return fit_model(build_model(self.model_config, dropout=params["dropout"]), loader, validation,
                         epochs=epochs, learning_rate=params["learning_rate"], weight_decay=params["weight_decay"],
                         device=self.device, checkpoint_path=checkpoint,
                         history_path=checkpoint.with_suffix(".csv") if checkpoint else None,
                         threshold=training["prediction_threshold"], bce_weight=training["bce_weight"],
                         dice_weight=training["dice_weight"])

    def search(self, method, stage, index, settings, population, budget, seed):
        stem = f"{method}_{stage}_{index}_{seed}"
        path = self.out / (stem + ".json")
        optimizer_seed = seed + 10000 * ({"broad": 1, "focused": 4, "extended": 6}[stage] + index)
        protocol = {"campaign": self.protocol, "method": method, "stage": stage,
                    "index": index, "settings": settings, "population": population,
                    "budget": budget, "seed": seed, "optimizer_seed": optimizer_seed}

        def compute():
            started = time.perf_counter()
            entries = self.out / (stem + ".jsonl")
            previous = []
            if entries.exists():
                lines = entries.read_text(encoding="utf-8").splitlines()
                for line_no, line in enumerate(lines):
                    try:
                        previous.append(json.loads(line))
                    except json.JSONDecodeError:
                        if line_no != len(lines) - 1:
                            raise
                        with entries.open("w", encoding="utf-8") as stream:
                            stream.writelines(json.dumps(row) + "\n" for row in previous)
            replay = iter(previous)
            queried = set()
            stored = {}

            def objective(point):
                key = tuple(point.tolist())
                entry = next(replay, None)
                if entry is not None:
                    if entry["point"] != list(key) or entry["protocol"] != self.protocol:
                        raise RuntimeError(f"Cannot replay {stem} from incompatible candidate history")
                    stored[key] = entry["dice"]
                    queried.add(key)
                    return entry["dice"]
                candidate_started = time.perf_counter()
                params = self.params(point)
                try:
                    hit = key in stored
                    dice = stored[key] if hit else float(self.fit(params, seed)["best_validation_dice"])
                    stored[key] = dice
                    queried.add(key)
                    rep = {"protocol": self.protocol, "point": list(key), **params, "dice": dice,
                           "cache": hit, "seconds": time.perf_counter() - candidate_started}
                    with entries.open("a", encoding="utf-8") as log:
                        log.write(json.dumps(rep) + "\n")
                    return dice
                except Exception as exc:
                    with (self.out / "failures.jsonl").open("a", encoding="utf-8") as log:
                        log.write(json.dumps({"run": stem, "point": list(key), "error": repr(exc)}) + "\n")
                    raise

            result = optimize(method, objective, seed=optimizer_seed, settings=settings, population=population, budget=budget)
            entries_rows = [json.loads(line) for line in entries.read_text(encoding="utf-8").splitlines()]
            assert len(entries_rows) == budget
            result.update(query_count=budget, unique_candidates=len(queried),
                          actual_fits=sum(not e["cache"] for e in entries_rows),
                          cache_hits=sum(e["cache"] for e in entries_rows),
                          candidate_seconds=sum(e["seconds"] for e in entries_rows),
                          finish_session_seconds=time.perf_counter() - started,
                          stage=stage, seed=seed, optimizer_seed=optimizer_seed, method=method,
                          settings=settings, population=population,
                          params=self.params(result["point"]))
            return result

        existing = path.is_file()
        result = record(path, protocol, compute)
        if not existing:
            print(f"{stem}: {result['score']:.4f} | {result['actual_fits']}/{budget} fits", flush=True)
        return result

    def refit(self, method, track, params):
        rows = []
        for seed in self.final_seeds:
            key = f"{method}_{track}_{seed}"
            checkpoint = self.fit_paths / (key + ".pt")
            path = self.out / ("refit_" + key + ".json")
            protocol = {"campaign": self.protocol, "parameters": params, "seed": seed}

            def compute():
                summary = self.fit(params, seed, full=True, checkpoint=checkpoint)
                return {"method": method, "track": track, "seed": seed, "parameters": params,
                        "validation_dice": summary["best_validation_dice"],
                        "validation_iou": summary["best_validation_iou"],
                        "epochs": summary["completed_epochs"], "seconds": summary["training_seconds"],
                        "checkpoint": checkpoint.relative_to(self.out).as_posix(),
                        "sha256": sha256_file(checkpoint)}

            exists = path.is_file()
            result = record(path, protocol, compute)
            if sha256_file(checkpoint) != result["sha256"]:
                raise RuntimeError(f"Corrupt or mismatched checkpoint {checkpoint}")
            rows.append(result)
            if not exists:
                print(f"refit {key}: {result['validation_dice']:.4f}", flush=True)
        return rows

    def run_method(self, method):
        broad_budget, focus_budget, more_budget = self.budgets
        config_options = [DEFAULTS[method] | change for change in ({}, *BROAD[method])]
        rank = lambda runs: float(np.mean([run["score"] for run in runs]))
        def cohort(stage, index, option, population, budget):
            return [self.search(method, stage, index, option, min(population, budget), budget, seed)
                    for seed in self.seeds]
        broad = [cohort("broad", i, option, (6, 5, 8)[i], broad_budget)
                 for i, option in enumerate(config_options)]
        ranked = sorted(broad, key=rank, reverse=True)
        focused = [cohort("focused", i, row[0]["settings"], (8, 6)[i], focus_budget)
                   for i, row in enumerate(ranked[:2])]
        best_focus = max(focused, key=rank)
        # One fixed extension for every method. It increases population and queries.
        extended = cohort("extended", 0, best_focus[0]["settings"], 10, more_budget)
        equal_best = max((*broad, *focused), key=rank)
        extended_best = max((equal_best, extended), key=rank)
        choice = lambda runs: sorted(runs, key=lambda run: run["score"])[len(runs) // 2]
        equal_pick, extended_pick = choice(equal_best), choice(extended_best)
        equal = self.refit(method, "equal", equal_pick["params"])
        extra = (self.refit(method, "extended", extended_pick["params"])
                 if extended_pick["params"] != equal_pick["params"] else equal)
        history = [run for group in (*broad, *focused, extended) for run in group]
        return {"method": method, "equal": equal, "extended": extra, "searches": history,
                "equal_controls": equal_pick["settings"], "extended_controls": extended_pick["settings"],
                "equal_best_mean": rank(equal_best), "extended_best_mean": rank(extended_best)}

    def execute(self):
        if self.args.algorithm:
            self.run_method(self.args.algorithm)
            return
        baseline = dict(learning_rate=self.config["training"]["learning_rate"],
                        weight_decay=self.config["training"]["weight_decay"],
                        dropout=self.config["model"]["dropout"])
        baseline_records = self.refit("FIXED", "baseline", baseline)
        results = [self.run_method(method) for method in METHODS]
        freeze = self.out / "frozen_selection.json"
        manifest = {"protocol": self.protocol, "baseline": baseline_records, "methods": results}
        if freeze.exists() and json.loads(freeze.read_text(encoding="utf-8")) != manifest:
            raise RuntimeError("Frozen selection mismatch")
        if not freeze.exists():
            save_json(freeze, manifest)
        if self.args.smoke:
            from src.optimizer_evidence import predict

            dataset = OxfordPetBinaryDataset(self.data.train_source, self.confirm_val, 64)
            checkpoint = self.out / baseline_records[0]["checkpoint"]
            scores, seconds = predict(checkpoint, DataLoader(dataset, batch_size=16), self.device, .5)
            dice, _, included, prediction, target, valid = scores
            tp = (prediction & target & valid).sum(axis=(1, 2, 3))
            denominator = ((prediction & valid).sum(axis=(1, 2, 3))
                           + (target & valid).sum(axis=(1, 2, 3)))
            recovered = np.divide(2 * tp, denominator, out=np.ones(len(tp)), where=denominator > 0)
            np.testing.assert_allclose(recovered[included], dice[included])
            save_json(self.out / "profiling.json", {
                "candidate_fits": sum(run["actual_fits"] for entry in results for run in entry["searches"]),
                "candidate_seconds": sum(run["candidate_seconds"] for entry in results for run in entry["searches"]),
                "inference_seconds": seconds, "inference_images": len(dice), "device": str(self.device),
            })
            print("All methods completed their segmentation smoke checks. No test data opened.")
            return
        from src.optimizer_evidence import finish
        finish(self.out, self.config, self.device, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--algorithm", choices=METHODS)
    parser.add_argument("--resume", action="store_true", help="Resume compatible saved stages (default)")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        from src.optimizer_evidence import report
        report(ROOT / "results/optimizer_campaign")
    else:
        Campaign(args).execute()


if __name__ == "__main__":
    main()
