"""Finish the three selected 24-epoch recipes and their matched baseline first."""
from argparse import Namespace
from datetime import datetime
from pathlib import Path
from functools import lru_cache
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from enhanced import final_phase as phase
from enhanced.experiment import ROOT, atomic_json, read_json, lock, register
from src.dataset import OxfordPetBinaryDataset, prepare_data
from src.utils import sha256_file


ORIGINAL = ROOT / "enhanced/runs/final-full"
RUN = ROOT / "enhanced/runs/final-three"
METHODS = ("BA", "ABC", "FA")
SEEDS = (501, 502, 503)
BASELINE = "FIXED"
KEYS = [f"{m}/{s}" for s in SEEDS for m in METHODS] + [f"FIXED/{s}" for s in SEEDS]


def status(message):
    path = RUN / "worker-status.txt"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(message + "\n", encoding="utf-8")
    tmp.replace(path)
    print(datetime.now().isoformat(timespec="seconds"), message, flush=True)


def copy_verified(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        temp = dest.with_suffix(".partial")
        shutil.copyfile(src, temp)
        if sha256_file(temp) != sha256_file(src):
            raise ValueError(f"Copy failed verification for {src}")
        temp.replace(dest)
    if sha256_file(dest) != sha256_file(src):
        raise ValueError(f"Unexpected change to {src.name} in {dest.parent}")


def stage():
    protocol = read_json(ORIGINAL / "protocol.json")
    if protocol["code"] != sha256_file(Path(phase.__file__)) or protocol["finalists"] != phase.finalists():
        raise RuntimeError("Training or selection has changed since the first seed.")
    if (protocol["profile"], protocol["device"], protocol["torch_version"], protocol["threads"],
            protocol["batch"]) != ("full", "cpu", str(torch.__version__), 4, 16):
        raise RuntimeError("Local configuration changed.")
    register(RUN, {k:v for k,v in protocol.items() if k != "sha256"})
    for part in ("train", "validation", "test"):
        copy_verified(ROOT / "splits" / (part + ".txt"), RUN / "splits" / (part + ".txt"))
    for method in METHODS:
        relative = Path("search") / method / "selection.json"
        copy_verified(ORIGINAL / relative, RUN / relative)
    inherited = {}
    for key in KEYS:
        if (ORIGINAL / key / "summary.json").exists():
            for name in ("summary.json", "best.pt"):
                copy_verified(ORIGINAL / key / name, RUN / key / name)
            row = read_json(RUN / key / "summary.json")
            if sha256_file(RUN / key / "best.pt") != row["checkpoint_sha256"]:
                raise RuntimeError(f"Checkpoint mismatch for {key}")
            inherited[key] = row
    if len(inherited) < 7:
        raise RuntimeError("Missing completed seeds.")
    if not (RUN / "continuation.json").exists():
        atomic_json(RUN / "continuation.json", {
            "original_protocol": protocol["sha256"], "source": "enhanced/runs/final-full",
            "inherited": phase.slim(inherited), "order": KEYS,
            "runner_sha256": sha256_file(Path(__file__)),
            "scope": "Three finalists and fixed U-Net on all three seeds. Wide U-Net is a separate auxiliary control.",
            "cache": "Exact resized pixels and masks verified on insertion. Training flips remain random.",
        })
        atomic_json(RUN / "validation_progress.json", phase.slim(inherited))
    return protocol


class PixelCache:
    """Store only the original 8-bit pixels and binary masks between epochs."""

    def __init__(self, raw, augment=False):
        self.augment = augment
        self.items = []
        for i in range(len(raw)):
            image, target, valid = raw[i]
            packed = (np.rint(image.numpy()*255).astype(np.uint8), target.numpy().astype(np.uint8),
                      valid.numpy().astype(np.uint8))
            if not all(torch.equal(a, b) for a, b in zip((image, target, valid), self.unpack(packed))):
                raise RuntimeError(f"Non-lossless image cache entry {i}")
            self.items.append(packed)

    @staticmethod
    def unpack(packed):
        image, target, valid = packed
        return (torch.from_numpy(image.astype(np.float32) / 255.0),
                torch.from_numpy(target.astype(np.float32)), torch.from_numpy(valid.astype(np.float32)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        triple = self.unpack(self.items[index])
        if self.augment and torch.rand(()).item() < .5:
            return tuple(t.flip(-1) for t in triple)
        return triple


def fit_all(args, config):
    data = prepare_data(config, download=False, project_root=RUN)
    @lru_cache(maxsize=2)
    def training(size):
        raw = OxfordPetBinaryDataset(data.train_source, data.train_indices, size, augment=False)
        return PixelCache(raw, augment=True)

    @lru_cache(maxsize=2)
    def validation(size):
        raw = phase.EvaluationDataset(data.train_source, data.validation_indices, size)
        return DataLoader(PixelCache(raw), batch_size=args.batch)

    fits = {}
    for key in KEYS:
        method, seed = key.split("/")
        if method == BASELINE:
            spec = phase.spec_for(phase.FIXED, "historical", int(seed), 8, 128)
        else:
            selected = read_json(RUN / "search" / method / "selection.json")["recipe"]
            spec = phase.spec_for(selected, "transfer", int(seed), 24, 192)
        complete = (RUN / key / "summary.json").is_file()
        if not complete:
            print(f"Starting {key} at {datetime.now():%H:%M:%S}", flush=True)
        val = None if complete else validation(spec["size"])
        fits[key] = phase.fit(RUN / key, spec, training, val, args)
        if not complete:
            atomic_json(RUN / "validation_progress.json", phase.slim(fits))
    training.cache_clear()
    validation.cache_clear()
    if sum(len(f["history"]) for k,f in fits.items() if k.split("/")[0] in METHODS) != 216:
        raise RuntimeError("Incomplete finalist histories.")
    frozen = phase.slim(fits)
    if (RUN / "frozen.json").is_file() and read_json(RUN / "frozen.json") != frozen:
        raise RuntimeError("A frozen selection has changed.")
    atomic_json(RUN / "validation_progress.json", frozen)
    atomic_json(RUN / "frozen.json", frozen)
    phase.write_leaderboard(RUN / "validation_leaderboard.json", {k:r["validation"] for k,r in fits.items()})


def score_all(args, config):
    frozen = read_json(RUN / "frozen.json")
    if set(frozen) != set(KEYS):
        raise RuntimeError("Expected nine finalists and three matched controls.")
    for key, row in frozen.items():
        if sha256_file(RUN / key / "best.pt") != row["checkpoint_sha256"]:
            raise ValueError(f"Frozen checkpoint changed for {key}.")
    path = RUN / "test_per_seed.json"
    scores = read_json(path) if path.is_file() else {}
    data = prepare_data(config, download=False, include_test=True, project_root=RUN)
    if len(data.test_ids) != 3669:
        raise ValueError("Expected 3,669 test images.")
    for size in (128, 192):
        eligible = [key for key in KEYS if frozen[key]["spec"]["size"]==size and key not in scores]
        if not eligible:
            continue
        test_source = phase.EvaluationDataset(data.test_source, range(len(data.test_ids)), size)
        batches = DataLoader(PixelCache(test_source), batch_size=args.batch)
        for key in eligible:
            row = frozen[key]
            model = phase.model_for(row["spec"]).to(args.device)
            model.load_state_dict(torch.load(RUN / key / "best.pt", map_location="cpu", weights_only=True))
            chosen = row["validation"]
            variant = (chosen["threshold"], chosen["flip_tta"])
            scores[key] = phase.evaluate(model, batches, args.device, size, [variant])[0]
            atomic_json(path, scores)
            print(f"{key} archived test Dice {scores[key]['dice']:.4f}", flush=True)
            del model
        del batches
    if set(scores) != set(KEYS) or any(r["images"] != 3669 for r in scores.values()):
        raise RuntimeError("Test coverage mismatch.")
    phase.write_leaderboard(RUN / "test_leaderboard.json", scores)


def main():
    torch.set_num_threads(4)
    torch.serialization.add_safe_globals([np._core.multiarray.scalar, np.dtype, type(np.dtype("float64"))])
    with lock(RUN):
        try:
            protocol = stage()
            if "--stage" in sys.argv:
                print("Verified original selections, split IDs, protocol and completed weights.")
                return
            (RUN / "worker.pid").write_text(str(os.getpid()), encoding="utf-8")
            args = Namespace(batch=protocol["batch"], device=torch.device("cpu"))
            config = read_json(ROOT / "config.json")
            config["dataset"]["root"] = str(ROOT / "data/raw")
            status("full tuning in progress")
            fit_all(args, config)
            status("frozen test reassessment in progress")
            score_all(args, config)
            status("completed")
        except Exception as exc:
            status(f"failed: {exc}")
            raise


if __name__ == "__main__":
    main()
