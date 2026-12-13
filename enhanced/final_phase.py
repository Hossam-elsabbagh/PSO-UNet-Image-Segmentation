"""Final Oxford Pet tuning with validation-only recipe and threshold selection."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import random
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from enhanced.experiment import FIXED, ROOT, atomic_json, lock, read_json, register
from enhanced.model import build_model, segmentation_loss
from src.dataset import OxfordPetBinaryDataset, prepare_data
from src.optimizers import optimize
from src.preprocessing import preprocess_pair
from src.utils import select_device, set_seed, sha256_file


ARCHIVE = ROOT / "results/optimizer_campaign"
SEEDS = {"pilot": (501,), "full": (501, 502, 503)}
TARGET = .10
EVAL_SIZE = 128


def finalists():
    with (ARCHIVE / "leaderboard.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["track"] in ("equal", "extended")
                and row["method"] != "RANDOM"]
    frozen = {row["method"]: row for row in read_json(ARCHIVE / "frozen_selection.json")["methods"]}
    chosen = {}
    for row in sorted(rows, key=lambda r: (-float(r["mean_validation_dice"]), r["track"])):
        method, track = row["method"], row["track"]
        if method in chosen:
            continue
        records = frozen[method][track]
        chosen[method] = {"track": track, "phase2_validation_dice": float(row["mean_validation_dice"]),
                          "recipe": records[0]["parameters"]}
        if len(chosen) == 3:
            return chosen
    raise ValueError("The Phase 2 archive does not contain three eligible methods.")


class DecoderBlock(nn.Module):
    def __init__(self, incoming, skip, outgoing):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(incoming + skip, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(8, outgoing), nn.ReLU(inplace=True),
            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(8, outgoing), nn.ReLU(inplace=True),
        )

    def forward(self, inputs, skip):
        up = F.interpolate(inputs, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.layers(torch.cat((up, skip), dim=1))


class TransferUNet(nn.Module):
    def __init__(self, dropout, pretrained):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1
        self.encoder = resnet18(weights=weights if pretrained else None)
        self.encoder.fc = nn.Identity()
        transform = weights.transforms()
        self.register_buffer("mean", torch.tensor(transform.mean)[None, :, None, None])
        self.register_buffer("std", torch.tensor(transform.std)[None, :, None, None])
        self.dropout = nn.Dropout2d(dropout)
        self.decoder = nn.ModuleList(DecoderBlock(*shape) for shape in
                                     ((512, 256, 128), (128, 128, 64), (64, 64, 32), (32, 64, 16)))
        self.output = nn.Conv2d(16, 1, 1)

    def forward(self, inputs):
        encoder = self.encoder
        stem = encoder.relu(encoder.bn1(encoder.conv1((inputs - self.mean) / self.std)))
        low = encoder.layer1(encoder.maxpool(stem))
        mid = encoder.layer2(low)
        high = encoder.layer3(mid)
        logits = self.dropout(encoder.layer4(high))
        for block, skip in zip(self.decoder, (high, mid, low, stem)):
            logits = block(logits, skip)
        return F.interpolate(self.output(logits), size=inputs.shape[-2:],
                             mode="bilinear", align_corners=False)


def model_for(spec, pretrained=False):
    if spec["architecture"] == "transfer":
        return TransferUNet(spec["dropout"], pretrained)
    return build_model(architecture=spec["architecture"], dropout=spec["dropout"],
                       base_channels=24 if spec["architecture"] == "residual" else 16)


def evaluate(model, loader, device, size, variants):
    totals = torch.zeros((len(variants), 3), dtype=torch.float64, device=device)
    images = 0
    model.eval()
    with torch.inference_mode():
        for inputs, target, valid in loader:
            inputs = inputs.to(device)
            if inputs.shape[-1] != size:
                inputs = F.interpolate(inputs, size=(size, size), mode="bilinear", align_corners=False)
            target, valid = (target.to(device) > .5), (valid.to(device) > .5)
            actual = target & valid
            positive_count = actual.flatten(1).sum(1)
            valid_count = valid.flatten(1).sum(1)
            included = valid_count > 0
            images += int(included.sum())
            logits = model(inputs)
            if size != EVAL_SIZE:
                logits = F.interpolate(logits, size=(EVAL_SIZE, EVAL_SIZE), mode="bilinear", align_corners=False)
            probabilities = logits.sigmoid()
            flipped = None
            if any(use_flip for _, use_flip in variants):
                flipped = model(inputs.flip(-1)).flip(-1)
                if size != EVAL_SIZE:
                    flipped = F.interpolate(flipped, size=(EVAL_SIZE, EVAL_SIZE), mode="bilinear", align_corners=False)
                flipped = (probabilities + flipped.sigmoid()) / 2
            for i, (threshold, use_flip) in enumerate(variants):
                predicted = ((flipped if use_flip else probabilities) >= threshold) & valid
                tp = (predicted & actual).flatten(1).sum(1)
                predicted_count = predicted.flatten(1).sum(1)
                total = predicted_count + positive_count
                dice = torch.where(total == 0, 1., 2 * tp / total.clamp_min(1))
                iou = torch.where(total == 0, 1., tp / (total - tp).clamp_min(1))
                accuracy = (valid_count - total + 2 * tp) / valid_count.clamp_min(1)
                totals[i] += torch.stack((dice[included].sum(), iou[included].sum(), accuracy[included].sum()))
    if images == 0:
        raise ValueError("Evaluation split has no valid labeled images.")
    return [{"threshold": threshold, "flip_tta": flip, "images": images,
             **dict(zip(("dice", "iou", "pixel_accuracy"), metrics))}
            for (threshold, flip), metrics in zip(variants, (totals / images).tolist())]


def save_checkpoint(path, record):
    pending = path.with_suffix(".tmp")
    torch.save(record, pending)
    pending.replace(path)


def fit(output, spec, train_set, val_loader, args, *, calibrate=True):
    output.mkdir(parents=True, exist_ok=True)
    summary = output / "summary.json"
    checkpoint = output / "best.pt"
    state_path = output / "state.pt"
    if summary.exists():
        row = read_json(summary)
        if row["spec"] != spec or row["checkpoint_sha256"] != sha256_file(checkpoint):
            raise RuntimeError(f"Completed fit has mismatched spec or checkpoint at {output}.")
        return row
    set_seed(spec["seed"])
    model = model_for(spec, pretrained=not state_path.exists()).to(args.device)
    groups = [{"params": model.parameters(), "lr": spec["learning_rate"]}]
    if spec["architecture"] == "transfer":
        groups = [{"params": model.encoder.parameters(), "lr": spec["learning_rate"] * .20},
                  {"params": model.decoder.parameters(), "lr": spec["learning_rate"]},
                  {"params": model.output.parameters(), "lr": spec["learning_rate"]}]
    optimizer = torch.optim.AdamW(groups, weight_decay=spec["weight_decay"])
    rates = [group["lr"] for group in groups]
    best = -1.
    best_epoch = 0
    start = 0
    history = []
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best, best_epoch, history = (state[key] for key in ("epoch", "best", "best_epoch", "history"))
        del state
    for epoch in range(start, spec["epochs"]):
        set_seed(spec["seed"] + 10000 * epoch)
        model.train()
        fixed = spec["architecture"] == "historical"
        rate = 1. if fixed else .15 + .85 * (1 + math.cos(math.pi * epoch / max(1, spec["epochs"] - 1))) / 2
        for group, initial in zip(optimizer.param_groups, rates):
            group["lr"] = initial * rate
        resolution = spec["size"]
        if not fixed and epoch < spec["epochs"] // 3:
            resolution = min(128, resolution)
        train = DataLoader(train_set(resolution), batch_size=args.batch, shuffle=True)
        batch_losses = []
        for image, target, valid in train:
            image, target, valid = (tensor.to(args.device) for tensor in (image, target, valid))
            if not fixed:
                contrast = .8 + .4 * random.random()
                brightness = .18 * (random.random() - .5)
                image = ((image - .5) * contrast + .5 + brightness).clamp_(0, 1)
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(image), target, valid, bce_weight=spec["bce_weight"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss in {output} during epoch {epoch + 1}.")
            loss.backward()
            if not fixed:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            optimizer.step()
            batch_losses.append(float(loss.detach()))
        metrics = evaluate(model, val_loader, args.device, spec["size"], [(.5, False)])[0]
        history.append({"epoch": epoch + 1, "train_loss": mean(batch_losses), **metrics})
        if metrics["dice"] > best:
            best, best_epoch = metrics["dice"], epoch + 1
            save_checkpoint(checkpoint, model.state_dict())
        save_checkpoint(state_path, {"epoch": epoch + 1, "model": model.state_dict(),
                                     "optimizer": optimizer.state_dict(), "best": best,
                                     "best_epoch": best_epoch, "history": history})
        print(f"{output.parent.name}/{output.name} epoch {epoch + 1}/{spec['epochs']} "
              f"validation Dice {metrics['dice']:.4f}", flush=True)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    variants = [(threshold, flip) for flip in (False, True) for threshold in (.35, .40, .45, .50, .55, .60, .65)]
    scores = evaluate(model, val_loader, args.device, spec["size"],
                      variants if calibrate and spec["architecture"] != "historical" else [(.5, False)])
    score = max(scores, key=lambda row: (row["dice"], not row["flip_tta"], -abs(row["threshold"] - .5)))
    row = {"spec": spec, "best_epoch": best_epoch, "validation": score, "calibration": scores,
           "checkpoint_sha256": sha256_file(checkpoint), "history": history,
           "parameters": sum(p.numel() for p in model.parameters())}
    atomic_json(summary, row)
    state_path.unlink(missing_ok=True)
    return row


def spec_for(recipe, architecture, seed, epochs, size, bce_weight=.5):
    return {**recipe, "architecture": architecture, "seed": seed, "epochs": epochs,
            "size": size, "bce_weight": bce_weight}


def local_recipe(center, point):
    lr, dropout, decay = point
    return {"learning_rate": min(.004, max(.0002, center["learning_rate"] * 4 ** (lr - .5))),
            "dropout": min(.45, max(0., center["dropout"] + .30 * (dropout - .5))),
            "weight_decay": min(.003, max(1e-7, center["weight_decay"] * 16 ** (decay - .5)))}


def subset(indices, count, seed):
    return sorted(random.Random(seed).sample(list(indices), min(count, len(indices))))


class EvaluationDataset(OxfordPetBinaryDataset):
    def __getitem__(self, index):
        image, trimap = self.source[self.indices[index]]
        inputs, target, valid = preprocess_pair(image, trimap, self.image_size)
        if self.image_size != EVAL_SIZE:
            _, target, valid = preprocess_pair(image, trimap, EVAL_SIZE)
        return inputs, target, valid


def loader(source, indices, batch, size=EVAL_SIZE):
    return DataLoader(EvaluationDataset(source, indices, size), batch_size=batch)


def fit_phase(out, data, chosen, args):
    pilot = args.profile == "pilot"
    val_indices = subset(data.validation_indices, 160, 24601) if pilot else data.validation_indices
    validations = {size: loader(data.train_source, val_indices, args.batch, size)
                   for size in ((128,) if pilot else (128, 192))}
    train_indices = subset(data.train_indices, 320, 2319) if pilot else data.train_indices

    def training(size):
        return OxfordPetBinaryDataset(data.train_source, train_indices, size, augment=True)

    recipes = {method: row["recipe"] for method, row in chosen.items()}
    if not pilot:
        search_indices = subset(data.train_indices, 320, 2319)
        search_val = subset(data.validation_indices, 160, 24601)
        proxy_loader = loader(data.train_source, search_val, args.batch)

        def proxy(size):
            return OxfordPetBinaryDataset(data.train_source, search_indices, size, augment=True)

        for method, center in recipes.copy().items():
            base = out / "search" / method
            start = fit(base / "archive", spec_for(center, "transfer", 501, 2, 128),
                        proxy, proxy_loader, args, calibrate=False)
            best = (start["validation"]["dice"], center)
            number = 0

            def objective(point):
                nonlocal number, best
                number += 1
                recipe = local_recipe(center, point)
                spec = spec_for(recipe, "transfer", 501, 2, 128)
                row = fit(base / f"{number:02d}", spec, proxy, proxy_loader, args, calibrate=False)
                score = row["validation"]["dice"]
                if score > best[0]:
                    best = (score, recipe)
                return score

            trace = optimize(method, objective, budget=8, population=4, seed=24601)
            recipes[method] = best[1]
            atomic_json(base / "selection.json", {"trace": trace, "recipe": best[1],
                                                 "validation_dice": best[0]})
    fits = {}
    for seed in SEEDS[args.profile]:
        templates = {
            **{method: spec_for(values, "transfer", seed, 6 if pilot else 24, 128 if pilot else 192)
               for method, values in recipes.items()},
            "WIDE_UNET": spec_for(recipes[next(iter(chosen))], "residual", seed, 6 if pilot else 24,
                                  128 if pilot else 192, .35),
            "FIXED": spec_for(FIXED, "historical", seed, 8, 128),
        }
        for method, spec in templates.items():
            key = f"{method}/{seed}"
            fits[key] = fit(out / key, spec, training, validations[spec["size"]], args)
            atomic_json(out / "validation_progress.json", slim(fits))
    atomic_json(out / "frozen.json", slim(fits))
    write_leaderboard(out / "validation_leaderboard.json", {key: row["validation"] for key, row in fits.items()})


def slim(fits):
    return {key: {k: row[k] for k in ("spec", "best_epoch", "validation", "checkpoint_sha256", "parameters")}
            for key, row in fits.items()}


def write_leaderboard(path, scores):
    by_method = {}
    for key, score in scores.items():
        method = key.split("/")[0]
        by_method.setdefault(method, []).append(score)
    baseline = mean(row["dice"] for row in by_method["FIXED"])
    leaderboard = []
    for method, rows in by_method.items():
        metrics = {key: mean(row[key] for row in rows) for key in ("dice", "iou", "pixel_accuracy")}
        delta = metrics["dice"] - baseline
        leaderboard.append({"method": method, **metrics, "seeds": len(rows),
                            "dice_gain_points": delta * 100, "relative_dice_gain_percent": delta / baseline * 100,
                            "met_ten_point_target": delta >= TARGET})
    atomic_json(path, sorted(leaderboard, key=lambda row: row["dice"], reverse=True))


def test_phase(out, config, chosen, args):
    frozen = read_json(out / "frozen.json")
    expected = {f"{method}/{seed}" for seed in SEEDS[args.profile]
                for method in (*chosen, "FIXED", "WIDE_UNET")}
    if set(frozen) != expected:
        raise RuntimeError("The frozen checkpoint matrix is incomplete.")
    for key, row in frozen.items():
        if sha256_file(out / key / "best.pt") != row["checkpoint_sha256"]:
            raise RuntimeError(f"Frozen checkpoint changed for {key}.")
    data = prepare_data(config, download=False, include_test=True, project_root=out)
    tests = {size: loader(data.test_source, range(len(data.test_ids)), args.batch, size)
             for size in (128, 192)}
    scores = {}
    for key, row in frozen.items():
        spec = row["spec"]
        model = model_for(spec).to(args.device)
        model.load_state_dict(torch.load(out / key / "best.pt", map_location="cpu", weights_only=True))
        threshold, flip = (row["validation"][name] for name in ("threshold", "flip_tta"))
        scores[key] = evaluate(model, tests[spec["size"]], args.device, spec["size"], [(threshold, flip)])[0]
        atomic_json(out / "test_per_seed.json", scores)
        print(f"{key} archived test Dice {scores[key]['dice']:.4f}", flush=True)
    write_leaderboard(out / "test_leaderboard.json", scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "test"))
    parser.add_argument("--profile", choices=tuple(SEEDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.threads < 1 or args.batch < 2:
        parser.error("Choose positive threads and a batch size of at least two.")
    if args.command == "test" and args.profile != "full":
        parser.error("The pilot uses development data only.")
    requested = args.device
    args.device = select_device(requested)
    if requested == "cuda" and args.device.type != "cuda":
        parser.error("CUDA requested but unavailable.")
    torch.set_num_threads(args.threads)
    chosen = finalists()
    config = read_json(ROOT / "config.json")
    config["dataset"]["root"] = str(ROOT / "data/raw")
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / "enhanced/runs") or out == ROOT / "enhanced/runs":
        parser.error("Choose a dedicated output directory under enhanced/runs.")
    with lock(out):
        if args.command == "fit":
            register(out, {"profile": args.profile, "batch": args.batch, "threads": args.threads,
                           "device": str(args.device), "torch_version": str(torch.__version__),
                           "code": sha256_file(Path(__file__)), "finalists": chosen,
                           "target_dice_gain_points": TARGET * 100, "test_used_for_selection": False})
            data = prepare_data(config, download=False, project_root=out)
            fit_phase(out, data, chosen, args)
        else:
            if read_json(out / "protocol.json")["code"] != sha256_file(Path(__file__)):
                raise RuntimeError("The running code differs from the frozen training protocol.")
            test_phase(out, config, chosen, args)


if __name__ == "__main__":
    main()
