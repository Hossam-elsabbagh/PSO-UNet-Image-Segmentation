"""Evaluate a probability ensemble of the three frozen final-phase pilot models."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn

from enhanced.experiment import ROOT, atomic_json, lock, read_json
from enhanced.final_phase import evaluate, finalists, loader, model_for, subset
from src.dataset import prepare_data
from src.utils import sha256_file


class PilotEnsemble(nn.Module):
    def __init__(self, members, inference):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.inference = tuple(inference)

    def forward(self, inputs):
        probabilities = []
        for model, (threshold, flip) in zip(self.members, self.inference):
            probability = model(inputs).sigmoid()
            if flip:
                probability = (probability + model(inputs.flip(-1)).flip(-1).sigmoid()) / 2
            offset = math.log(threshold / (1 - threshold))
            probabilities.append((probability.logit(eps=1e-6) - offset).sigmoid())
        return torch.stack(probabilities).mean(0).logit(eps=1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Score the frozen ensemble on the archived test split.")
    parser.add_argument("--pilot", type=Path, default=ROOT / "enhanced/runs/final-pilot")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Choose a positive thread count.")
    torch.set_num_threads(args.threads)
    config = read_json(ROOT / "config.json")
    config["dataset"]["root"] = str(ROOT / "data/raw")
    pilot = args.pilot.resolve()
    frozen = read_json(pilot / "frozen.json")
    out = pilot / "ensemble"
    signature = {}
    members, inference = [], []
    for method in finalists():
        key = f"{method}/501"
        row = frozen[key]
        checkpoint = pilot / key / "best.pt"
        signature[key] = sha256_file(checkpoint)
        if row["spec"]["size"] != 128 or signature[key] != row["checkpoint_sha256"]:
            raise RuntimeError(f"Invalid frozen pilot checkpoint for {key}.")
        model = model_for(row["spec"])
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        members.append(model)
        inference.append((row["validation"]["threshold"], row["validation"]["flip_tta"]))
    ensemble = PilotEnsemble(members, inference)
    device = torch.device("cpu")
    selection = out / "selection.json"
    evidence = {"pilot_selection_sha256": sha256_file(pilot / "frozen.json"),
                "checkpoints": signature, "code_sha256": sha256_file(Path(__file__))}
    with lock(out):
        data = prepare_data(config, download=False, include_test=args.test, project_root=out)
        if args.test:
            record = read_json(selection)
            if record["evidence"] != evidence:
                raise RuntimeError("Frozen ensemble inputs changed.")
            images = loader(data.test_source, range(len(data.test_ids)), 16)
            score = evaluate(ensemble, images, device, 128, [(record["chosen"]["threshold"], False)])[0]
            atomic_json(out / "archived_test.json", score)
            print("Archived test", score, flush=True)
        else:
            tune = subset(data.validation_indices, 160, 24601)
            confirmation = sorted(set(data.validation_indices) - set(tune))
            tuning_images = loader(data.train_source, tune, 16)
            scores = evaluate(ensemble, tuning_images, device, 128,
                              [(threshold, False) for threshold in (.4, .45, .5, .55, .6)])
            best = max(scores, key=lambda row: (row["dice"], -abs(row["threshold"] - .5)))
            atomic_json(selection, {"evidence": evidence, "chosen": best, "sweep": scores})
            confirmation_images = loader(data.train_source, confirmation, 16)
            score = evaluate(ensemble, confirmation_images, device, 128, [(best["threshold"], False)])[0]
            atomic_json(out / "confirmation.json", score)
            print("Tuning", best, "confirmation", score, flush=True)


if __name__ == "__main__":
    main()

