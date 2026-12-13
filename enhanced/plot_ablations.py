"""Render measured development ablations and learning curves."""

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "evidence/ablation_figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained")
    for ax, name, title in zip(axes.flat, ("pilot", "fidelity", "medium"),
                              ("Training and architecture controls", "Training fidelity controls",
                               "Medium-fidelity architecture replication")):
        frame = pd.read_csv(ROOT / f"runs/ablation-{name}/ablation_summary.csv")
        positions = np.arange(len(frame))
        colors = ["#6f7a87" if arm == "fixed" else "#2b648f" for arm in frame["arm"]]
        ax.barh(positions, frame["mean_validation_dice"], xerr=frame["sd_validation_dice"],
                color=colors, capsize=3)
        ax.set(yticks=positions, yticklabels=frame["arm"].str.replace("_", " "),
               xlim=(0, 1), xlabel="Development Dice (mean and seed SD)", title=title)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.22)
        ax.set_axisbelow(True)
    ax = axes[1, 1]
    for arm, color in (("fixed", "#6f7a87"), ("group_norm", "#2b648f"), ("residual", "#238779")):
        directory = ROOT / "runs/ablation-medium" / arm
        histories = [pd.read_csv(path) for path in sorted(directory.glob("*/history.csv"))]
        mean = pd.concat(histories).groupby("epoch")[["train_objective_loss", "val_loss"]].mean()
        ax.plot(mean.index, mean["val_loss"], marker="o", label=arm.replace("_", " "), color=color)
        ax.plot(mean.index, mean["train_objective_loss"], linestyle="--", color=color)
    ax.set(title="Medium-fidelity learning curves", xlabel="Epoch",
           ylabel="Mean masked BCE plus Dice loss", xticks=[1, 2, 3, 4])
    ax.grid(alpha=.22)
    ax.legend(title="Solid validation / dashed training", loc="lower right", fontsize=8)
    fig.suptitle("Oxford-IIIT Pet development ablations", fontsize=17)
    for suffix in ("png", "pdf"):
        fig.savefig(args.output / f"validation_ablations.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
