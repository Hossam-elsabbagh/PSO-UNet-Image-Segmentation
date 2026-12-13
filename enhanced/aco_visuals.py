"""Render archived ACO learning curves and aligned qualitative examples."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


SEED_COLORS = {501: "#0072B2", 502: "#D55E00", 503: "#009E73"}


def save(fig, directory, name):
    for suffix in ("pdf", "png"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def learning_curves(refits, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), layout="constrained")
    for row in refits:
        seed = row["seed"]
        track = row["track"]
        styles = {"color": SEED_COLORS[seed], "ls": "-" if track == "equal" else "--"}
        epochs = np.arange(1, len(row["curves"]["val_dice"]) + 1)
        axes[0].plot(epochs, row["curves"]["val_dice"], marker="o", markersize=3,
                     label=f"{track.capitalize()} · {seed}", **styles)
        axes[1].plot(epochs, row["curves"]["train_loss"], **styles)
    axes[0].set(ylabel="Mean validation Dice", ylim=(0, .75))
    axes[1].set(ylabel="Training loss")
    for axis in axes:
        axis.set(xlabel="Epoch", xticks=epochs)
        axis.grid(alpha=.22)
        axis.spines[["right", "top"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", fontsize=8, ncols=3, frameon=False)
    save(fig, output, "aco_learning_curves")


def mask_at(archive, key, index):
    shape = tuple(int(dimension) for dimension in archive["shape"])
    pixels = int(np.prod(shape[1:]))
    start = index * pixels
    first_byte, bit_offset = divmod(start, 8)
    last_byte = (start + pixels + 7) // 8
    bits = np.unpackbits(archive[key][first_byte:last_byte])
    return bits[bit_offset:bit_offset + pixels].reshape(shape[-2:]).astype(bool)


def example_panel(archive_dir, images, output):
    names = ("ACO_equal_501", "ACO_equal_502", "ACO_extended_502")
    filenames = [archive_dir / "predictions" / f"{name}.npz" for name in names]
    with np.load(filenames[0]) as reference, np.load(filenames[1]) as collapsed, np.load(filenames[2]) as recovered:
        ids = reference["ids"]
        np.testing.assert_array_equal(ids, collapsed["ids"])
        np.testing.assert_array_equal(ids, recovered["ids"])
        # Fixed within the official archived order, selected independently of scores.
        indices = [0, len(ids) // 3, 2 * len(ids) // 3]
        fig, axes = plt.subplots(3, 6, figsize=(10, 5.5), layout="constrained")
        titles = ("RGB", "Reference", "Equal · 501", "Equal · 502", "Extended · 502", "Extended error")
        for row, index in enumerate(indices):
            with Image.open(images / f"{ids[index]}.jpg") as image:
                rgb = np.asarray(image.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR))
            valid = mask_at(reference, "valid", index)
            target = mask_at(reference, "target", index)
            predictions = [mask_at(model, "prediction", index)
                           for model in (reference, collapsed, recovered)]
            error = np.zeros((*target.shape, 4))
            error[valid & predictions[-1] & ~target] = (.84, .35, .00, .82)
            error[valid & ~predictions[-1] & target] = (.00, .45, .70, .82)
            axes[row, 0].imshow(rgb)
            # Gray shows ignored boundary pixels.
            for axis, mask in zip(axes[row, 1:5], (target, *predictions)):
                axis.imshow(np.where(valid, mask, .52), cmap="gray", vmin=0, vmax=1)
            axes[row, 5].imshow(rgb)
            axes[row, 5].imshow(error)
            axes[row, 0].set_xlabel(ids[index].item(), fontsize=7)
            for axis in axes[row]:
                axis.set(xticks=[], yticks=[])
                for spine in axis.spines.values():
                    spine.set_visible(False)
        for axis, title in zip(axes[0], titles):
            axis.set_title(title, fontsize=9)
        fig.legend(handles=[Patch(color="#D55E00", label="False positive"),
                            Patch(color="#0072B2", label="False negative")],
                   loc="outside lower center", ncols=2, frameon=False, fontsize=8)
        save(fig, output, "aco_archived_masks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("results/optimizer_campaign"))
    parser.add_argument("--audit", type=Path, default=Path("enhanced/evidence/aco_archive_audit.json"))
    parser.add_argument("--images", type=Path, default=Path("data/raw/oxford-iiit-pet/images"))
    parser.add_argument("--output", type=Path, required=True, help="A new figure directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records = json.loads(args.audit.read_text(encoding="utf-8"))
    learning_curves(records["refits"], args.output)
    example_panel(args.archive, args.images, args.output)


if __name__ == "__main__":
    main()
