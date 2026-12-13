"""Show saved training progress in VS Code without launching a training job."""

import argparse
from datetime import datetime, timedelta
from io import BytesIO
import json
from pathlib import Path
import pickletools
from statistics import mean
import time
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "enhanced/runs/final-three"
OUTPUT = RUN / "LIVE_PROGRESS.txt"
NAMES = {
    "BA": "Bat Algorithm",
    "ABC": "Artificial Bee Colony",
    "FA": "Firefly Algorithm",
    "FIXED": "Fixed U-Net",
}
FINALISTS = ("BA", "ABC", "FA")
SEEDS = (501, 502, 503)
ORDER = [(method, seed) for seed in SEEDS for method in FINALISTS] + [("FIXED", s) for s in SEEDS]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def budget(method):
    return 8 if method == "FIXED" else 24


def minutes(method, epoch):
    # Approximate local timings, with a resolution increase after epoch eight.
    if method == "FIXED":
        return 3.6
    return 3.3 if epoch <= 8 else 5.5


def checkpoint_history(checkpoint):
    """Read the scalar history of this project's torch.save files without loading tensor data."""
    with ZipFile(checkpoint) as archive:
        member, = [m for m in archive.infolist() if m.filename.endswith("/data.pkl")]
        if member.file_size > 2_000_000:
            raise ValueError("Unexpected checkpoint metadata size")
        data = archive.read(member)
    # Inspect literal fields only. No pickle functions or object constructors run.
    memo = {}
    history = []
    fields = None
    active = False
    previous = None
    for op, value, _ in pickletools.genops(data):
        name = op.name
        if name in ("BINPUT", "LONG_BINPUT"):
            if isinstance(previous, str):
                memo[value] = previous
            continue
        previous = value if name == "BINUNICODE" else None
        if not active:
            active = previous == "history"
        elif name == "EMPTY_DICT":
            fields = []
        elif name in ("APPEND", "APPENDS"):
            if not history or fields is not None:
                raise ValueError("Incomplete history")
            return history
        elif name in ("MARK", "EMPTY_LIST"):
            continue
        elif fields is None:
            raise ValueError("Unexpected history format")
        elif name == "SETITEMS":
            row = dict(zip(fields[::2], fields[1::2], strict=True))
            if row.get("epoch") != len(history)+1 or not {"train_loss", "dice", "iou", "pixel_accuracy"} <= row.keys():
                raise ValueError("Unexpected history fields")
            history.append(row)
            fields = None
        elif name in ("BINGET", "LONG_BINGET"):
            fields.append(memo[value])
        elif name in ("BINUNICODE", "BININT", "BININT1", "BININT2", "BINFLOAT"):
            fields.append(value)
        elif name in ("NEWTRUE", "NEWFALSE"):
            fields.append(name == "NEWTRUE")
        else:
            raise ValueError("Unexpected history opcode")
    raise ValueError("Missing history")


def load_run(folder):
    summary = folder / "summary.json"
    checkpoint = folder / "state.pt"
    if summary.is_file():
        return read_json(summary)
    if not checkpoint.is_file():
        return {"history": []}
    try:
        return {"history": checkpoint_history(checkpoint)}
    except (KeyError, ValueError):
        # Use the training environment's weights-only reader if the format changes.
        import numpy as np
        import torch
        torch.set_num_threads(1)
    blob = BytesIO(checkpoint.read_bytes())
    scalar_types = [np._core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]
    with torch.serialization.safe_globals(scalar_types):
        state = torch.load(blob, map_location="cpu", weights_only=True)
    return {"history": state["history"]}


def signature():
    files = [RUN / name for name in ("worker-status.txt", "test_per_seed.json", "test_leaderboard.json")]
    for method, seed in ORDER:
        files.extend(RUN / method / str(seed) / name for name in ("state.pt", "summary.json"))
    return tuple(p.stat().st_mtime_ns if p.is_file() else None for p in files)


def render():
    status = (RUN / "worker-status.txt").read_text(encoding="utf-8-sig").strip()
    rows = {key: load_run(RUN / key[0] / str(key[1])) for key in ORDER}
    counts = {key: len(row["history"]) for key, row in rows.items()}
    done = sum(n for (method, _), n in counts.items() if method in FINALISTS)
    tests = RUN / "test_per_seed.json"
    scored = read_json(tests) if tests.exists() else {}
    current = next((k for k in ORDER if "validation" not in rows[k]), None)
    finished = status == "completed" and (RUN / "test_leaderboard.json").is_file()
    now = datetime.now()
    total_epochs = sum(budget(method) for method, _ in ORDER)
    scope = "CPU + GPU" if RUN.name == "final-gpu" else "CPU runs"
    lines = [
        "NIC  /  Oxford-IIIT Pet     |     Training progress",
        "=" * 79,
        f"Status       {status}    |    Updated {now:%d %b %Y, %H:%M} local time",
        f"Finalists    {done:3d} / 216 epochs  ({done / 216:.1%})    |    3 models x 3 seeds x 24",
        f"{scope:<13}{sum(counts.values()):3d} / {total_epochs} epochs, including controls    |    Test {len(scored)}/{len(ORDER)}",
    ]
    if RUN.name == "final-gpu":
        continuation = read_json(RUN / "continuation.json")
        carried = sum(continuation["start_epochs"].values())
        lines.append(f"Kaggle       {continuation['gpu']}  |  {carried} CPU epochs retained, {total_epochs-carried} on GPU")
    if status.startswith("paused") and (RUN.with_name("final-gpu") / "gpu_completed.json").is_file():
        lines[0] = "NIC  /  Local backup only    |    Final results in ../final-gpu/LIVE_PROGRESS.txt"
        lines += ["", "The full experiment continued on Kaggle. Open notebooks/Final_Results.ipynb",
                  "for the complete comparison. The history below belongs to the CPU backup."]
    elif current:
        method, seed = current
        count = counts[current]
        total = budget(method)
        current_step = f"epoch {count + 1} of {total}" if count < total else "selecting cutoff"
        lines.append(f"Next step    {NAMES[method]}  /  seed {seed}  /  {current_step}")
    if not finished and RUN.name == "final-three" and status in {"full tuning in progress", "frozen test reassessment in progress"}:
        remaining = sum(minutes(m, e) for (m, s), n in counts.items() for e in range(n + 1, budget(m) + 1))
        remaining += 7 * (12 - len(scored))
        low = now + timedelta(minutes=remaining * .85)
        high = now + timedelta(minutes=remaining * 1.2)
        lines.append(f"Estimate     {low:%d %b %H:%M} to {high:%d %b %H:%M} if the PC stays awake")
    if finished:
        lines += ["", "FINAL TEST  /  Averages across three seeds and 3,669 test images",
                  f"{'Model':<24}{'Dice':>9}{'IoU':>9}{'Accuracy':>11}{'Dice gain':>12}{'Acc. gain':>12}"]
        board = read_json(RUN / "test_leaderboard.json")
        base = next(item["pixel_accuracy"] for item in board if item["method"] == "FIXED")
        for item in board:
            lines.append(f"{NAMES[item['method']]:<24}{item['dice']:>9.2%}{item['iou']:>9.2%}"
                         f"{item['pixel_accuracy']:>11.2%}{item['dice_gain_points']:>+9.2f} pp"
                         f"{100 * (item['pixel_accuracy'] - base):>+9.2f} pp")
        lines.append("Gains are percentage points over the same three-seed fixed U-Net.")
    lines += ["", "SEED PROGRESS  /  Completed epochs",
              f"{'Model':<27}" + "".join(f"{s:>12}" for s in SEEDS)]
    for method, label in NAMES.items():
        cells = [f"{counts[method,s]}/{budget(method)}" for s in SEEDS]
        lines.append(f"{label:<27}" + "".join(f"{v:>12}" for v in cells))
    lines += ["", "VALIDATION  /  Completed seeds only, using each selected cutoff and flip setting",
              f"{'Model':<27}{'Seeds':>8}{'Dice':>11}{'IoU':>11}{'Accuracy':>12}"]
    for method, label in NAMES.items():
        scores = [rows[method, s]["validation"] for s in SEEDS if "validation" in rows[method, s]]
        if scores:
            dice, iou, accuracy = (mean(row[k] for row in scores) for k in ("dice", "iou", "pixel_accuracy"))
            lines.append(f"{label:<27}{len(scores):>6}/3{dice:>11.2%}{iou:>11.2%}{accuracy:>12.2%}")
    if finished and (RUN.parents[2] / "notebooks/Final_Results.ipynb").is_file():
        lines += ["", "Saved analysis     notebooks/Final_Results.ipynb",
                  "Detailed report    enhanced/reports/FINAL_PHASE_RESULTS.md"]
    lines += ["", "EPOCH HISTORY  /  Latest first   |   Validation at cutoff 0.50, no flip average",
              f"{'Model':<14}{'Seed':>5}{'Epoch':>9}{'Train loss':>14}{'Dice':>11}{'IoU':>11}{'Accuracy':>12}", "-"*76]
    for method, seed in sorted(ORDER, key=lambda k: (RUN/k[0]/str(k[1])).stat().st_mtime_ns
                               if (RUN/k[0]/str(k[1])).exists() else 0, reverse=True):
        for row in reversed(rows[method, seed]["history"]):
            progress = f"{row['epoch']}/{budget(method)}"
            lines.append(f"{method:<14}{seed:>5}{progress:>9}{row['train_loss']:>14.5f}"
                         f"{row['dice']:>11.2%}{row['iou']:>11.2%}{row['pixel_accuracy']:>12.2%}")
    pending = OUTPUT.with_suffix(".tmp")
    pending.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pending.replace(OUTPUT)
    return finished or status.startswith(("failed", "paused"))


def main():
    global RUN, OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Refresh the saved view once and exit.")
    parser.add_argument("--run", choices=("final-three", "final-gpu"),
                        default="final-gpu" if (RUN.with_name("final-gpu") / "gpu_completed.json").is_file() else "final-three",
                        help="Use final-gpu to show the verified Kaggle continuation after import.")
    args = parser.parse_args()
    if args.run == "final-gpu":
        RUN = RUN.with_name(args.run)
        if not (RUN / "gpu_completed.json").is_file():
            parser.error("Import the verified Kaggle results before displaying final-gpu.")
        OUTPUT = RUN / "LIVE_PROGRESS.txt"
        NAMES["WIDE_UNET"] = "Wide U-Net"
        ORDER.extend(("WIDE_UNET", s) for s in SEEDS)
    last = None
    while True:
        try:
            current = signature()
            if current != last:
                if render() or args.once:
                    return
                last = current
        except (FileNotFoundError, PermissionError, json.JSONDecodeError):
            if args.once:
                raise
        time.sleep(10)


if __name__ == "__main__":
    main()
