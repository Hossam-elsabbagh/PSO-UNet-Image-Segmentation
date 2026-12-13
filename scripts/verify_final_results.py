"""Verify frozen results and the submitted tables offline using Python 3.11+."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "enhanced/runs/final-gpu"
REPORTS = ROOT / "enhanced/reports"
PILOT = ROOT / "enhanced/runs/final-pilot"
NAMES = {"ABC":"Artificial Bee Colony", "BA":"Bat Algorithm", "FA":"Firefly Algorithm",
         "FIXED":"Fixed U-Net", "WIDE_UNET":"Wide U-Net"}
FINALISTS = ("ABC", "BA", "FA")
SEEDS = (501, 502, 503)
METRICS = ("dice", "iou", "pixel_accuracy")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_results():
    assert (RUN/"worker-status.txt").read_text().strip() == "completed"
    protocol = read(RUN/"cpu_protocol.json")
    assert protocol["code"] == checksum(ROOT/"enhanced/final_phase.py")
    assert protocol["profile"] == "full" and set(protocol["finalists"]) == set(FINALISTS)
    assert protocol["target_dice_gain_points"] == 10
    parts = []
    for name, n in (("train",2944),("validation",736),("test",3669)):
        original = (ROOT/f"splits/{name}.txt").read_text().splitlines()
        items = (RUN/f"splits/{name}.txt").read_text().splitlines()
        assert items == original and len(set(items)) == n
        parts.append(set(items))
    assert len(set.union(*parts)) == 2944 + 736 + 3669
    saved = read(RUN/"frozen.json")
    tested = read(RUN/"test_per_seed.json")
    expected = {f"{method}/{seed}" for method in NAMES for seed in SEEDS}
    assert set(saved) == set(tested) == expected
    assert saved == read(RUN/"validation_progress.json")
    epochs_completed = 0
    for key, row in saved.items():
        method, seed = key.split("/")
        fit = read(RUN/key/"summary.json")
        assert all(fit[k] == v for k,v in row.items())
        assert checksum(RUN/key/"best.pt") == row["checkpoint_sha256"]
        n = 8 if method == "FIXED" else 24
        assert row["spec"]["seed"] == int(seed) and row["spec"]["epochs"] == n
        assert [e["epoch"] for e in fit["history"]] == list(range(1,n+1))
        assert all(math.isfinite(e["train_loss"]) and e["images"] == 736 for e in fit["history"])
        assert max(fit["history"],key=lambda e:e["dice"])["epoch"] == row["best_epoch"]
        if method in FINALISTS:
            epochs_completed += n
            picked = read(RUN/"search"/method/"selection.json")
            assert len(picked["trace"]["queries"]) == 8
            assert all(row["spec"][k] == v for k,v in picked["recipe"].items())
        assert row["validation"]["images"] == 736 and tested[key]["images"] == 3669
        assert row["validation"] == max(fit["calibration"], key=lambda s: (s["dice"],not s["flip_tta"],-abs(s["threshold"]-.5)))
        assert all(row["validation"][k] == tested[key][k] for k in ("threshold","flip_tta"))
        assert all(0 <= tested[key][m] <= 1 for m in METRICS)
    assert epochs_completed == 216
    for label, scores in (("test",tested),("validation",{k:v["validation"] for k,v in saved.items()})):
        board = read(RUN/f"{label}_leaderboard.json")
        assert len(board)==len(NAMES) and {r["method"] for r in board} == set(NAMES)
        fixed = statistics.mean(scores[f"FIXED/{s}"]["dice"] for s in SEEDS)
        for row in board:
            group = [scores[f"{row['method']}/{s}"] for s in SEEDS]
            assert row["seeds"] == 3
            for m in METRICS:
                assert math.isclose(statistics.mean(v[m] for v in group),row[m],abs_tol=1e-12)
            delta = row["dice"]-fixed
            assert math.isclose(row["dice_gain_points"],100*delta,abs_tol=1e-10)
            assert math.isclose(row["relative_dice_gain_percent"],100*delta/fixed,abs_tol=1e-10)
            assert row["met_ten_point_target"] == (delta >= .10)
    print(f"Verified all {len(expected)} checkpoints, 216 finalist epochs, splits, calibration and metrics.",flush=True)



def table(name):
    with (REPORTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def close(actual, expected):
    if not math.isclose(float(actual), expected, abs_tol=1e-6):
        raise ValueError(f"Expected {expected}, got {actual}")


def verify_tables():
    scores = read(RUN/"test_per_seed.json")
    board = {r["method"]:r for r in read(RUN/"test_leaderboard.json")}
    info = read(RUN/"gpu_completed.json")
    assert info["checkpoint_count"] == 15
    assert info["frozen_sha256"] == checksum(RUN/"frozen.json")
    assert info["test_sha256"] == checksum(RUN/"test_per_seed.json")
    epoch_rows = table("final_epoch_history.csv")
    epochs = {(r["method"],int(r["seed"]),int(r["epoch"])): r for r in epoch_rows}
    assert len(epochs)==len(epoch_rows)==312
    per = table("final_per_seed.csv")
    assert len(per)==len(scores)==len({(r["method"],r["seed"]) for r in per})
    for row in per:
        method,seed = row["method"],int(row["seed"])
        key = f"{method}/{seed}"
        log = read(RUN/key/"summary.json")
        assert int(row["selected_epoch"])==log["best_epoch"]
        assert row["checkpoint_sha256"]==log["checkpoint_sha256"]
        assert row["horizontal_flip_average"]==str(scores[key]["flip_tta"])
        close(row["threshold"],scores[key]["threshold"])
        close(row["validation_dice_pct"],100*log["validation"]["dice"])
        for m in METRICS:
            close(row[f"test_{m}_pct"],100*scores[key][m])
        for m,col in (("dice","dice"),("pixel_accuracy","pixel")):
            close(row[col+"_gain_vs_matched_fixed_pp"],100*(scores[key][m]-scores[f"FIXED/{seed}"][m]))
        for e in log["history"]:
            cell = epochs[method,seed,e["epoch"]]
            assert cell["selected_checkpoint"]==str(e["epoch"]==log["best_epoch"])
            assert int(cell["resolution"])==(128 if e["epoch"]<=8 else 192)
            close(cell["train_loss"],e["train_loss"])
            for m in METRICS:
                close(cell[f"validation_{m}_pct"],100*e[m])
    means = {r["model"]:r for r in table("final_results.csv")}
    assert set(means)==set(NAMES.values())
    for k,name in NAMES.items():
        for m in METRICS:
            close(means[name][f"test_{m}_pct"],100*board[k][m])
    old = read(PILOT/"archived_test_reassessment.json")
    refs = {"Phase 1 fixed":old["baseline"], "Phase 1 PSO":old["pso"],
            "Fixed refit":board["FIXED"], "Wide refit":board["WIDE_UNET"]}
    contrasts = table("baseline_comparison.csv")
    keys = {(r["reference"],r["finalist"],r["metric"]) for r in contrasts}
    assert len(contrasts)==len(keys)==36
    for r in contrasts:
        m = r["metric"]
        a,b = refs[r["reference"]][m],board[r["finalist"]][m]
        close(r["reference_pct"],100*a)
        close(r["final_pct"],100*b)
        close(r["gain_pp"],100*(b-a))
        close(r["relative_gain_pct"],100*(b/a-1))
    sources = {f"[{r['ref']}]":r["url"] for r in table("reference_index.csv")}
    assert len(sources)==30
    for r in table("literature_comparison.csv"):
        if r["source"]=="Project":
            metrics = board[r["model"]] if r["locator"]=="Final" else old[r["model"]]
            for m,col in (("pixel_accuracy","accuracy"),("dice","dice"),("iou","iou")):
                close(r[col+"_pct"],100*metrics[m])
        else:
            assert sources[r["source"]]==r["source_link_or_path"]
    with ZipFile(REPORTS/"FINAL_TECHNICAL_REPORT.docx") as z:
        assert z.testzip() is None
        links = z.read("word/_rels/document.xml.rels").decode()
        assert all(url in links for url in sources.values())
    for name,digest in read(ROOT/"enhanced/evidence/VERIFIED.json")["report_sha256"].items():
        assert digest==checksum(REPORTS/name),name
    print("Verified 312 epochs, 36 baseline contrasts, 30 reference links and report checksums.")


def verify_snapshot():
    c = read(RUN/"continuation.json")
    assert sum(c["start_epochs"].values())==221
    with ZipFile(ROOT/"NIC_Kaggle_Resume.zip") as z:
        data = z.read("nic_snapshot.json")
        assert hashlib.sha256(data).hexdigest()==c["input_sha256"]
        snapshot = json.loads(data)
        assert set(snapshot["completed"])==set(c["completed_on_cpu"])
        for name,digest in snapshot["sha256"].items():
            with z.open(name) as src:
                assert hashlib.file_digest(src,"sha256").hexdigest()==digest, name
    for k in FINALISTS:
        search = ROOT/"enhanced/runs/final-full/search"/k
        assert read(search/"selection.json")==read(RUN/"search"/k/"selection.json")
        fits = list(search.glob("*/summary.json"))
        assert len(fits)==9
        for f in fits:
            assert read(f)["checkpoint_sha256"]==checksum(f.parent/"best.pt")
    print("Verified the Kaggle input manifest and all 27 local search checkpoints.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all verification checks are active.")
    verify_results()
    verify_tables()
    verify_snapshot()

