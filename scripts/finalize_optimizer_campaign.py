"""Verify completed campaign artifacts and add them to the Phase 2 submission."""
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.evaluate import load_checkpoint_model
from src.optimizers import DEFAULTS
from src.utils import sha256_file

ROOT = Path(__file__).resolve().parents[1]
REL = Path("results/optimizer_campaign")


def verify_search(out, frozen):
    """Require every registered cohort and candidate budget before evaluating claims."""
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    assert frozen["protocol"] == protocol["signature"]
    final_seeds = set(protocol["final_seeds"])
    assert {row["seed"] for row in frozen["baseline"]} == final_seeds
    for method in frozen["methods"]:
        for track in ("equal", "extended"):
            assert {row["seed"] for row in method[track]} == final_seeds
        for stage, count, budget in zip(
            ("broad", "focused", "extended"), (3, 2, 1), protocol["stage_budgets"]
        ):
            runs = [run for run in method["searches"] if run["stage"] == stage]
            assert len(runs) == count * len(protocol["search_seeds"])
            for seed in protocol["search_seeds"]:
                assert sum(run["seed"] == seed for run in runs) == count
            for run in runs:
                assert len(run["queries"]) == run["query_count"] == budget
                assert run["actual_fits"] + run["cache_hits"] == budget
                assert run["unique_candidates"] == len({tuple(q["point"]) for q in run["queries"]})
                assert run["score"] == max(q["score"] for q in run["queries"])
    registration = json.loads((out / "final_test_registration.json").read_text(encoding="utf-8"))
    assert registration["freeze"] == sha256_file(out / "frozen_selection.json")


def verify_report(out, rows):
    """Cross-check the report table and render each PDF page for copy comparison."""
    report = out / "Phase_2_Report.pdf"
    markdown = (out / "Phase_2_Report.md").read_text(encoding="utf-8")
    for row in rows:
        expected = (f"| {row['method']} | {row['track']} | "
                    f"{float(row['mean_validation_dice']):.4f} | {float(row['test_dice']):.4f} | "
                    f"{float(row['seed_sd_dice']):.4f} | {float(row['test_iou']):.4f} | "
                    f"{100 * float(row['delta_fixed']):+.2f} pp |")
        if expected not in markdown.splitlines():
            raise ValueError(f"Report row differs from the leaderboard: {row['method']} / {row['track']}")
    for figure in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", markdown):
        if not (out / figure).is_file():
            raise FileNotFoundError(out / figure)
    return render_pdf(report)


def render_pdf(report):
    if not report.read_bytes().startswith(b"%PDF-"):
        raise ValueError(f"Invalid PDF: {report}")
    info = subprocess.check_output(["pdfinfo", str(report)], text=True)
    pages = re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)
    if not pages or int(pages[1]) < 1:
        raise ValueError(f"No PDF pages found: {report}")
    fingerprints = []
    for page in range(1, int(pages[1]) + 1):
        rendered = subprocess.check_output(
            ["pdftoppm", "-f", str(page), "-l", str(page), "-singlefile",
             "-scale-to", "730", "-png", str(report)]
        )
        if not rendered.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"PDF page {page} did not render: {report}")
        fingerprints.append(hashlib.sha256(rendered).hexdigest())
    return fingerprints


def verify(root):
    out = root / REL
    frozen = json.loads((out / "frozen_selection.json").read_text(encoding="utf-8"))
    assert {m["method"] for m in frozen["methods"]} == set(DEFAULTS)
    verify_search(out, frozen)
    with (out / "leaderboard.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 25 and all(int(row["repeats"]) == 3 for row in rows)
    expected_keys = {("FIXED", "baseline")} | {
        (method, track) for method in DEFAULTS for track in ("equal", "extended")
    }
    assert {(row["method"], row["track"]) for row in rows} == expected_keys
    scores = {}
    for sidecar in sorted((out / "predictions").glob("*.json")):
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        masks = out / data["path"]
        assert sha256_file(masks) == data["prediction_sha256"]
        cp = out / "checkpoints" / (sidecar.stem + ".pt")
        assert sha256_file(cp) == data["model_sha256"]
        load_checkpoint_model(cp)
        with np.load(masks) as saved:
            shape = tuple(saved["shape"])
            decoded = [np.unpackbits(saved[key], count=int(np.prod(shape))).astype(bool).reshape(shape)
                       for key in ("prediction", "target", "valid")]
            pred, target, valid = decoded
            assert len(saved["ids"]) == len(set(saved["ids"])) == 3669
            axis = (1, 2, 3)
            matches = (pred & target & valid).sum(axis=axis)
            positives = (pred & valid).sum(axis=axis) + (target & valid).sum(axis=axis)
            dice = np.divide(2 * matches, positives, out=np.ones(len(matches)), where=positives > 0)
            union = positives - matches
            iou = np.divide(matches, union, out=np.ones(len(matches)), where=union > 0)
            np.testing.assert_allclose(dice, saved["dice"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(iou, saved["iou"], atol=1e-12, rtol=0)
            np.testing.assert_allclose([dice.mean(), iou.mean()], [data["dice"], data["iou"]])
            scores[sidecar.stem] = (dice.mean(), iou.mean())
    assert len(scores) >= 39
    for row in rows:
        name, track = row["method"], row["track"]
        records = (frozen["baseline"] if name == "FIXED" else
                   next(m[track] for m in frozen["methods"] if m["method"] == name))
        means = np.mean([scores[Path(r["checkpoint"]).stem] for r in records], axis=0)
        np.testing.assert_allclose(means, [float(row["test_dice"]), float(row["test_iou"])])
    pages = verify_report(out, rows)
    print(f"{root.name}: verified {len(scores)} checkpoints and mask files, "
          f"25 leaderboard rows, and {len(pages)} rendered PDF pages.", flush=True)
    return pages


def main():
    destination = ROOT.parent / "NIC_Phase_2"
    if not (destination / "data/raw/oxford-iiit-pet/ATTRIBUTION.txt").is_file():
        raise RuntimeError("The existing standalone clone dataset was not found")
    pages = verify(ROOT)
    paths = [Path(p) for p in ("run_optimizer_campaign.py", "OPTIMIZER_CAMPAIGN.md",
                               "src/optimizers.py", "src/optimizer_evidence.py",
                               "tests/test_optimizer_campaign.py", "requirements.txt",
                               "scripts/finalize_optimizer_campaign.py",
                               "scripts/execute_optimizer_campaign.ps1")]
    if ROOT != destination:
        paths.extend(p.relative_to(ROOT) for p in (ROOT / REL).rglob("*") if p.is_file())
        for relative in paths:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
            if sha256_file(ROOT / relative) != sha256_file(target):
                raise IOError(relative)
        if verify(destination) != pages:
            raise RuntimeError("Rendered report pages differ in the submission copy")
    subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                   cwd=destination, check=True)
    subprocess.run([sys.executable, "-B", "run_optimizer_campaign.py", "--smoke", "--no-download",
                    "--algorithm", "PSO"], cwd=destination, check=True)
    verified = {
        "methods": list(DEFAULTS),
        "leaderboard_rows": 25,
        "test_images_per_model": 3669,
        "standalone_tests": "passed",
        "standalone_smoke": "passed",
        "rendered_pdf_page_sha256": pages,
        "leaderboard_sha256": sha256_file(destination / REL / "leaderboard.csv"),
        "report_sha256": sha256_file(destination / REL / "Phase_2_Report.pdf"),
    }
    for base in {ROOT, destination}:
        out = base / REL
        temp = out / "VERIFIED.tmp"
        temp.write_text(json.dumps(verified, indent=2) + "\n", encoding="utf-8")
        temp.replace(out / "VERIFIED.json")
    print(f"Verified submission: {destination}", flush=True)


if __name__ == "__main__":
    main()
