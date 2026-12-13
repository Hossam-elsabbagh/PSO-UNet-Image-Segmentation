"""Verify completed development evidence and immutable archive entries."""

from csv import DictReader
from hashlib import file_digest, sha256
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
import json
import math

ROOT = Path(__file__).resolve().parents[1]
ENHANCED = ROOT / "enhanced"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(DictReader(stream))


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def signed_protocol(directory):
    profile = read(directory / "protocol.json")
    expected = profile.pop("sha256")
    signature = sha256(json.dumps(profile, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if signature != expected:
        raise ValueError(f"Protocol checksum mismatch for {directory}")
    return profile, signature


def verify_experiment(directory):
    registration, signature = signed_protocol(directory)
    profile = registration["profile"]
    complete = read(directory / "completed.json")
    selection_file = directory / "selection.json"
    selection = read(selection_file)
    assert complete["protocol"] == selection["protocol"] == signature
    assert complete["selection_sha256"] == sha(selection_file)
    assert complete["test_access"] is selection["test_access"] is False
    assert not (directory / "test").exists()
    methods = {"FIXED", *profile["methods"]}
    assert set(complete["methods"]) == set(selection["configurations"]) == methods
    expected = {f"refit/{method}/{seed}/best.pt"
                for method in methods for seed in profile["refit_seeds"]}
    assert set(complete["checkpoints"]) == expected
    for relative, checksum in complete["checkpoints"].items():
        checkpoint = directory / relative
        record = read(checkpoint.with_name("summary.json"))
        assert checksum == record["checkpoint_sha256"] == sha(checkpoint)
    results = rows(directory / "validation_per_seed.csv")
    assert {(row["method"], int(row["seed"])) for row in results} == {
        (method, seed) for method in methods for seed in profile["refit_seeds"]
    }
    assert len(results) == len(expected)
    leaderboard = rows(directory / "validation_leaderboard.csv")
    for row in leaderboard:
        values = [float(item["dice"]) for item in results if item["method"] == row["method"]]
        assert math.isclose(float(row["mean_dice"]), mean(values), abs_tol=1e-10)
        assert row["holm_p_fixed"] == "" or 0 <= float(row["holm_p_fixed"]) <= 1
    query_rows = rows(directory / "search.csv")
    nominal = len(profile["methods"]) * len(profile["search_seeds"]) * profile["variants"] * profile["budget"]
    assert sum(int(row["query_count"]) for row in query_rows) == nominal
    assert all(0 < int(row["actual_fits"]) <= profile["budget"] for row in query_rows)
    if registration["splits"]:
        groups = [set(stage["validation"]) for stage in registration["splits"].values()]
        historical_test_ids = set((ROOT / "splits/test.txt").read_text().splitlines())
        assert len(set.union(*groups)) == sum(map(len, groups))
        assert not set.union(*groups).intersection(historical_test_ids)
    evidence = {"query_count": nominal, "actual_fits": sum(int(row["actual_fits"]) for row in query_rows),
                "refit_checkpoints": len(expected), "leaderboard_rows": len(leaderboard),
                "official_test_access": False, "protocol": signature}
    analysis = directory / "validation_analysis"
    if analysis.is_dir():
        for name, expected_sha in read(analysis / "analysis_checksums.json").items():
            assert sha(analysis / name) == expected_sha
        images = rows(analysis / "validation_per_image.csv")
        assert len(images) == len(expected) * profile["refit"]["validation"]
        evidence["scored_checkpoint_image_pairs"] = len(images)
    return evidence


def verify_archive():
    manifest = read(ENHANCED / "archive/HISTORICAL_MANIFEST.json")
    with ZipFile(ENHANCED / "archive/historical_documents_and_evidence.zip") as archive:
        assert json.loads(archive.read("HISTORICAL_MANIFEST.json")) == manifest
        included = {name: info for name, info in manifest["files"].items() if info["copied_to_zip"]}
        assert set(archive.namelist()) == set(included).union({"HISTORICAL_MANIFEST.json"})
        for name, info in included.items():
            with archive.open(name) as data:
                assert file_digest(data, "sha256").hexdigest() == info["sha256"]
    return {"git_head": manifest["git_head"], "historical_files_hashed": len(manifest["files"]),
            "zip_members_checked": len(included)}


def verify_ablation(directory):
    profile, signature = signed_protocol(directory)
    seeds = rows(directory / "seed_metrics.csv")
    arms = rows(directory / "ablation_summary.csv")
    for row in seeds:
        path = directory / row["arm"] / str(row["seed"])
        assert sha(path / "best.pt") == row["checkpoint_sha256"]
        assert sha(path / "history.csv") == row["history_sha256"]
    for arm in arms:
        cohort = [float(row["val_dice"]) for row in seeds if row["arm"] == arm["arm"]]
        assert len(cohort) == int(arm["seeds"])
        assert math.isclose(mean(cohort), float(arm["mean_validation_dice"]), abs_tol=1e-10)
    return {"refits": len(seeds), "arms": len(arms), "protocol": signature}


def main():
    runs = ENHANCED / "runs"
    replay = read(ENHANCED / "evidence/historical_checkpoint_validation.json")
    assert replay["test_access"] is False
    assert {r["recipe"] for r in replay["replayed_validation"]} == {"fixed", "pso"}
    assert all(r["valid_images"] == 736 for r in replay["replayed_validation"])
    result = {
        "historical_archive": verify_archive(),
        "historical_validation_replay": replay,
        "synthetic": verify_experiment(runs / "smoke-verified"),
        "cpu_screening": verify_experiment(runs / "cpu-screening"),
        "ablations": {name: verify_ablation(runs / name) for name in
                      ("ablation-pilot", "ablation-fidelity", "ablation-medium")},
        "report_sha256": {p.name: sha(p) for p in (ENHANCED / "reports").iterdir() if p.suffix in {".docx", ".pdf"}},
    }
    destination = ENHANCED / "evidence/VERIFIED.json"
    destination.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
