"""Package the enhanced study with evidence and a verification manifest."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def members():
    paths = {ROOT / name for name in (
        "README.md", "requirements.txt", "config.json", "pytest.ini",
        "run_phase2.py", "run_optimizer_campaign.py",
        "results/results.csv", "results/experiment_metadata.json",
        "results/best_pso_parameters.json", "results/optimizer_campaign/leaderboard.csv",
        "results/optimizer_campaign/protocol.json", "results/optimizer_campaign/VERIFIED.json",
        "splits/train.txt", "splits/validation.txt", "splits/test.txt",
    )}
    for name in ("baseline_best.pt", "pso_best.pt"):
        optional = ROOT / "checkpoints" / name
        if optional.is_file():
            paths.add(optional)
    for folder, pattern in (("enhanced", "**/*"), ("src", "*.py"), ("scripts", "*.py"), ("tests", "*.py")):
        for path in (ROOT / folder).glob(pattern):
            if (path.is_file() and "__pycache__" not in path.parts and path.suffix not in {".pyc", ".tmp"}
                    and path.name != "running.lock" and not path.name.startswith("~$")):
                paths.add(path)
    return sorted(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination.is_relative_to(ROOT / "enhanced"):
        parser.error("Write the ZIP outside enhanced so it cannot include itself.")
    for report in ("FINAL_TECHNICAL_REPORT.docx", "FINAL_TECHNICAL_REPORT.pdf", "LITERATURE_REVIEW.pdf"):
        if not (ROOT / "enhanced/reports" / report).is_file():
            raise FileNotFoundError(report)
    paths = members()
    checksums = {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}
    manifest = json.dumps({"algorithm": "sha256", "files": checksums}, indent=2, sort_keys=True) + "\n"
    with ZipFile(destination, "x", ZIP_DEFLATED, compresslevel=5) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("SUBMISSION_CHECKSUMS.json", manifest)
    with ZipFile(destination) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set(checksums) | {"SUBMISSION_CHECKSUMS.json"}
        for name, expected in checksums.items():
            with archive.open(name) as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, name
    checksum = sha(destination)
    destination.with_suffix(".zip.sha256").write_text(f"{checksum}  {destination.name}\n", encoding="ascii")
    print(f"Verified {len(paths)} files against SHA-256. {destination.stat().st_size:,} ZIP bytes.")
    print(checksum)


if __name__ == "__main__":
    main()
