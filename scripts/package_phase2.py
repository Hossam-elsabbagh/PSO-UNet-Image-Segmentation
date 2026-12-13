"""Copy verified Phase 2 deliverables to a new, standalone submission folder."""
import shutil
from pathlib import Path

from src.utils import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def main():
    destination = ROOT.parent / "NIC_Phase_2"
    if destination.exists():
        raise FileExistsError(destination)
    fixed = [
        "requirements.txt", "pytest.ini", "config.json", "run_phase2.py",
        "reports/_export_pdf.py", "reports/build_phase2_report.py",
        "reports/Phase_2_Report.md", "reports/Phase_2_Report.pdf",
        "checkpoints/baseline_best.pt", "checkpoints/pso_best.pt",
        "results/experiment_metadata.json", "results/best_pso_parameters.json",
        "results/pso_history.csv", "results/pso_training_history.csv",
        "results/training_history.csv", "results/results.csv",
        "results/phase2/paired_test.csv", "results/phase2/study_refits.csv",
        "figures/training_curves/pso_convergence.png", "figures/training_curves/baseline_loss.png",
        "figures/training_curves/pso_final_loss.png",
    ]
    files = {ROOT / path for path in fixed}
    for pattern in ("src/*.py", "scripts/*.py", "tests/*.py", "splits/*.txt",
                    "figures/architecture/*.mmd", "results/phase2/*"):
        files.update(p for p in ROOT.glob(pattern) if p.is_file() and p.suffix != ".tmp")
    missing = [file for file in files if not file.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    dataset = Path("data/raw/oxford-iiit-pet")
    for folder in ("images", "annotations"):
        if not (ROOT / dataset / folder).is_dir():
            raise FileNotFoundError(ROOT / dataset / folder)
    destination.mkdir()
    for source in sorted(files):
        relative = source.relative_to(ROOT)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if sha256_file(source) != sha256_file(target):
            raise IOError(f"Copy mismatch: {relative}")
    title = "## Phase 2: Optimization and experimental evaluation"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    section = title[1:] + readme.split(title, 1)[1]
    section = section.replace("The raw dataset is acquired separately.",
                              "The clone includes the extracted dataset under `data/raw/`.")
    (destination / "README.md").write_text(section, encoding="utf-8")
    for folder in ("images", "annotations"):
        shutil.copytree(ROOT / dataset / folder, destination / dataset / folder)
    (destination / dataset / "ATTRIBUTION.txt").write_text(
        "Oxford-IIIT Pet, Omkar M. Parkhi, Andrea Vedaldi, Andrew Zisserman, C. V. Jawahar.\n"
        "Source: https://www.robots.ox.ac.uk/~vgg/data/pets/\n"
        "License: CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/\n"
        "Copyright remains with the original image owners. Extracted files are unmodified.\n",
        encoding="utf-8",
    )
    print(f"Copied and verified {len(files)} files in {destination}, plus the submission README")


if __name__ == "__main__":
    main()
