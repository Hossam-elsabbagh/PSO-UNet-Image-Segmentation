"""Build offline results and full submission archives, verifying each entry."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
import json

ROOT = Path(__file__).resolve().parents[1]
FULL = "NIC_Final_Submission.zip"
SMALL = "NIC_Final_Results.zip"
MANIFEST = "SUBMISSION_CHECKSUMS.json"
FOLDERS = (".github", "checkpoints", "enhanced", "figures", "notebooks", "reports", "research_paper",
           "results", "scripts", "splits", "src", "tests")
ROOT_FILES = (".gitattributes", ".gitignore", "config.json", "OPTIMIZER_CAMPAIGN.md",
              "PROGRESS.md", "README.md", "pytest.ini", "requirements.txt",
              "run_optimizer_campaign.py", "run_phase2.py", "NIC_Kaggle_Resume.zip")
EXTENSIONS = {".md",".ipynb",".pt",".npz",".py",".ps1",".yml",".yaml",".json",".jsonl",
              ".txt",".ris",".mmd",".csv",".png",".pdf",".svg",".tex",".docx"}
BLOCK = 1024*1024
INTRO = """# Oxford-IIIT Pet segmentation · saved results

Open enhanced/reports/FINAL_TECHNICAL_REPORT.pdf or its editable Word companion.
Page 2 compares Phase 1 and the final models side by side. Page 3 lists gains against four references.
Published results appear on pages 16–18. The research paper and supporting tables are under research_paper/.
Appendix A on page 10 of the paper summarizes the transition from Phase 2 to the final models.
See enhanced/reports/baseline_comparison.csv, literature_comparison.csv and reference_index.csv for the tables.

Extract this package into one folder. Open notebooks/Final_Results.ipynb in VS Code for the saved analysis.
Kaggle_Execution.ipynb holds the original GPU output. Kaggle_Resume.ipynb is the training source.
The experiment finished all 216 finalist epochs and 312 epochs including controls. The test includes 3,669 images.
FA scored 98.67% pixel accuracy (+10.80 percentage points versus the matched fixed U-Net).
ABC scored 98.62% (+10.75) and BA 98.57% (+10.70). These are three-seed means on the previously examined test split.

This reading copy omits training weights, raw data and the GPU input. The full NIC_Final_Submission.zip includes
the training code, model weights and Kaggle snapshot. No training is needed to view the results.
"""


def inputs():
    for name in ROOT_FILES:
        yield name
    for folder in FOLDERS:
        for p in sorted((ROOT/folder).rglob("*")):
            if p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(ROOT)
            if any(part in {".git",".ipynb_checkpoints","__pycache__", ".pytest_cache",
                            "PSO-UNet-Image-Segmentation"} or part.startswith((".env","~$"))
                   for part in rel.parts):
                continue
            name = rel.as_posix()
            if name.startswith("enhanced/runs/final-three/"):
                continue
            if name.startswith("enhanced/runs/final-full/") and not (
                name.startswith("enhanced/runs/final-full/search/") or
                name == "enhanced/runs/final-full/protocol.json"):
                continue
            if p.name.endswith(".lock.txt"):
                continue
            if p.suffix in EXTENSIONS or p.name in {".gitkeep","historical_documents_and_evidence.zip"}:
                yield name


def reading_copy(name):
    return (name in {"config.json","requirements.txt","enhanced/requirements-lock.txt",
                     "enhanced/final_phase.py","scripts/watch_final_training.py",
                     "results/optimizer_campaign/leaderboard.csv",
                     "enhanced/runs/final-pilot/archived_test_reassessment.json",
                     "enhanced/runs/final-pilot/ensemble/confirmation.json",
                     "notebooks/Final_Results.ipynb","notebooks/Kaggle_Resume.ipynb",
                     "notebooks/Kaggle_Execution.ipynb"}
            or name.startswith(("enhanced/reports/", "research_paper/", "splits/"))
            or (name.startswith("enhanced/runs/final-gpu/") and not name.endswith(".pt")))


def digest(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def verify_zip(path):
    with ZipFile(path) as z:
        checks = json.loads(z.read(MANIFEST))
        names = z.namelist()
        if len(names)!=len(set(names)) or set(names)!=set(checks)|{MANIFEST}:
            raise ValueError("Archive membership differs from manifest")
        for name,expected in checks.items():
            with z.open(name) as f:
                if file_digest(f,"sha256").hexdigest()!=expected:
                    raise ValueError(f"Corrupt archive entry {name}")
    print(f"Read back and verified {len(checks):,} files in {path.name}", flush=True)


def verify_extracted():
    checks = json.loads((ROOT/MANIFEST).read_text(encoding="utf-8"))
    for name,expected in checks.items():
        p = (ROOT/name).resolve()
        if not p.is_relative_to(ROOT) or digest(p)!=expected:
            raise ValueError(f"Unexpected or changed file {name}")
    print(f"Verified {len(checks):,} files in the extracted submission.")


def package(filename, names, extras=None):
    target = ROOT/filename
    temp = target.with_suffix(".zip.part")
    checks = {}
    with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
        for name,data in (extras or {}).items():
            z.writestr(name,data)
            checks[name] = sha256(data).hexdigest()
        for name in names:
            path = ROOT/name
            if name in checks or not path.resolve().is_relative_to(ROOT):
                raise ValueError(name)
            mode = ZIP_STORED if path.suffix in {".pt",".npz",".zip",".docx",".png",".pdf"} else ZIP_DEFLATED
            h = sha256()
            with path.open("rb") as src, z.open(_entry(path,name,mode),"w") as dest:
                for chunk in iter(lambda:src.read(BLOCK), b""):
                    dest.write(chunk)
                    h.update(chunk)
            checks[name] = h.hexdigest()
        sums = "".join(f"{value}  {name}\n" for name,value in sorted(checks.items())).encode()
        z.writestr("SHA256SUMS.txt",sums)
        checks["SHA256SUMS.txt"] = sha256(sums).hexdigest()
        z.writestr(MANIFEST,json.dumps(checks,sort_keys=True,indent=2)+"\n")
    verify_zip(temp)
    archive_hash = digest(temp)
    temp.replace(target)
    target.with_suffix(".zip.sha256").write_text(f"{archive_hash}  {filename}\n",encoding="utf-8")
    print(f"{filename}  {target.stat().st_size:,} bytes  SHA-256 {archive_hash}",flush=True)


def _entry(path,name,mode):
    from zipfile import ZipInfo
    item = ZipInfo.from_file(path, name)
    item.compress_type = mode
    return item


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify-extracted",action="store_true")
    parser.add_argument("--check-zip",type=Path)
    args = parser.parse_args()
    if args.verify_extracted:
        verify_extracted()
    elif args.check_zip:
        verify_zip(args.check_zip)
    else:
        names = list(inputs())
        for prefix,count in (("enhanced/runs/final-gpu/",15),("enhanced/runs/final-full/search/",27)):
            if sum(n.startswith(prefix) and n.endswith("/best.pt") for n in names)!=count:
                raise ValueError(f"Missing weights under {prefix}")
        print(f"Preparing {len(names):,} project files, including {sum(n.endswith('.pt') for n in names)} weights.",flush=True)
        package(SMALL,filter(reading_copy,names),{"README.md":INTRO.encode("utf-8")})
        package(FULL,names)


if __name__=="__main__":
    main()
