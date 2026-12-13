# NIC project reproduction and verification

## Final study · 13 December 2026

Extract the archive before opening it in VS Code. [Final_Results.ipynb](../notebooks/Final_Results.ipynb) stores executed analysis cells, tables, validation masks and learning curves. [Kaggle_Execution.ipynb](../notebooks/Kaggle_Execution.ipynb) preserves the actual GPU log. [Kaggle_Resume.ipynb](../notebooks/Kaggle_Resume.ipynb) contains the training source and a saved results summary. The latter is a GPU runner. Viewing results requires no training.

The full archive includes the original Phase 1 and Phase 2 material, the 27 short search fits, pilot checkpoints, all 15 final weights, the original Kaggle input snapshot and both report formats. The earlier CPU work directories held duplicate checkpoints and paused optimizer states. The package preserves the search records under `enhanced/runs/final-full/search`, the exact continuation inputs inside `NIC_Kaggle_Resume.zip` and the finished models under `enhanced/runs/final-gpu`. The full archive excludes the raw photographs and trimaps, caches, machine-specific workers, a nested old repository checkout, obsolete submission ZIPs and the Python environment. The smaller results archive excludes model binaries and the training environment.

From the extracted full archive, check the results against the weights using Python 3.11 or later. These commands need only the standard library. Run the first command on a clean extraction before regenerating files.

```powershell
python -B -m scripts.package_final_submission --verify-extracted
python -B -m scripts.verify_final_results
```

The checks cover disjoint split IDs, the selected epochs and inference thresholds, all 312 recorded epochs, averages across seeds, 36 baseline differences, the search and Kaggle input hashes, the final weights and report files. To inspect a single model, open the corresponding directory such as [FA 501](runs/final-gpu/FA/501/). The selected epoch and criteria are in summary.json. The best.pt file contains its state dictionary.

## Reproducing the 24-epoch comparison

The December experiment is implemented in [final_phase.py](final_phase.py). It differs from the earlier five-seed design in [experiment.py](experiment.py). The recorded CPU configuration used PyTorch 2.5.1+cpu and the Kaggle continuation used a Tesla T4 with PyTorch 2.11.0+cu130. [Continuation metadata](runs/final-gpu/continuation.json) records each starting epoch. Hardware, library versions and training order may change new scores.

Use the environment and data instructions below first. The original Oxford images and segmentation trimaps can be obtained using `python -m scripts.prepare_dataset` in a working copy. The pretrained ResNet-18 uses the torchvision ImageNet weights. For an independent repeat, use a new output directory. The following commands train again and then reassess the frozen checkpoints. They are unnecessary for viewing the saved results.

```powershell
python -B -m enhanced.final_phase fit --profile full --output enhanced/runs/final-repeat --device auto --threads 4 --batch 16
python -B -m enhanced.final_phase test --profile full --output enhanced/runs/final-repeat --device auto --threads 4 --batch 16
```

For the original continuation workflow, attach the included NIC_Kaggle_Resume.zip as a private Kaggle input to the resume notebook. Its manifest hash matches the saved continuation. Earlier phases already used the same test split. Use validation alone for tuning and read the final test as a reassessment.

## Rebuilding the report and archive

The PDF and DOCX share a single source. The export command uses Microsoft Word on Windows. The packaged report is already rendered. The historical archive verification refreshes the report fingerprints after regeneration.

```powershell
python -m pip install python-docx==1.2.0
python -B -m enhanced.build_report
.\scripts\export_final_report.ps1
python -B -m enhanced.verify_evidence
python -B -m scripts.verify_final_results
python -B -m scripts.package_final_submission
```

## Earlier controlled study

Use this guide from the project root. The [protocol](EXPERIMENT_PROTOCOL.md) describes the comparisons. The [audit](AUDIT_REPORT.md) records historical evidence and the local hardware constraints. Review the active `PROGRESS.md` before relaunching an output directory that might already have a running process.

## Environment

Use Python 3.11 in a virtual environment. The reference CPU environment recorded Python 3.11.9, PyTorch 2.5.1+cpu, torchvision 0.20.1+cpu, NumPy 2.4.6 and Pillow 11.3.0. [Requirements](../requirements.txt) constrain the project's dependencies. Run the following in PowerShell on a clean extraction.

```powershell
py -3.11 -m venv .venv
$NicPython = ".\.venv\Scripts\python.exe"
& $NicPython -m pip install -r requirements.txt
& $NicPython -m pip freeze
& $NicPython -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

On Linux or macOS use `python3.11 -m venv .venv` and `.venv/bin/python` in place of `$NicPython`. Record the package manifest, device and thread count before starting a substantial run. Choose an explicit CPU or CUDA device for reproducibility. The CUDA flag raises an error if CUDA is unavailable.

## Data

The enhanced runners expect `data/raw/oxford-iiit-pet/` with `images/`, `annotations/trainval.txt`, `annotations/test.txt` and `annotations/trimaps/`. Pass `--data-root` the directory *above* `oxford-iiit-pet` for another storage location. If the data are absent, torchvision can fetch them without writing historical result or figure paths.

```powershell
& $NicPython -c "from torchvision.datasets import OxfordIIITPet; OxfordIIITPet(root='data/raw', split='trainval', target_types='segmentation', download=True)"
```

If Oxford download fails, the repository includes an archive mirror with verified expected MD5 values. The acquisition command places the downloaded archives in the standard data folder. It may require several gigabytes of temporary disk space. [Verified mirror implementation](../scripts/prepare_dataset.py).

```powershell
& $NicPython -c "from pathlib import Path; from scripts.prepare_dataset import prepare_verified_mirror; prepare_verified_mirror(Path('data/raw'))"
```

Validation and test preprocessing are deterministic. New run directories hold their own persisted split files and experiment signatures. Keep the local dataset content identical for a resumed run. The project archive stores provenance and evidence without distributing the raw dataset.

## Test the code and the synthetic pipeline

Run both test folders explicitly. The historical default pytest discovery only targets `tests/`.

```powershell
& $NicPython -m pytest tests enhanced/tests -q
& $NicPython -m enhanced.experiment run --profile smoke --threads 2 --device cpu --output enhanced/runs/my-smoke
```

The smoke run should produce `protocol.json`, query logs, selection, promotion and refit summaries, checkpoints, validation tables and `completed.json`. It uses synthetic examples. Repeat the exact command against the same output to check fit/query-level resumption and preserved hashes. Use an unused name to execute a fresh run.

The optimizer benchmark and archive-only ACO analysis do not train segmentation models. Run them in new output paths.

```powershell
& $NicPython -m enhanced.optimizer_benchmark --output enhanced/evidence/my-optimizer-benchmark
& $NicPython -m enhanced.aco_archive_audit --archive results/optimizer_campaign --output enhanced/evidence/my-aco-audit.json
```

The ACO audit reads the historical leaderboard, search/frozen data and per-image predictions and histories. It needs the complete archived campaign evidence to produce the same diagnostics.

## Reproduce the historical recipes on development data

Both reproduction commands train fresh models using the historical train/validation split. They omit official test scoring. The fixed run uses the original fixed parameters. The PSO run reuses the historical frozen recipe from `results/best_pso_parameters.json`. Re-running the search would be a different historical reproduction step. These commands require new output paths and preserve the earlier checkpoints.

```powershell
& $NicPython -m enhanced.reproduce fixed --epochs 8 --seed 42 --threads 4 --device cpu --output enhanced/runs/my-phase1-fixed
& $NicPython -m enhanced.reproduce pso --epochs 8 --seed 42 --threads 4 --device cpu --output enhanced/runs/my-phase1-pso
```

Inspect `history.csv` for epoch-by-epoch Dice, IoU, losses and timing, `summary.json` for the selected validation checkpoint, and `protocol.json` for the configuration and provenance. Compare the new development outcomes with [historical development rows](../results/results.csv). CPU device, thread count and other environment changes can affect exact numerical reproduction.

## Run the enhanced pilot and ablations

```powershell
& $NicPython -m enhanced.experiment run --profile pilot --threads 4 --device cpu --output enhanced/runs/my-pilot
& $NicPython -m enhanced.ablate --threads 2 --device cpu --output enhanced/runs/my-ablation
```

The pilot uses 576 nominal candidate queries, 24 promotion fits and 39 refits. The ablation's default arms compare the fixed model with batch normalization, group normalization, residual blocks, focal loss and cosine scheduling. See `python -m enhanced.ablate --help` for matching references and the optional width, sample count, resolution, epoch and augmentation controls. Keep these validation comparisons distinct from the historical test rows.

| Output | Read it for |
| --- | --- |
| `protocol.json` | Effective profile, code and data digests, ordered splits and environment |
| `search/<method>/<control>/<seed>/queries/*.json` | Ordered normalized candidates, proxy histories, fit statistics and cache reuse |
| `search.csv` | Actual versus nominal search budget and recorded candidate time |
| `promotion.csv` | Selected recipe and its matching proxy and promotion validation scores |
| `promote/…` and `refit/…` | Selected checkpoints, full per-epoch histories and fit summaries |
| `selection.json`, `completed.json` | Frozen recipe, completed checkpoint identities and verification digests |
| `validation_per_seed.csv`, `validation_leaderboard.csv` | Paired fixed and random comparisons and uncertainty |
| `seed_metrics.csv`, `ablation_summary.csv` | Ablation-specific paired metrics and controls |
| `failures.jsonl` or `failure.json` | Recorded run failures |

The enhanced runner resumes successful fits and replays completed candidate queries after checking compatibility. An interrupted fit may restart from fresh initialization because the historical training routine does not persist full RNG and optimizer states mid-fit. A stale `running.lock` after forced process termination needs a human check of the recorded PID and command line before removal. Leave it in place while its owning task is running. Preserve evidence from interrupted runs and use fresh directories after any change in profile, code, device, environment or data.

## Full comparison and official Oxford reassessment

First budget the full profile on a suitable machine. It has 3,456 nominal proxy queries, 108 promotion fits and 65 full-data refits. Six-to-eight epoch historical fits already took roughly 27 minutes for one full baseline on the audit CPU. The full profile is more expensive per refit, so do not extrapolate from the smoke timings. Use measured pilot rates and a resource budget. None of these instructions represents a completed full run.

```powershell
& $NicPython -m enhanced.experiment run --profile full --threads 4 --device cuda --output enhanced/runs/my-full
```

Review the full validation output and `completed.json`. Once that frozen comparison is complete, explicitly request test evaluation with the same profile, output, threads, device and data.

```powershell
& $NicPython -m enhanced.experiment test --profile full --threads 4 --device cuda --output enhanced/runs/my-full
```

The test command verifies frozen selections and the completed checkpoint hashes before opening the official evaluation pool. It rejects pilot and smoke profiles. Keep test outputs in `<run>/test/`. They include a signed test protocol, seed-level and per-image scores, and sampled masks. Report the final official split as a reassessment because earlier experiments inspected these images. Keep test evidence separate from development optimization and make any later methodology changes in a new research cycle with fresh independent evaluation data.

## Verify the historical archive and use the notebooks

[The historical ZIP](archive/historical_documents_and_evidence.zip) includes an embedded JSON manifest. Each entry with `copied_to_zip: true` should exist and match its SHA-256. Entries with `copied_to_zip: false` record local files such as checkpoints or packed masks. To verify the byte-level match of included files, save the following as a temporary script and invoke it from the project root. It reads files without extracting them.

```python
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

folder = Path("enhanced/archive")
with ZipFile(folder / "historical_documents_and_evidence.zip") as archive:
    embedded = json.loads(archive.read("HISTORICAL_MANIFEST.json"))
    outer = json.loads((folder / "HISTORICAL_MANIFEST.json").read_text(encoding="utf-8"))
    assert embedded == outer
    expected = {name for name, info in outer["files"].items() if info["copied_to_zip"]}
    assert set(archive.namelist()) == expected | {"HISTORICAL_MANIFEST.json"}
    for name in sorted(expected):
        with archive.open(name) as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == outer["files"][name]["sha256"]
    print(f"Verified {len(expected)} archived entries")
```

The historical [Phase 2 results notebook](../notebooks/phase2.ipynb) reads saved campaign artifacts and reconstructs the prior figures and comparisons. Open it with the project Python kernel from the complete extraction. Install `ipykernel` in the project environment if your notebook editor requires it (`& $NicPython -m pip install ipykernel` in PowerShell). The [enhanced results notebook](notebooks/Results_Analysis.ipynb) reads saved files and reports incomplete runs explicitly. The [training notebook](notebooks/Training_and_Optimization.ipynb) uses the same isolated run paths and protocol checks as the command-line runner. All model operations in that notebook are disabled by default. Archived metrics and figures can be inspected without installing a GPU runtime or re-running the models.

## Reproduce the smaller CPU screening

Run python -m enhanced.run_screening --threads 2 from the project root. It uses enhanced/configs/cpu-screening.json and writes enhanced/runs/cpu-screening by default. For an independent rerun, supply --output enhanced/runs/my-screening. Score its frozen development refits separately with python -m enhanced.analyze_validation --run enhanced/runs/cpu-screening --threads 2. The profile has no official test entry point.

## Rebuild evidence files and reports

From the repository root with the experiment environment active:

~~~powershell
python -m enhanced.verify_historical_models
python -m enhanced.plot_ablations
python -m enhanced.verify_evidence
~~~

The first command uses archived Phase 1 checkpoints and the original development validation split. It does inference only. The results notebook can inspect the saved output without either the dataset or the checkpoint binaries. The second command needs the three completed ablation runs named in the evidence index.

The technical report generator requires python-docx 1.2.0. Run python -m enhanced.build_report with that library installed, then open the resulting DOCX in Word and export PDF. The supplied PDF was exported from the DOCX with Word and rasterized for layout review. The standalone literature review is maintained as a separate LaTeX document.
