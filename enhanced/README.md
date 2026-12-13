# Oxford-IIIT Pet segmentation and final experiments

## Final submission · 13 December 2026

[Final report (PDF)](reports/FINAL_TECHNICAL_REPORT.pdf) · [Editable Word version](reports/FINAL_TECHNICAL_REPORT.docx) · [Baseline comparisons](reports/baseline_comparison.csv) · [Published results](reports/literature_comparison.csv) · [30 sources](reports/reference_index.csv)

[Experiment status](PROGRESS.md) · [Reproduction and verification](REPRODUCIBILITY_GUIDE.md)

The report covers the full project. Page 2 presents the Phase 2 workflow and the Phase 1 and final results side by side. Pages 3–9 cover the gains, training and masks. Pages 10–15 document the CPU controls, pages 16–18 compare published findings and pages 19–23 give conclusions and annotated references.

## Final experiment

**Firefly Algorithm** led the three finalists with **97.84% test Dice** and **98.67% pixel accuracy**. It gained **17.14 percentage points in Dice** and **10.80 in pixel accuracy** over the fixed U-Net. All three finalists exceeded the 10-point target on average for both metrics.

Each score averages 3,669 official Oxford-IIIT Pet test images and three training seeds (501–503). The gains in percentage points (pp) compare models with the fixed U-Net trained on those same seeds.

| Model | Test Dice | Dice gain | IoU | Pixel accuracy | Accuracy gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Firefly Algorithm | 97.84% | +17.14 pp | 96.35% | 98.67% | +10.80 pp |
| Artificial Bee Colony | 97.73% | +17.03 pp | 96.20% | 98.62% | +10.75 pp |
| Bat Algorithm | 97.66% | +16.96 pp | 96.06% | 98.57% | +10.70 pp |
| Wide U-Net | 93.60% | +12.91 pp | 89.48% | 95.99% | +8.13 pp |
| Fixed U-Net | 80.69% | — | 70.57% | 87.87% | — |

The official split was previously examined in earlier phases. These scores are a reassessment. Differences include the effects of pretraining, architecture, resolution, augmentation, training length and tuning.

The run kept 9 completed CPU fits. The remaining training and final test evaluation ran on a Kaggle Tesla T4. The continuation file records the starting epoch of each model.

[Open the final notebook with saved outputs](../notebooks/Final_Results.ipynb) · [Full report](reports/FINAL_PHASE_RESULTS.md) · [Results CSV](reports/final_results.csv)

## Earlier work and historical commands

This work compares nature-inspired hyperparameter search for foreground pet segmentation on Oxford-IIIT Pet. New code and results live under enhanced. The existing Phase 1 and Phase 2 evidence remains in the original directories, with a historical manifest and document archive under enhanced/archive.

## Start here

- [Executive summary](EXECUTIVE_SUMMARY.md)
- [Technical report](reports/FINAL_TECHNICAL_REPORT.pdf) and [editable Word version](reports/FINAL_TECHNICAL_REPORT.docx)
- [Updated literature review](reports/LITERATURE_REVIEW.pdf) and [LaTeX source](reports/LITERATURE_REVIEW.tex)
- [Experimental evidence index](evidence/README.md)
- [Audit and historical evidence](AUDIT_REPORT.md)
- [Improvement plan](IMPROVEMENT_PLAN.md)
- [Experiment protocol](EXPERIMENT_PROTOCOL.md)
- [Reproducibility guide](REPRODUCIBILITY_GUIDE.md)
- [Completed work and protocol scope](PROGRESS.md)
- [Optimizer equations and ACO investigation](optimizer_audit.md)
- [Research paper outline](PAPER_OUTLINE.md)
- [Training notebook](notebooks/Training_and_Optimization.ipynb)
- [Results notebook](notebooks/Results_Analysis.ipynb)

## Environment and commands

Use Python 3.11. Install the historical pinned dependency set recorded in requirements-lock.txt or create a compatible CUDA environment for a larger run. A changed environment can start a new output directory. An existing directory accepts only its registered inputs and environment.

The following commands run from the repository root. Acquire the official Oxford-IIIT Pet data with python -m scripts.prepare_dataset before running Oxford experiments. The synthetic workflow needs no downloaded images.

~~~powershell
python -m pytest -q tests enhanced/tests
python -m enhanced.experiment run --profile smoke --output enhanced/runs/smoke-local --threads 1
python -m enhanced.run_screening
python -m enhanced.ablate --output enhanced/runs/ablation-local --threads 2
python -m enhanced.analyze_validation --run enhanced/runs/cpu-screening --threads 2
~~~

The two real-data exploratory experiments access only the official development split. The full profile trains the historical split of 2,944 images and registers five refit seeds. It requires materially more compute than the CPU screening profile.

~~~powershell
python -m enhanced.reproduce fixed --output enhanced/runs/reproduction-fixed-local
python -m enhanced.reproduce pso --output enhanced/runs/reproduction-pso-local
python -m enhanced.experiment run --profile full --output enhanced/runs/full-local --device cuda
~~~

The full profile has a separate explicit test command. It checks the complete matrix of frozen refit checkpoints before opening the official test split. Oxford test images were inspected previously. The command is suitable for a documented reassessment following validation selection.

~~~powershell
python -m enhanced.experiment test --profile full --output enhanced/runs/full-local --device cuda
~~~

Use the same thread setting, software and device when resuming an existing output. Search replays saved compatible queries and restarts an unfinished candidate fit. Refit summaries point to hashed best checkpoints. An interruption within a refit restarts that refit. Run only one worker per output directory.

## Study interpretation

Compare methods only within a matched model, data and compute profile. Reduced-data validation outcomes estimate relative behavior at that fidelity. They cannot answer whether a new model improves on the historical Phase 1 test threshold. The trimap ignores many true contour pixels, so the boundary proxy carries its scored-image denominator. Training seeds are the paired experimental units in the optimizer comparison.

## Submission archive

The full NIC_Final_Submission.zip includes the source, all reported model weights, the final Kaggle input snapshot, notebooks, scores, figures, reports and a SHA-256 manifest. NIC_Final_Results.zip is the smaller offline reading copy. Neither includes the raw Oxford dataset or a Python environment. The saved outputs are available without training. See the [reproduction guide](REPRODUCIBILITY_GUIDE.md) for rebuilding from the split lists.
