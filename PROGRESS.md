# Final experiment status

**Complete on 13 December 2026.** All three finalists finished 24 epochs on each of seeds 501–503. The final run contains 216/216 finalist epochs and 312/312 epochs including both controls. All 15 checkpoints were evaluated on 3,669 Oxford-IIIT Pet test images each. The local CPU contributed 221 epochs and Kaggle completed 91 on a Tesla T4.

| Model | Test pixel accuracy | Gain vs fixed refit | Test Dice | Test IoU |
| --- | ---: | ---: | ---: | ---: |
| Firefly | 98.67% | +10.80 pp | 97.84% | 96.35% |
| Artificial Bee Colony | 98.62% | +10.75 pp | 97.73% | 96.20% |
| Bat | 98.57% | +10.70 pp | 97.66% | 96.06% |
| Wide U-Net | 95.99% | +8.13 pp | 93.60% | 89.48% |
| Fixed U-Net | 87.87% | Reference | 80.69% | 70.57% |

Gains use percentage points (pp) and unrounded means. All three improved by more than ten accuracy points on average against both the matched fixed refit and the original 87.99% Phase 1 fixed model. Accuracy gains on seed 503 were 9.63–9.74 points. The official split was seen in earlier phases, so this is a reassessment.

[Final report (PDF)](enhanced/reports/FINAL_TECHNICAL_REPORT.pdf) · [Editable Word version](enhanced/reports/FINAL_TECHNICAL_REPORT.docx) · [Baseline comparisons](enhanced/reports/baseline_comparison.csv) · [Published results](enhanced/reports/literature_comparison.csv) · [30 sources](enhanced/reports/reference_index.csv)

[Open saved results in VS Code](notebooks/Final_Results.ipynb) · [Every epoch](enhanced/reports/final_epoch_history.csv) · [Execution registry](enhanced/PROGRESS.md) · [Kaggle log](notebooks/Kaggle_Execution.ipynb)

## Earlier phases

The [original PSO run](reports/RUN_STATUS.md) and the [optimizer campaign](results/optimizer_campaign/leaderboard.csv) are complete. The [final GPU directory](enhanced/runs/final-gpu/) contains the authoritative test scores and weights. Earlier CPU folders are retained as snapshots. No training needs to resume to view the final results.
