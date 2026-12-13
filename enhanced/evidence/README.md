# Evidence index

## Final study

**Complete on 13 December 2026.** All three finalists finished 24 epochs on each of seeds 501–503. The final run contains 216/216 finalist epochs and 312/312 epochs including both controls. All 15 checkpoints were evaluated on 3,669 Oxford-IIIT Pet test images each. The local CPU contributed 221 epochs and Kaggle completed 91 on a Tesla T4.

[Final report (PDF)](../reports/FINAL_TECHNICAL_REPORT.pdf) · [Editable Word version](../reports/FINAL_TECHNICAL_REPORT.docx) · [Baseline comparisons](../reports/baseline_comparison.csv) · [Published results](../reports/literature_comparison.csv) · [30 sources](../reports/reference_index.csv)

[Selected settings and checkpoint hashes](../runs/final-gpu/frozen.json) · [Per-seed test scores](../runs/final-gpu/test_per_seed.json) · [CPU and GPU history](../runs/final-gpu/continuation.json)

## CPU screening

The [validation leaderboard](../runs/cpu-screening/validation_leaderboard.csv) contains three-seed matched refit results. The [per-seed comparison](../runs/cpu-screening/validation_per_seed.csv) adds training loss, timing, hyperparameters and parameter counts. The [proxy search ledger](../runs/cpu-screening/search.csv) and [promotion table](../runs/cpu-screening/promotion.csv) expose where a candidate did or did not transfer across budgets.

The [validation analysis](../runs/cpu-screening/validation_analysis/) reloaded each of the 39 hashed checkpoints and reproduced its registered development Dice and IoU. It includes 2,496 per-image metric rows, a fixed shared four-image panel, and a paired case table. The [error overlay PDF](../runs/cpu-screening/validation_analysis/segmentation_errors.pdf) labels false positives in red and false negatives in blue. Boundary F1 had one scorable image per seed.

## Controlled ablations

- [Training and architecture controls](../runs/ablation-pilot/ablation_summary.csv)
- [Training fidelity controls](../runs/ablation-fidelity/ablation_summary.csv)
- [Medium-fidelity replication](../runs/ablation-medium/ablation_summary.csv)

Each study has its own registered validation protocol, per-seed records, checkpoint hashes and epoch histories. Compare arms only against their assigned within-study reference.

## Optimizer and archive diagnostics

- [Numerical optimizer control benchmarks](optimizer_benchmark/)
- [Archived ACO training collapse and mask reconstruction](aco_archive_audit.json)
- [Archived ACO mask and learning-curve figures](aco_figures/)
- [Historical preservation manifest](../archive/HISTORICAL_MANIFEST.json)

The benchmark results assess objective functions and query budgets, while the ACO validation collapse illustrates sensitivity of neural training. The official test archives provide historical context.
