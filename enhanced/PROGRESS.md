# Final study and experiment registry

**Complete on 13 December 2026.** All three finalists finished 24 epochs on each of seeds 501–503. The final run contains 216/216 finalist epochs and 312/312 epochs including both controls. All 15 checkpoints were evaluated on 3,669 Oxford-IIIT Pet test images each. The local CPU contributed 221 epochs and Kaggle completed 91 on a Tesla T4.

[Final report (PDF)](reports/FINAL_TECHNICAL_REPORT.pdf) · [Editable Word version](reports/FINAL_TECHNICAL_REPORT.docx) · [Baseline comparisons](reports/baseline_comparison.csv) · [Published results](reports/literature_comparison.csv) · [30 sources](reports/reference_index.csv)

[Completed run](runs/final-gpu/LIVE_PROGRESS.txt) · [Training histories](reports/final_epoch_history.csv) · [Scores by seed](reports/final_per_seed.csv)

## Archived context and preservation

Verified the archived Phase 1 baseline and PSO test records and the Phase 2 fixed, equal and extended tracks. Tagged the original Git head, hashed the historical artifacts, and checked the copied archive against its manifest. The archived ACO collapse and the historical test scores remain available for audit.

## Execution registry

| Run | Track | Evidence status |
| --- | --- | --- |
| runs/smoke-verified | Synthetic CPU integration | Complete. All eleven optimizers, random search, fixed training, promotion, refits, checkpoint hashes and reporting completed. |
| evidence/optimizer_benchmark | Numerical optimizer controls | Complete. 420 runs on Sphere and Rastrigin, 25,200 objective calls. |
| evidence/aco_archive_audit.json | Historical ACO reconstruction | Complete. Exact Dice and IoU reconstructed from hashed historical masks for six refits. |
| runs/reproduction-fixed-42 | Historical full-data fixed recipe | Interrupted after one 13.8-minute calibration epoch. Preserved validation Dice 0.6798406 and checkpoint. |
| runs/pilot | Initially registered Oxford pilot | Interrupted after CPU calibration. Preserved the registered protocol, completed queries and first promotion. |
| runs/cpu-screening | Smaller Oxford matched comparison | Complete. 432 queries, 426 actual candidate fits, 24 promotions and 39 refits. Strict validation-only access. |
| runs/ablation-pilot | Oxford architecture, normalization, loss and scheduler | Complete. Six arms and three paired seeds. Residual GroupNorm reached 0.70718 mean validation Dice. |
| runs/ablation-fidelity | Oxford resolution, capacity, data, duration and flip | Complete. See the registered summary and per-seed checkpoints. |
| runs/ablation-medium | Oxford medium-fidelity architecture check | Complete. See the registered summary and per-seed checkpoints. |
| runs/final-pilot | Transfer pilot | Complete. Three six-epoch finalists, baseline checks and a probability ensemble. |
| runs/final-full/search | Fine-tuning search | Complete. Three archived settings and 24 new proposals, each trained for two epochs. |
| runs/final-gpu | Finalists, fixed and wide controls | Complete. Nine finalist fits and six control fits across three matched seeds. |
| runs/final-gpu/test_per_seed.json | Official test reassessment | Complete. All 15 checkpoints scored after validation selection. |

The separate five-seed comparison of all methods in the November protocol was a proposed extension. It was not executed. The completed December study uses three seeds for each of three finalists and two controls.

## Verification

- 95 automated tests passed in the combined historical and enhanced test suites.
- The synthetic pipeline completed and verified all twelve search methods and the fixed reference.
- The data audit verified 7,349 image and trimap pairs and the reconstructed disjoint split membership.
- Validation-only measurements and archived official test measurements answer different questions.

The saved Phase 1 checkpoints reproduced validation Dice 0.801723 fixed and 0.851560 PSO on all 736 original validation images. The medium-fidelity ablation finished with 0.59690 fixed, 0.71164 GroupNorm and 0.71684 residual GroupNorm mean validation Dice.
