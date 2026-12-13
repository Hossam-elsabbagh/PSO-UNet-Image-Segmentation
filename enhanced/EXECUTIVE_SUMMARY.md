# Executive summary

**Complete on 13 December 2026.** All three finalists finished 24 epochs on each of seeds 501–503. The final run contains 216/216 finalist epochs and 312/312 epochs including both controls. All 15 checkpoints were evaluated on 3,669 Oxford-IIIT Pet test images each. The local CPU contributed 221 epochs and Kaggle completed 91 on a Tesla T4.

| Model | Test pixel accuracy | Gain vs fixed refit | Test Dice | Test IoU |
| --- | ---: | ---: | ---: | ---: |
| Firefly | 98.67% | +10.80 pp | 97.84% | 96.35% |
| Artificial Bee Colony | 98.62% | +10.75 pp | 97.73% | 96.20% |
| Bat | 98.57% | +10.70 pp | 97.66% | 96.06% |
| Wide U-Net | 95.99% | +8.13 pp | 93.60% | 89.48% |
| Fixed U-Net | 87.87% | Reference | 80.69% | 70.57% |

Gains use percentage points (pp) and unrounded means. All three improved by more than ten accuracy points on average against both the matched fixed refit and the original 87.99% Phase 1 fixed model. Accuracy gains on seed 503 were 9.63–9.74 points. The official split was seen in earlier phases, so this is a reassessment.

[Final report (PDF)](reports/FINAL_TECHNICAL_REPORT.pdf) · [Editable Word version](reports/FINAL_TECHNICAL_REPORT.docx) · [Baseline comparisons](reports/baseline_comparison.csv) · [Published results](reports/literature_comparison.csv) · [30 sources](reports/reference_index.csv)

The final report compares the original U-Net, PSO, both controls, the six-epoch pilots and the three transfer models. Pages 16–18 compare published segmentation results while keeping MRI, three-class masks and binary pet masks distinct.

## Historical and controlled evidence

The original Phase 2 score gap coincided with changes in training set size, resolution, model capacity, epoch budget and search protocol. Its test scores cannot isolate those effects. The enhanced study preserved the historical runs, added a common validation-only model and search protocol, audited and benchmarked all eleven optimizers, and tested architecture and fidelity changes in paired ablations.

## Earlier studies

| Study | Model or method | Split | Dice | IoU |
| --- | --- | --- | ---: | ---: |
| Phase 1 | Fixed | Official test | 80.84% | 70.71% |
| Phase 1 | PSO | Official test | 85.47% | 77.33% |
| Archived Phase 2 | Fixed | Official test reassessment | 66.73% | 52.08% |
| Archived Phase 2 equal | ABC | Official test reassessment | 68.46% | 54.26% |
| Archived Phase 2 extended | BA | Official test reassessment | 69.25% | 55.13% |
| Enhanced CPU screening | Fixed residual GroupNorm U-Net | Development validation | 62.48% | 47.70% |
| Enhanced CPU screening | Random, PSO, ABC, WOA, CS, DE | Development validation | 66.10% | 51.47% |
| Enhanced CPU screening | GWO, ACO, HS | Development validation | 65.84% | 51.07% |
| Enhanced CPU screening | GA | Development validation | 65.83% | 50.97% |
| Enhanced CPU screening | FA | Development validation | 65.76% | 51.17% |
| Enhanced CPU screening | BA | Development validation | 65.56% | 50.76% |

The five leading NIC methods and uniform random chose the same recipe and tied across matched seeds. All 11 NIC methods had a positive observed mean difference against the fixed recipe, ranging from +3.08 to +3.62 percentage points. No NIC method exceeded random search. With three seed pairs the smallest possible exact two-sided p-value was 0.25 and all Holm-adjusted p-values against fixed were 1.0.

The enhanced equal-budget run logged 432 queries, 426 actual candidate fits, 24 promotions and 39 matched refits. Timed fits totaled 8.7 minutes on the two-thread CPU screening profile. ACO's online and batch variants both reached zero Dice in the short single-seed promotion. Historical equal-budget ACO seed 502 predicted empty foreground on all 3,669 images with finite training loss. The archive supports a seed-specific training collapse and leaves its cause unresolved.

The top shared recipe improved mean Dice on 53 of 64 registered development images after pairing across seeds. Eleven regressed. The saved fixed-panel masks show persistent false-positive background regions and missed pet foreground. Only one development image per seed exposed a labeled foreground-background transition eligible for the boundary proxy, so contour improvement remains undetermined.

## Controlled changes

At 128 training images, 64 px and three epochs, GroupNorm raised mean validation Dice from 54.71% to 69.85%. The residual model with GroupNorm reached 70.72% and lowered shared masked BCE plus Dice validation loss from 0.6238 to 0.4884. Focal BCE alone reduced mean Dice in this study. Cosine annealing was nearly level with the fixed schedule.

The separate low-fidelity experiment found that the tiny plain U-Net benefited from more training examples, more epochs or a wider model. Doubling resolution alone had essentially no effect within the same two-epoch budget. These differences describe a deliberately low-resource control and have wide seed variability.

At the separate 192-training-image, 96 px, four-epoch setting, the fixed baseline reached 59.69%, GroupNorm reached 71.16%, and residual GroupNorm reached 71.68% mean validation Dice. The residual model reached 57.63% validation IoU and 0.4000 shared validation loss versus 44.92% and 0.5865 for fixed. The repeated normalization effect is descriptive across three seed pairs per study.

Saved Phase 1 checkpoints reproduced 80.17% fixed and 85.16% PSO Dice on their original 736-image validation split.


## Scope of the final conclusion

The historical calibration run stopped after one epoch at 67.98% validation Dice. The proposed five-seed registry-wide extension was separate from the completed three-finalist experiment. The Firefly configuration gained 12.37 Dice points over the original 85.47% PSO result. This contrast includes a new encoder, training duration and inference procedure. Only a matched search on the same pretrained architecture could isolate the optimizer effect.
