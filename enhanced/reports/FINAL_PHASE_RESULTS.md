# Oxford-IIIT Pet segmentation · Final results

[Final report (PDF)](FINAL_TECHNICAL_REPORT.pdf) · [Editable Word version](FINAL_TECHNICAL_REPORT.docx) · [Baseline comparisons](baseline_comparison.csv) · [Published results](literature_comparison.csv) · [30 sources](reference_index.csv)

The report compares the original Phase 1 fixed and PSO models, the three-seed controls and the transfer models. Pages 16–18 align published metrics with this experiment and explain differences in mask definitions.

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

[Executed VS Code notebook](../../notebooks/Final_Results.ipynb) · [Summary CSV](final_results.csv) · [Per-seed results](final_per_seed.csv) · [Every epoch](final_epoch_history.csv)

![Test Dice and accuracy gains compared with the fixed U-Net](figures/final_gains.png)

Bars show means. Dots from top to bottom show seeds 501, 502 and 503. The dashed line marks the 10-point target. The three finalists cleared that mark for Dice on every seed. For pixel accuracy, they cleared it on seeds 501 and 502. On seed 503, their gains ranged from 9.63 to 9.74 points.

## From Phase 2 to the final models

Phase 2 ranked 11 search methods by validation Dice. BA, ABC and FA advanced to a second search with nine settings each. We transferred the selected settings to a U-Net with a pretrained ResNet-18 encoder. Each full fit used 2,944 training images and 24 epochs, up from 512 images and six epochs in Phase 2. We selected the checkpoint, threshold and flip averaging on validation images before scoring the official test split.

[Side-by-side results on page 2 of the technical report](FINAL_TECHNICAL_REPORT.pdf#page=2)

![Phase 1 and final test scores and accuracy gains against the original fixed and PSO U-Nets](figures/phase_comparison.png)

The next controlled comparison would use the same pretrained network, budget and seeds for the three optimizers, fixed settings and random search. An independent test set would check whether the ranking holds.

## Gains against the original project baseline

The original Phase 1 model scored 80.84% Dice and 87.99% pixel accuracy with a single seed. The new fixed U-Net averaged 80.69% Dice and 87.87% pixel accuracy across the same three seeds as the finalists. All gains below use Phase 1 as the reference. Relative changes divide the gain by the original score.

| Model | Dice gain | Pixel accuracy gain | Relative Dice gain | Relative accuracy gain |
| --- | ---: | ---: | ---: | ---: |
| Firefly Algorithm | +16.99 pp | +10.68 pp | +21.02% | +12.14% |
| Artificial Bee Colony | +16.88 pp | +10.63 pp | +20.88% | +12.08% |
| Bat Algorithm | +16.82 pp | +10.58 pp | +20.80% | +12.03% |

## Training and selection

Phase 2 validation Dice ranked the distinct optimizers. Bat Algorithm (BA), Artificial Bee Colony (ABC) and Firefly Algorithm (FA) advanced. Each optimizer evaluated eight nearby settings alongside its archived starting point with 320 training images, 160 validation images and two epochs per configuration. The highest validation Dice determined the recipe.

| Method | Search Dice | Learning rate | Dropout | Weight decay |
| --- | ---: | ---: | ---: | ---: |
| Firefly Algorithm | 86.27% | 0.001043 | 0.1871 | 0.0008385 |
| Artificial Bee Colony | 86.41% | 0.001218 | 0.3791 | 7.514e-06 |
| Bat Algorithm | 85.39% | 0.001595 | 0.1707 | 2.747e-06 |

Each finalist trained a 12,456,209-parameter U-Net with a pretrained ResNet-18 encoder for 24 epochs on 2,944 images. The first eight epochs used 128 × 128 inputs and the last sixteen used 192 × 192. The decoder used the selected initial learning rate and the encoder used one fifth of that rate. Training used AdamW, a cosine schedule, paired flips, brightness and contrast augmentation and a masked BCE plus Dice loss.

The wider residual GroupNorm U-Net trained from scratch for 24 epochs. The fixed U-Net used the historical eight-epoch schedule. The validation set of 736 images selected the checkpoint at a 0.5 threshold, then selected the cutoff and whether to average horizontal-flip predictions for enhanced models. Test evaluation used the frozen selections, a common 128 × 128 output grid and the original trimap exclusion mask.

![Mean validation Dice and training loss over time](figures/final_learning_curves.png)

## Results by seed

Epoch is the validation-selected checkpoint. All nine finalist runs completed 24 epochs each, for 216 total. Flip denotes averaging predictions from the original and horizontally flipped images. Gains above use unrounded inputs.

| Model | Seed | Epoch | Cutoff | Flip | Val. Dice | Test Dice | IoU | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FA | 501 | 24 | 0.50 | Yes | 97.93% | 97.85% | 96.38% | 98.68% |
| FA | 502 | 19 | 0.50 | Yes | 97.71% | 97.80% | 96.30% | 98.63% |
| FA | 503 | 24 | 0.60 | Yes | 97.74% | 97.86% | 96.39% | 98.68% |
| ABC | 501 | 24 | 0.50 | Yes | 97.86% | 97.71% | 96.18% | 98.60% |
| ABC | 502 | 24 | 0.50 | Yes | 97.67% | 97.72% | 96.19% | 98.63% |
| ABC | 503 | 23 | 0.50 | Yes | 97.62% | 97.75% | 96.24% | 98.61% |
| BA | 501 | 18 | 0.50 | Yes | 97.72% | 97.66% | 96.08% | 98.57% |
| BA | 502 | 22 | 0.50 | Yes | 97.60% | 97.63% | 95.98% | 98.55% |
| BA | 503 | 23 | 0.50 | Yes | 97.61% | 97.69% | 96.12% | 98.58% |
| WIDE_UNET | 501 | 24 | 0.50 | Yes | 93.54% | 93.68% | 89.66% | 96.05% |
| WIDE_UNET | 502 | 24 | 0.50 | Yes | 93.25% | 93.46% | 89.21% | 95.94% |
| WIDE_UNET | 503 | 23 | 0.55 | Yes | 93.51% | 93.66% | 89.56% | 96.00% |
| FIXED | 501 | 7 | 0.50 | No | 77.79% | 78.16% | 66.86% | 86.22% |
| FIXED | 502 | 7 | 0.50 | No | 81.35% | 81.90% | 72.15% | 88.43% |
| FIXED | 503 | 8 | 0.50 | No | 81.43% | 82.02% | 72.68% | 88.94% |

## Segmentation examples

Four validation images sampled with random seed 403 show the predictions of training seed 501. Gray marks the ignored trimap band. Coral indicates extra foreground, and gold indicates missed pet pixels. All three finalists missed part of the lower body or tail on the last image.

![Comparison of segmentations on four validation photographs](figures/final_masks.png)

## Interpretation

Differences among the three finalists should be read alongside the seed-level variation. The comparison with the fixed model measures the complete training recipe, including pretraining and additional epochs. The ignored trimap band limits what the scores show about fine fur boundaries.

[Training and evaluation code](../final_phase.py) · [Frozen models and thresholds](../runs/final-gpu/frozen.json) · [Test leaderboard](../runs/final-gpu/test_leaderboard.json)

[Saved Kaggle execution log](../../notebooks/Kaggle_Execution.ipynb) · [Expanded training code](../../notebooks/Kaggle_Resume.ipynb) · [Checkpoint provenance](../runs/final-gpu/continuation.json)

## Earlier six-epoch pilot

Each finalist fine-tuned a 12,456,209-parameter U-Net with an ImageNet-pretrained ResNet-18 encoder. The pilot used 320 training images, one seed, and six epochs per finalist at 128 × 128. The feature encoder used a lower learning rate than the decoder. Training used paired horizontal flips, brightness and contrast augmentation, a cosine learning-rate schedule, and masked BCE plus Dice loss. A 160-image validation subset selected each checkpoint, probability cutoff, and flip averaging. The remaining 576 validation images served as a separate confirmation split.

| Model | Confirmation Dice | IoU | Pixel accuracy | Dice gain vs original fixed |
| --- | ---: | ---: | ---: | ---: |
| Original fixed U-Net | 79.39% | 68.53% | 87.35% | — |
| Original PSO U-Net | 84.33% | 75.65% | 90.49% | +4.94 pp |
| ABC transfer U-Net | 92.56% | 87.36% | 95.89% | +13.17 pp |
| FA transfer U-Net | 92.04% | 86.55% | 95.61% | +12.65 pp |
| BA transfer U-Net | 91.68% | 86.14% | 95.54% | +12.29 pp |

On the 160 tuning images, the original fixed architecture refit on the pilot training subset scored 68.48% Dice. A wider residual GroupNorm U-Net trained from scratch with a different BCE/Dice balance scored 74.40%. The pretrained finalists scored 92.84% to 93.65%. The 576-image comparison above uses the stronger original fixed model trained on all Phase 1 training images.

### Pilot test reassessment

The three pilot checkpoints, thresholds, and flip settings were frozen before scoring the 3,669-image test split. I reproduced the original fixed and PSO results with the same masked evaluation.

| Model | Test Dice | IoU | Pixel accuracy | Dice gain vs original fixed |
| --- | ---: | ---: | ---: | ---: |
| Original fixed U-Net | 80.84% | 70.71% | 87.99% | - |
| Original PSO U-Net | 85.47% | 77.33% | 90.89% | +4.62 pp |
| ABC transfer U-Net | 92.83% | 87.81% | 95.87% | +11.99 pp |
| FA transfer U-Net | 92.61% | 87.40% | 95.69% | +11.77 pp |
| BA transfer U-Net | 92.09% | 86.74% | 95.50% | +11.25 pp |

All three finalists exceeded the 10-point Dice target. ABC led with an 11.99-point Dice gain (14.83% relative) and a 7.88-point pixel-accuracy gain. This reassessment uses one pilot training seed and the previously inspected official split.

A frozen probability ensemble of all three models scored 92.48% Dice on the 576-image confirmation split. ABC alone scored 92.56% on those images in that pilot.

[Archived test scores](../runs/final-pilot/archived_test_reassessment.json) | [Best ABC checkpoint](../runs/final-pilot/ABC/501/best.pt) | [Ensemble confirmation scores](../runs/final-pilot/ensemble/confirmation.json)
