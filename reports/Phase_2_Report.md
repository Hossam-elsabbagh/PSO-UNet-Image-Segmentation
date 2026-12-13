# Particle Swarm Optimization for U-Net Pet Segmentation

DSAI 403 | Project 08 | Phase 2 - Optimization and Experimental Evaluation

## 1. Executive summary

On 3,669 official test images, the fixed baseline scored 0.8084 Dice and 0.7071 IoU. The PSO-selected model scored 0.8547 Dice and 0.7733 IoU. Phase 2 adds 72 real PSO candidate trainings, six matched validation refits, and paired analysis of both original full-model checkpoints.

## 2. Problem description and objectives

Predict pet foreground from an RGB photograph. The research question is whether a limited Particle Swarm Optimization (PSO) search improves a Compact U-Net compared with a fixed AdamW recipe, and what that gain costs.

## 3. NIC algorithm and mathematical formulation

Each particle has three coordinates: log10(learning rate), dropout and log10(weight decay). Coordinates start uniformly within bounds and velocity starts at zero. With independently sampled uniform vectors r1 and r2, the update is v(t+1) = w v(t) + c1 r1 (p - x(t)) + c2 r2 (g - x(t)), followed by x(t+1) = clip(x(t) + v(t+1)). Velocity is reset on clipped coordinates. Personal best p and global best g minimize 1 minus validation Dice. Every particle is evaluated once per round. The fixed round limit terminates the search.

## 4. AI model architecture

The full Compact U-Net uses four encoder stages (16, 32, 64, 128 channels), a 256-channel bottleneck, skip connections, and a symmetric decoder producing one logit per pixel. It has 1,962,625 trainable parameters. Optimization uses AdamW and equal weights on masked binary cross-entropy and soft Dice loss.

## 5. NIC and AI integration

Every candidate starts with fresh weights and the same training randomness within its seed. Its best validation Dice becomes the swarm objective. The winning settings are used to train a fresh model and checkpoint selection uses validation Dice. The held-out labels are accessed only after training decisions are fixed.

## 6. Dataset and preprocessing

Oxford-IIIT Pet contains cat and dog photos from 37 breeds. Fixed seed 42 yields 2,944 training and 736 validation images from the official development split. All 3,669 official test IDs are disjoint. RGB uses bilinear resize and [0, 1] scaling. Trimaps use nearest-neighbor resize. Label 1 means pet, label 2 means background, and label 3 is excluded. Only training uses synchronized random flips.

## 7. Experimental methodology

The main comparison uses the two original full-resolution checkpoints and their verified hashes. Each used 128 by 128 inputs and eight epochs. Phase 2 reproduced their held-out scores from inference. For CPU affordability, the separate sensitivity study uses 256 training and 128 validation images sampled from the fixed development splits, 64 by 64 inputs, narrower channels (8/16/32/64/128), two epochs per candidate, and seeds 42, 137 and 271. The winning study arm is selected by mean best validation Dice, then its per-seed winners and fixed defaults are refit for four epochs on the same study data. Those refits are exploratory validation results.

## 8. Hyperparameter configurations

The full run used 3 particles, 2 rounds, inertia 0.7, and cognitive and social weights of 1.5. Bounds were [0.0001, 0.003] for learning rate, [0, 0.3] for dropout, and [0.000001, 0.001] for weight decay. Its chosen LR was 0.00107176, dropout 0.028253, and decay 0.00084502. The study uses the same bounds and acceleration weights with eight evaluations per arm per seed. Wide uses 4 x 2 with inertia 0.7, deep uses 2 x 4 with inertia 0.7, and low_inertia uses 2 x 4 with inertia 0.35.

## 9. Evaluation metrics

Dice = 2TP / (2TP + FP + FN) and IoU = TP / (TP + FP + FN). Both quantify foreground overlap, with a probability threshold of 0.5 and equal weighting per valid image. Empty foreground on both sides scores one. Pixel FP and FN distinguish excess coverage and missed foreground. Fitness is 1 minus validation Dice. Best-so-far fitness shows convergence, sample SD summarizes seed variability, and wall time captures CPU cost.

## 10. Baseline versus NIC comparison

| Model | Split | Dice | IoU | Train (s) | Search (s) |
| --- | --- | --- | --- | --- | --- |
| Baseline U-Net | validation | 0.8017 | 0.6946 | 1618.9 | 0 |
| PSO-Selected U-Net | validation | 0.8516 | 0.7667 | 1766.5 | 2441.9 |
| Baseline U-Net | test | 0.8084 | 0.7071 | 1618.9 | 0 |
| PSO-Selected U-Net | test | 0.8547 | 0.7733 | 1766.5 | 2441.9 |

Test Dice changed by +4.62 percentage points (+5.72% relative). IoU changed by +6.62 points (+9.37% relative).

## 11. Experimental results

| Study arm | Mean best Dice | SD across seeds | Mean search (s) |
| --- | --- | --- | --- |
| wide | 0.6183 | 0.0264 | 59.2 |
| deep | 0.6321 | 0.0033 | 61.9 |
| low_inertia | 0.6283 | 0.0037 | 59.3 |

The mean winner was deep. The highest individual candidate score was 0.6377 in wide at seed 271. Refit mean paired validation Dice change was +0.51 points. PSO improved 1 of three refits.

| Seed | Model | Dice | IoU | Training (s) |
| --- | --- | --- | --- | --- |
| 42 | baseline | 0.6427 | 0.4963 | 26.2 |
| 42 | pso | 0.6317 | 0.4791 | 29.3 |
| 137 | baseline | 0.6434 | 0.4951 | 25.0 |
| 137 | pso | 0.6415 | 0.4939 | 26.0 |
| 271 | baseline | 0.6073 | 0.4565 | 25.0 |
| 271 | pso | 0.6356 | 0.4900 | 28.1 |

## 12. Graphs and tables

![Figure 1. Best validation Dice at equal search budget. Bars show sample SD.](../results/phase2/search_study.png)

![Figure 2. Paired test differences and the mean comparison.](../results/phase2/test_comparison.png)

![Figure 3. Original full-budget PSO convergence.](../figures/training_curves/pso_convergence.png)

![Figure 4. Original baseline loss curves.](../figures/training_curves/baseline_loss.png)

![Figure 5. Original PSO-selected model loss curves.](../figures/training_curves/pso_final_loss.png)

## 13. Results discussion

The full comparison met the objective for the evaluated model pair. Search plus final PSO training cost 70.1 minutes versus 27.0 minutes for the baseline (2.60x). Original training and search totaled 5827.4 s. The additional searches took 541.1 s and refits took 159.7 s. A wider initial swarm samples more distinct positions early. Deeper swarms spend more of the budget following remembered positions. 9 of nine study searches repeated at least one position, reducing effective exploration. The full search reached its best by evaluation 2 and matched it at evaluation 5. Such plateaus and repeated positions are consistent with stagnation, though the data cannot establish a local or global optimum.

## 14. Error analysis

PSO improved 2,714 images, regressed on 945, and tied on 10. The 5th, 50th and 95th percentiles of paired Dice change were -0.083, +0.029, +0.239. Baseline validation Dice peaked at epoch 7 (0.8017) then dropped to 0.7885 while train Dice rose to 0.8027. This is a warning against blindly choosing the last epoch. The foreground bins below quantify imbalance and show how progress varies with pet area. FP and FN count only valid pixels.

| Foreground fraction | Images | Baseline Dice | PSO Dice | PSO FP | PSO FN |
| --- | --- | --- | --- | --- | --- |
| 0.00-0.25 | 1341 | 0.7441 | 0.8199 | 808 | 170 |
| 0.25-0.50 | 1522 | 0.8499 | 0.8799 | 500 | 669 |
| 0.50-0.75 | 676 | 0.8474 | 0.8742 | 198 | 1650 |
| 0.75-1.00 | 130 | 0.7843 | 0.8161 | 47 | 3580 |

| Image | Selection | Baseline / PSO Dice | PSO FP / FN |
| --- | --- | --- | --- |
| British_Shorthair_258 | largest PSO regression | 0.4726 / 0.0026 | 336 / 5004 |
| wheaten_terrier_48 | largest PSO regression | 0.4570 / 0.0000 | 2985 / 786 |
| great_pyrenees_46 | largest PSO regression | 0.6753 / 0.2540 | 38 / 6598 |
| Bombay_7 | lowest PSO Dice | 0.2790 / 0.0000 | 983 / 3040 |
| Bombay_9 | lowest PSO Dice | 0.1609 / 0.0000 | 4039 / 5803 |
| Egyptian_Mau_20 | lowest PSO Dice | 0.0000 / 0.0000 | 7219 / 0 |

The largest regression was British_Shorthair_258. Its Dice fell by 47.0 points. The PSO mask's dominant error was missed foreground, with 336 false positives and 5004 false negatives among valid pixels.

![Figure 6. Largest regressions and weakest PSO cases. Photos from Oxford-IIIT Pet, CC BY-SA 4.0.](../results/phase2/failure_examples.png)

## 15. Limitations

The full comparison represents one training seed. The three-seed study uses proxy models and one fixed small subset, so its ranking need not transfer to full resolution or new splits. Population and rounds move together between wide and deep. The deep versus low inertia comparison isolates inertia. Post hoc test error inspection cannot supply revised hyperparameters. A matched-budget random search would be needed to attribute improvement to swarm dynamics rather than hyperparameter search generally.

## 16. Conclusion and future work

The measured PSO checkpoint had better average overlap but regressed on some images and required more computation. A confirmatory follow-up should compare matched-budget random search and PSO on multiple development splits and seeds, then reserve untouched data for confirmation.

## 17. References

Kennedy and Eberhart (1995), [Particle swarm optimization](https://doi.org/10.1109/ICNN.1995.488968). Ronneberger, Fischer and Brox (2015), [U-Net](https://arxiv.org/abs/1505.04597). Parkhi et al. (2012), Cats and Dogs, IEEE CVPR, [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/).

## 18. Reproducibility instructions

Install requirements in Python 3.11. Run python -m scripts.prepare_dataset (or use --mirror huggingface). Run python run_phase2.py --no-download to repeat paired inference and resume completed search and refit stages. Use --retrain to recreate the full-model protocol in results/phase2/retrained. Run python -m pytest -q for tests and python -m reports.build_phase2_report for this report. CSV and JSON evidence is in results and results/phase2. Two original checkpoints and six study checkpoints are included.
