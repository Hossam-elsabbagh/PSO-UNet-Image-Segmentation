# Phase 2 - Eleven optimizers for U-Net pet segmentation

DSAI 403 | Project 08 | Oxford-IIIT Pet

## 1. Objective and baselines

The objective was to maximize foreground overlap with a common Compact U-Net and masked BCE + Dice loss. The fixed AdamW recipe and equal-budget random search are the primary references. The original full-size checkpoints remain separate historical evidence (test Dice 0.8084 baseline and 0.8547 PSO). The new campaign uses a narrower model and its own common training protocol.

## 2. Frozen protocol and limitations

All methods searched log learning rate, dropout and log weight decay under identical model bounds. Proxy training used 96 images and 96 disjoint development examples. Refits used the same 512 training and 640 additional validation examples for every method, with three independent training seeds. Three seeds balance CPU cost and coverage. Previously inspected Oxford official test images were accessed for this campaign only after freezing selection. The result is a reassessment, and a separate untouched dataset is still required for external confirmation. Average Dice is the primary metric, a gain of at least 0.01 is the practical threshold, and IoU and computational cost are secondary.

## 3. Methods and optimizer controls

PSO uses inertia PSO with clamped velocity. [Primary source](https://doi.org/10.1109/ICNN.1995.488968)

GWO uses three-leader grey wolf with a linearly decreasing coefficient by default. [Primary source](https://doi.org/10.1016/j.advengsoft.2013.12.007)

ACO uses continuous ACOR with a ranked Gaussian solution archive. [Primary source](https://doi.org/10.1016/j.ejor.2006.06.046)

ABC uses employed and onlooker phases with abandonment scouts. [Primary source](https://doi.org/10.1007/s10898-007-9149-x)

FA uses best brighter peer per firefly per sweep (one-peer variant). [Primary source](https://doi.org/10.1007/978-3-642-04944-6_14)

WOA uses encircling, random-whale search and logarithmic spiral. [Primary source](https://doi.org/10.1016/j.advengsoft.2016.01.008)

BA uses frequency and velocity, local pulse walk and loudness acceptance. [Primary source](https://arxiv.org/abs/1004.4170)

CS uses Mantegna Levy flight, random nest competition and random abandonment. [Primary source](https://arxiv.org/abs/1003.1594)

GA uses real-coded generational tournament GA with BLX crossover and elitism. [Primary source](https://doi.org/10.7551/mitpress/1090.001.0001)

DE uses DE/rand/1/bin or DE/best/1/bin. [Primary source](https://doi.org/10.1023/A:1008202821328)

HS uses continuous harmony memory and pitch adjustment. [Primary source](https://doi.org/10.1177/003754970107600201)

RANDOM uses uniform random search in normalized space.

## 4. Equal budget and additional search

Three broad control variants received 12 queries per seed, two focused variants received 16, and the separately reported extension received 24. For three seeds this gives 204 equal-budget and 72 additional queries per method. The control options are registered in protocol.json. Final configurations were chosen using development scores and a median-performing search seed, before frozen checkpoint evaluation. Repeated points inside a run can reuse exact compatible evaluations, so recorded fits may be fewer than queries. The study stops at fixed budgets, including one extension per method. The recorded eight-query plateau window is descriptive.

## 5. Results

| Method | Track | Val Dice | Test Dice | Seed SD | Test IoU | Dice gain vs fixed |
|---|---|---|---|---|---|---|
| FIXED | baseline | 0.6703 | 0.6673 | 0.0042 | 0.5208 | +0.00 pp |
| PSO | equal | 0.6686 | 0.6644 | 0.0019 | 0.5182 | -0.29 pp |
| PSO | extended | 0.6557 | 0.6593 | 0.0339 | 0.5167 | -0.79 pp |
| GWO | equal | 0.6676 | 0.6669 | 0.0060 | 0.5197 | -0.04 pp |
| GWO | extended | 0.6676 | 0.6669 | 0.0060 | 0.5197 | -0.04 pp |
| ACO | equal | 0.4457 | 0.4425 | 0.3815 | 0.3458 | -22.48 pp |
| ACO | extended | 0.6557 | 0.6593 | 0.0339 | 0.5167 | -0.79 pp |
| ABC | equal | 0.6819 | 0.6846 | 0.0211 | 0.5426 | +1.74 pp |
| ABC | extended | 0.6819 | 0.6846 | 0.0211 | 0.5426 | +1.74 pp |
| FA | equal | 0.6753 | 0.6743 | 0.0220 | 0.5297 | +0.70 pp |
| FA | extended | 0.6557 | 0.6593 | 0.0339 | 0.5167 | -0.79 pp |
| WOA | equal | 0.6742 | 0.6753 | 0.0211 | 0.5323 | +0.81 pp |
| WOA | extended | 0.6742 | 0.6753 | 0.0211 | 0.5323 | +0.81 pp |
| BA | equal | 0.6673 | 0.6623 | 0.0009 | 0.5149 | -0.50 pp |
| BA | extended | 0.6896 | 0.6925 | 0.0073 | 0.5513 | +2.52 pp |
| CS | equal | 0.6691 | 0.6643 | 0.0009 | 0.5171 | -0.30 pp |
| CS | extended | 0.6691 | 0.6643 | 0.0009 | 0.5171 | -0.30 pp |
| GA | equal | 0.6739 | 0.6728 | 0.0153 | 0.5281 | +0.55 pp |
| GA | extended | 0.6557 | 0.6593 | 0.0339 | 0.5167 | -0.79 pp |
| DE | equal | 0.6685 | 0.6707 | 0.0219 | 0.5273 | +0.34 pp |
| DE | extended | 0.6557 | 0.6593 | 0.0339 | 0.5167 | -0.79 pp |
| HS | equal | 0.6673 | 0.6623 | 0.0009 | 0.5149 | -0.50 pp |
| HS | extended | 0.6557 | 0.6593 | 0.0339 | 0.5167 | -0.79 pp |
| RANDOM | equal | 0.6669 | 0.6632 | 0.0046 | 0.5153 | -0.41 pp |
| RANDOM | extended | 0.6669 | 0.6632 | 0.0046 | 0.5153 | -0.41 pp |

![Equal-budget performance and extension convergence](comparison.png)

![Performance against observed search cost](cost_performance.png)

![Optimizer control sensitivity and search budget scaling](sensitivity_scaling.png)

![Training and validation learning curves](training_curves.png)

## 6. Configuration and compute

PSO used 276 queries and 259 actual fits in 1006.3 candidate seconds. Equal model: {'learning_rate': 0.00073070269316948, 'dropout': 0.22165160629739306, 'weight_decay': 0.0007685305022686438}. Extended model: {'learning_rate': 0.002774280556423658, 'dropout': 0.041877725001740106, 'weight_decay': 7.006504900400284e-06}.

GWO used 276 queries and 276 actual fits in 822.6 candidate seconds. Equal model: {'learning_rate': 0.003000000000000001, 'dropout': 0.21460940555440342, 'weight_decay': 0.001}. Extended model: {'learning_rate': 0.003000000000000001, 'dropout': 0.21460940555440342, 'weight_decay': 0.001}.

ACO used 276 queries and 276 actual fits in 1079.0 candidate seconds. Equal model: {'learning_rate': 0.0028042985017576135, 'dropout': 0.06355443826794116, 'weight_decay': 4.834757367865987e-06}. Extended model: {'learning_rate': 0.002774280556423658, 'dropout': 0.041877725001740106, 'weight_decay': 7.006504900400284e-06}.

ABC used 276 queries and 275 actual fits in 1087.7 candidate seconds. Equal model: {'learning_rate': 0.002129104165973779, 'dropout': 0.29753608992472724, 'weight_decay': 1.3340607449609383e-05}. Extended model: {'learning_rate': 0.002129104165973779, 'dropout': 0.29753608992472724, 'weight_decay': 1.3340607449609383e-05}.

FA used 276 queries and 276 actual fits in 889.2 candidate seconds. Equal model: {'learning_rate': 0.0010425231801634868, 'dropout': 0.18709563279414773, 'weight_decay': 0.0008385019198494992}. Extended model: {'learning_rate': 0.002774280556423658, 'dropout': 0.041877725001740106, 'weight_decay': 7.006504900400284e-06}.

WOA used 276 queries and 269 actual fits in 729.9 candidate seconds. Equal model: {'learning_rate': 0.0021811034823102132, 'dropout': 0.2400896183688238, 'weight_decay': 0.001}. Extended model: {'learning_rate': 0.0021811034823102132, 'dropout': 0.2400896183688238, 'weight_decay': 0.001}.

BA used 276 queries and 276 actual fits in 748.2 candidate seconds. Equal model: {'learning_rate': 0.0005012121354141427, 'dropout': 0.16846622834292704, 'weight_decay': 3.641776358217896e-06}. Extended model: {'learning_rate': 0.003000000000000001, 'dropout': 0.0651737538144738, 'weight_decay': 4.533653695063933e-06}.

CS used 276 queries and 276 actual fits in 753.7 candidate seconds. Equal model: {'learning_rate': 0.0006462348429975315, 'dropout': 0.14745682992882983, 'weight_decay': 6.507523653188746e-05}. Extended model: {'learning_rate': 0.0006462348429975315, 'dropout': 0.14745682992882983, 'weight_decay': 6.507523653188746e-05}.

GA used 276 queries and 261 actual fits in 707.1 candidate seconds. Equal model: {'learning_rate': 0.0010776371064147212, 'dropout': 0.2546645883261198, 'weight_decay': 0.0005695218470471288}. Extended model: {'learning_rate': 0.002774280556423658, 'dropout': 0.041877725001740106, 'weight_decay': 7.006504900400284e-06}.

DE used 276 queries and 274 actual fits in 748.0 candidate seconds. Equal model: {'learning_rate': 0.003000000000000001, 'dropout': 0.07048807587446777, 'weight_decay': 6.911225042947683e-06}. Extended model: {'learning_rate': 0.002774280556423658, 'dropout': 0.041877725001740106, 'weight_decay': 7.006504900400284e-06}.

HS used 276 queries and 275 actual fits in 753.2 candidate seconds. Equal model: {'learning_rate': 0.0005012121354141427, 'dropout': 0.16846622834292704, 'weight_decay': 3.641776358217896e-06}. Extended model: {'learning_rate': 0.002774280556423658, 'dropout': 0.041877725001740106, 'weight_decay': 7.006504900400284e-06}.

RANDOM used 276 queries and 276 actual fits in 755.5 candidate seconds. Equal model: {'learning_rate': 0.001019852285134466, 'dropout': 0.09912108290406473, 'weight_decay': 1.6634732913365751e-06}. Extended model: {'learning_rate': 0.001019852285134466, 'dropout': 0.09912108290406473, 'weight_decay': 1.6634732913365751e-06}.


## 7. Results discussion and errors

Paired bounds in the leaderboard resample image and seed indices jointly, with a multiple-comparison adjustment. Three seeds limit precision. Best-score changes use percentage points. Regression counts use the mean paired change for each image. Per-image CSVs record Dice, IoU, true positives, false positives and false negatives. NPZ files store stable identifiers, foreground masks and valid pixels. Example panels include three fixed random cases and the largest paired regression. Photos are from [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) under CC BY-SA 4.0.

PSO (equal): no demonstrated meaningful improvement over fixed; 1959 images regressed vs fixed. Dice difference vs random +0.12 points.

PSO (extended): inconclusive vs fixed; 2084 images regressed vs fixed. Dice difference vs random -0.38 points.

GWO (equal): no demonstrated meaningful improvement over fixed; 2128 images regressed vs fixed. Dice difference vs random +0.37 points.

GWO (extended): no demonstrated meaningful improvement over fixed; 2128 images regressed vs fixed. Dice difference vs random +0.37 points.

ACO (equal): no demonstrated meaningful improvement over fixed; 3658 images regressed vs fixed. Dice difference vs random -22.07 points.

ACO (extended): inconclusive vs fixed; 2084 images regressed vs fixed. Dice difference vs random -0.38 points.

ABC (equal): inconclusive vs fixed; 1463 images regressed vs fixed. Dice difference vs random +2.14 points.

ABC (extended): inconclusive vs fixed; 1463 images regressed vs fixed. Dice difference vs random +2.14 points.

FA (equal): inconclusive vs fixed; 1585 images regressed vs fixed. Dice difference vs random +1.11 points.

FA (extended): inconclusive vs fixed; 2084 images regressed vs fixed. Dice difference vs random -0.38 points.

WOA (equal): inconclusive vs fixed; 1596 images regressed vs fixed. Dice difference vs random +1.21 points.

WOA (extended): inconclusive vs fixed; 1596 images regressed vs fixed. Dice difference vs random +1.21 points.

BA (equal): no demonstrated meaningful improvement over fixed; 2370 images regressed vs fixed. Dice difference vs random -0.09 points.

BA (extended): demonstrated improvement over fixed; 1373 images regressed vs fixed. Dice difference vs random +2.93 points.

CS (equal): no demonstrated meaningful improvement over fixed; 2279 images regressed vs fixed. Dice difference vs random +0.11 points.

CS (extended): no demonstrated meaningful improvement over fixed; 2279 images regressed vs fixed. Dice difference vs random +0.11 points.

GA (equal): inconclusive vs fixed; 1445 images regressed vs fixed. Dice difference vs random +0.96 points.

GA (extended): inconclusive vs fixed; 2084 images regressed vs fixed. Dice difference vs random -0.38 points.

DE (equal): inconclusive vs fixed; 1839 images regressed vs fixed. Dice difference vs random +0.75 points.

DE (extended): inconclusive vs fixed; 2084 images regressed vs fixed. Dice difference vs random -0.38 points.

HS (equal): no demonstrated meaningful improvement over fixed; 2370 images regressed vs fixed. Dice difference vs random -0.09 points.

HS (extended): inconclusive vs fixed; 2084 images regressed vs fixed. Dice difference vs random -0.38 points.

RANDOM (equal): no demonstrated meaningful improvement over fixed; 2252 images regressed vs fixed. Dice difference vs random +0.00 points.

RANDOM (extended): no demonstrated meaningful improvement over fixed; 2252 images regressed vs fixed. Dice difference vs random +0.00 points.

## 8. Reproduce

Install requirements in Python 3.11, prepare Oxford-IIIT Pet, then run python run_optimizer_campaign.py --no-download --resume. Use --algorithm NAME for one method or --report-only to rebuild this report. The full experiment protocol, convergence, and validation-selected parameters are saved as JSON.
