# Enhanced NIC experiment protocol

> Historical Phase 2 document from November 2026. The final three-model experiment finished on 13 December. See the [final protocol and results](reports/FINAL_TECHNICAL_REPORT.pdf) and [execution registry](PROGRESS.md) for the completed work.

Protocol description dated 29 November 2026. Each executed run records its exact inputs in its own `protocol.json`. Presence of a profile in the repository describes a runnable design. See `completed.json` and the corresponding tables for evidence of completion.

## Question and outcomes

Estimate the value of nature-inspired hyperparameter search under a matched U-Net training budget. Use the prior 0.854659 Dice and 0.773328 IoU as historical benchmarks. The primary optimization score is mean per-image validation Dice at the best validation checkpoint. A minimization formulation would report `1 − Dice`. Comparisons against the fixed recipe and uniform random search isolate the cost and benefit of adaptive proposals within a profile. Use an absolute change of 0.01 Dice as a practical guide. Treat smaller gains and uncertain estimates accordingly. The historical benchmark never enters the objective, selection or continuation criteria. [Historical audit](AUDIT_REPORT.md).

## Dataset and fidelity

Oxford-IIIT Pet uses the preserved seed-42 partition of the official trainval pool into 2,944 training and 736 validation IDs. The sorted training views come from seed-2319 samples of the training pool. A deterministic shuffle of the validation pool using seed 24601 supplies disjoint consecutive slices for proxy, promotion and refit validation. The official test pool has 3,669 images. It was inspected in earlier work and serves as a reassessment after freeze. Stronger external confirmation needs independent data that this project has not previously inspected.

The dataset produces a resized RGB tensor, a binary pet mask, and a mask of valid pixels. Use bilinear RGB resizing, nearest-neighbor trimap resizing and a training-only synchronized horizontal flip, with the same transforms within each fidelity. Foreground is trimap label 1, background is label 2, and label 3 is excluded. All new search methods in a given stage share the stage's residual U-Net, GroupNorm, bilinear upsampling, AdamW, equal masked BCE and Dice weights, batch size and epoch budget. The separate reproduction uses the historical Compact U-Net and the full original training and development sizes. [Code](experiment.py), [preprocessing](../src/preprocessing.py), [historical replay](reproduce.py).

| Profile | Stage | Train | Validation | Resolution | Base width | Encoder levels | Epochs | Batch |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic smoke | Proxy, promotion, refit each | 4 | 4 | 16 | 4 | 3 | 1 | 2 |
| Oxford pilot | Proxy | 64 | 64 | 64 | 4 | 3 | 2 | 16 |
| Oxford pilot | Promotion | 160 | 96 | 80 | 8 | 3 | 3 | 16 |
| Oxford pilot | Refit | 256 | 192 | 96 | 8 | 3 | 4 | 16 |
| Oxford full | Proxy | 256 | 96 | 96 | 8 | 3 | 5 | 16 |
| Oxford full | Promotion | 768 | 128 | 128 | 16 | 4 | 12 | 16 |
| Oxford full | Refit | 2,944 | 512 | 160 | 16 | 4 | 25 | 16 |

The synthetic profile has independent generated tensors for each stage. Synthetic metrics serve as implementation checks. The Oxford pilot and the full profile use different fidelities, which can yield different rankings. The complete full profile is compute-intensive. The official test command is enabled only for that profile. [Smoke profile](configs/smoke.json), [pilot profile](configs/pilot.json), [full profile](configs/full.json).

## Search and model selection

Use the same bounded cube for PSO, GWO, continuous ACO, ABC, FA, WOA, BA, CS, GA, DE, HS and uniform random search. Decode coordinates as `lr = 10^(−5 + 3u₀)`, `dropout = 0.5u₁` and `decay = 10^(−7 + 5u₂)`. Learning rate spans 0.00001–0.01, dropout 0–0.5 and weight decay 0.0000001–0.01. Keep other U-Net and training choices fixed in a search profile. Mixed discrete/categorical space, additional schedulers, losses, gradient clipping, optimizers and other architecture search remain separate investigations.

Methods start with their historical default controls. Later variants use the registered broad control sets. ACO specifically compares the historical sequential archive update with a batched archive-update control and, in the full profile, the first archived ACO rank-width and Gaussian-spread variant. Random search runs the same number of cohorts and variants with fresh seeded proposals. A fixed reference uses AdamW at 0.001 learning rate, 0.1 dropout and 0.0001 weight decay and enters only at refit. [Controls](../run_optimizer_campaign.py), [wrapper](optimizers.py), [optimizer audit](optimizer_audit.md).

| Profile | Controls per method | Population | Queries per control and seed | Search seeds | Promotion seeds | Refit seeds |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Smoke | 1 | 4 | 5 | 42 | 311 | 501 |
| Pilot | 2 | 4 | 8 | 42, 137, 271 | 311 | 501, 502, 503 |
| Full | 3 | 8 | 32 | 42, 137, 271 | 311, 337, 389 | 501, 502, 503, 504, 505 |

Train a fresh proxy at each novel proposal for the given control and seed. Reuse the score of an exactly repeated normalized point in that search. Repeated proposals count toward the query budget. Log each proposal, its result and its reuse status. Use optimizer RNG seed `training_seed + 10,000 × control_index`. Same training seeds, epoch budgets and loader setup apply across methods. The aggregate reports nominal queries, actual fits, unique proposal counts and recorded candidate fit time.

From each method and control variant, promote the best recipe from the median-scoring search seed, breaking ties by seed. The proxy score of that very recipe and the cohort-level mean of search winners are both recorded. A fidelity transfer analysis should compare the recipe score with its own subsequent promotion result. Promote each recipe at the profile's common second stage and rank variants by mean best promotion validation Dice, breaking ties by lower control index. Freeze the winning configuration for each method and refit it from fresh initialization under each independent, matched refit seed. Within each fit retain the earliest checkpoint at the maximum validation Dice.

The pilot allocates 48 queries per search method and 576 across the 12 methods, followed by 24 promotion fits and 39 refits including the fixed baseline. The full profile allocates 288 queries per search method and 3,456 across all 12, followed by 108 promotion fits and 65 refits. These budgets are protocol counts and actual fits may be lower because of candidate reuse. Old protocols' equal and extended tests stay distinct from the enhanced equal-budget comparison. No enhanced extended-budget estimate exists unless its separate profile, artifacts and evaluation have been executed.

## Controlled ablations

Use the independent development-only ablation runner to isolate normalization, residual blocks, focal versus BCE+Dice loss, cosine versus constant rate, train size, input size, model width, epoch count and horizontal flipping where budget permits. Compare each arm to its registered control with the same fitted seeds and held-out development validation pool. The default setup uses 128 train and 96 validation images, seed pairs 1301–1303, and three epochs at 64 px. The residual comparison uses the plain GroupNorm model as its control. Non-executed arms remain prospective. An ablation result must name its actual train and validation sample counts, architecture, epochs and geometry. [Ablation runner](ablate.py).

## Freeze and evaluation

The registration includes profile, ordered development IDs, image and mask content checksum, code SHA-256 mapping and environment (versions, hardware, device and threads). `selection.json` records the chosen configurations before refits. `completed.json` records the selection file checksum and the completed checkpoint hashes. The test command requires a completed full profile and checks each selected recipe, refit seed and frozen checkpoint checksum before loading the official test pool. It records test IDs, raw test image and mask digest and the fixed panel selection in a separate test manifest.

Full-run evaluation measures test Dice, IoU, precision and recall per valid image at a 0.5 probability threshold. When both ground-truth and predicted foreground masks are empty, these four scores are 1. All-invalid images are omitted. Boundary F1 considers only images with a labeled foreground/background transition. It matches labeled edges within two Manhattan steps along valid pixels and reports coverage. The ignored trimap band can hide true contours, so boundary metrics represent the scorable subset and fixed pixel tolerance at the registered resolution. The evaluator saves per-image tables, per-seed metrics, and four uniformly sampled common panel IDs and masks (seed 5771). Additional predefined best, median and worst image selections require their own verified outputs. [Metrics](metrics.py), [evaluation runner](experiment.py).

## Statistical interpretation and stopping

Treat fitted seed pairs as the primary independent units. Report mean, sample standard deviation, median, min and max of seed-level Dice, and paired changes against fixed and random. The leaderboard supplies nominal t intervals for fixed-recipe changes where supported, exact two-sided sign-flip p-values and Holm-adjusted p-values for the family of fixed-reference comparisons. Nominal intervals are descriptive and depend on the assumed distribution. The exact sign-flip method assumes independent seed pairs and a symmetric null. With three and five pairs the minimum two-sided p-values are 0.25 and 0.0625, respectively. Treat those tests as limited by design. Inferences about per-image variation are separate from inferences across training seeds.

Use the profile's finite stages, queries and epochs as the stopping budget. On an error, preserve all completed evidence and the failure record. A changed environment, profile, code or dataset requires a new output directory. Dangerous resource pressure, unexpected instability, or a protocol concern is grounds to stop a run while retaining its evidence. A run is reportable only for stages that produced verified outputs. Do not adapt model hyperparameters after the full test reveal.

## CPU screening amendment

Timing the first cohort showed the registered Oxford pilot was too large for the current CPU allocation. Its output and protocol remain available under runs/pilot. A separate validation-only profile uses 24 training and 32 validation examples at 32 px for a one-epoch proxy, 36 and 48 at 48 px for two-epoch promotion, and 64 and 64 at 64 px for three-epoch refits. All methods share four initial filters and a three-level architecture. Two controls, three search seeds and six queries per cohort yield 432 registered queries across 12 search methods. The promotion and refit counts remain 24 and 39. At most two queries per run follow initialization, so algorithm-specific conclusions are exploratory. The full study remains a distinct protocol.

Run the fixed CPU screening profile with python -m enhanced.run_screening. The larger pilot uses its existing command and output.
