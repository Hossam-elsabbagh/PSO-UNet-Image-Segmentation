# U-Net segmentation on Oxford-IIIT Pet

**Firefly reached 98.67% pixel accuracy, 97.84% Dice and 96.35% IoU** on 3,669 test photographs. Its accuracy improved by **10.68 percentage points** over the original fixed U-Net, **7.78** over Phase 1 PSO and **10.80** over the fixed U-Net retrained on the same three seeds.

[Research paper](research_paper/Oxford_Pet_Segmentation.pdf) · [Technical report](enhanced/reports/FINAL_TECHNICAL_REPORT.pdf) · [Executed results notebook](notebooks/Final_Results.ipynb) · [Downloads and weights](https://github.com/Hossam-elsabbagh/PSO-UNet-Image-Segmentation/releases/tag/v1.0.0)

**DSAI 403 · Nature-Inspired Computation · Project 08**  
Faculty of Computer Science, Artificial Intelligence and Data Science  
Zewail City of Science, Technology and Innovation · Cairo, Egypt · 30 October–13 December 2026

| Contributors | University email |
| --- | --- |
| Hossam Nabil Elsabbagh | s-hossam.sabagh@zewailcity.edu.eg |
| Mohamed Islam Salakawy | s-mohamed.islm@zewailcity.edu.eg |
| Ahmed Amr Morsi | s-ahmed.shalaby@zewailcity.edu.eg |

## What the models predicted

![Four validation photographs alongside their reference masks and the predictions from the fixed U-Net, Bat, Artificial Bee Colony and Firefly](enhanced/reports/figures/final_masks.png)

The columns show the same four validation images for each model, using training seed 501. **Blue** marks correctly identified pet pixels, **coral** marks extra foreground, **gold** marks missed pet pixels and **gray** marks the ignored boundary. The bottom row shows a shared failure near the cat’s lower body and tail. Bat led on this example even though Firefly had the highest overall mean.

## Phase 1 and final results

Both phases used the official Oxford-IIIT Pet test split. Phase 1 used one training seed (42). Each final score is the mean of three separate fits (501, 502 and 503). Accuracy, Dice and intersection over union (IoU) are percentages. All differences below were calculated before rounding.

### Phase 1 · Compact U-Net

| Model | Epochs | Pixel accuracy | Dice | IoU | Accuracy gain vs. fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed U-Net | 8 | 87.99% | 80.84% | 70.71% | Reference |
| Particle swarm optimization (PSO) | 8 | 90.89% | 85.47% | 77.33% | +2.90 pp |

PSO evaluated three particles over two rounds with two epochs per candidate. The selected learning rate was 0.001071759, dropout was 0.0282532 and weight decay was 0.000845020. The fixed fit took 1,619 seconds. PSO took 4,208 seconds including search and retraining. See the [original report](reports/Phase1_Report.pdf), [saved settings](results/best_pso_parameters.json) and [measurements](results/results.csv).

### Final phase · Three finalists and two controls

| Configuration | Parameters | Epochs per seed | Pixel accuracy | Dice | IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Firefly (FA)** | 12,456,209 | 24 | **98.67%** | **97.84%** | **96.35%** |
| Artificial Bee Colony (ABC) | 12,456,209 | 24 | 98.62% | 97.73% | 96.20% |
| Bat (BA) | 12,456,209 | 24 | 98.57% | 97.66% | 96.06% |
| Wide residual U-Net | 4,661,545 | 24 | 95.99% | 93.60% | 89.48% |
| Fixed U-Net refit | 1,962,625 | 8 | 87.87% | 80.69% | 70.57% |

![Phase 1 fixed U-Net versus Firefly for accuracy, Dice and IoU, with accuracy gains for all finalists against both Phase 1 references](enhanced/reports/figures/phase_comparison.png)

### How much did each finalist improve?

The first four columns of gains use the **original Phase 1 fixed U-Net**. A gain in percentage points (pp) is the difference between scores. The relative increase divides that difference by the reference score.

| Finalist | Accuracy gain | Relative accuracy increase | Dice gain | IoU gain | Accuracy gain vs. Phase 1 PSO |
| --- | ---: | ---: | ---: | ---: | ---: |
| **FA** | **+10.68 pp** | **+12.14%** | **+16.99 pp** | **+25.65 pp** | **+7.78 pp** |
| ABC | +10.63 pp | +12.08% | +16.88 pp | +25.50 pp | +7.73 pp |
| BA | +10.58 pp | +12.03% | +16.82 pp | +25.35 pp | +7.68 pp |

The next comparison pairs each finalist with the **fixed refit trained on the same seed**. Scores are means across the same test images. The last three columns show the individual accuracy gains.

| Finalist | Mean accuracy gain | Mean Dice gain | Mean IoU gain | Seed 501 | Seed 502 | Seed 503 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FA | +10.80 pp | +17.14 pp | +25.79 pp | +12.46 pp | +10.20 pp | +9.74 pp |
| ABC | +10.75 pp | +17.03 pp | +25.64 pp | +12.38 pp | +10.20 pp | +9.67 pp |
| BA | +10.70 pp | +16.96 pp | +25.49 pp | +12.35 pp | +10.12 pp | +9.63 pp |

![Paired gains in Dice and accuracy, including seed-level measurements and the ten-point target](enhanced/reports/figures/final_gains.png)

All three finalists cleared the ten-point goal **on average** against both fixed references. On seed 503 the fixed refit reached 88.94% accuracy, and each finalist fell slightly short of a ten-point gain. The stronger wide control reduced Firefly’s advantage to 2.67 accuracy points and 4.23 Dice points.

[All 36 baseline comparisons](enhanced/reports/baseline_comparison.csv) · [All 15 runs with checkpoint hashes](enhanced/reports/final_per_seed.csv) · [Means and variation](enhanced/reports/final_results.csv)

## How Phase 2 led to the final models

We screened **11 nature-inspired search methods** alongside uniform random search and a fixed control. Each search method received 204 queries in the equal-budget track and 72 additional queries in the extended track. The refits used 512 images at 96 × 96 for six epochs. The shortlist used the best **mean validation Dice** for each optimizer, with ties going to the equal budget. Test results were excluded from selection.

| Method | Equal validation Dice | Extended validation Dice | Selected track |
| --- | ---: | ---: | --- |
| **Bat (BA)** | 66.73% | **68.96%** | Extended |
| **Artificial Bee Colony (ABC)** | **68.19%** | 68.19% | Equal |
| **Firefly (FA)** | **67.53%** | 65.57% | Equal |
| Whale (WOA) | 67.42% | 67.42% | — |
| Genetic algorithm (GA) | 67.39% | 65.57% | — |
| Cuckoo search (CS) | 66.91% | 66.91% | — |
| Particle swarm (PSO) | 66.86% | 65.57% | — |
| Differential evolution (DE) | 66.85% | 65.57% | — |
| Grey wolf (GWO) | 66.76% | 66.76% | — |
| Harmony search (HS) | 66.73% | 65.57% | — |
| Continuous ant colony (ACO) | 44.57% | 65.57% | — |
| Fixed control | 67.03% | — | Control |
| Uniform random | 66.69% | 66.69% | Control |

One ACO refit predicted no foreground on every test image. The recorded mean includes that run. See the [optimizer leaderboard](results/optimizer_campaign/leaderboard.csv), [campaign protocol](OPTIMIZER_CAMPAIGN.md), [Phase 2 report](reports/Phase_2_Report.pdf) and [controlled experiments](enhanced/README.md).

### Local tuning and transfer learning

Each finalist contributed one archived setting and eight new proposals. All 27 candidates trained for two epochs on 320 images and were ranked on the same 160 validation images. The optimizer proposed hyperparameters, while AdamW updated the network weights.

| Family | Starting Dice | Best new Dice | Kept | Decoder learning rate | Dropout | Weight decay |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| FA | 86.27% | 86.24% | Original | 0.0010425 | 0.1871 | 8.39 × 10⁻⁴ |
| ABC | 85.11% | 86.41% | New | 0.0012178 | 0.3791 | 7.51 × 10⁻⁶ |
| BA | 84.23% | 85.39% | New | 0.0015953 | 0.1707 | 2.75 × 10⁻⁶ |

[All 27 search measurements](research_paper/supplement/measurements/local_search.csv) · [Search plot](research_paper/figures/proxy.png) · [Model diagram](research_paper/figures/network.png)

| Training choice | Phase 2 screening refit | Final transfer models |
| --- | --- | --- |
| Encoder | Compact U-Net, eight starting channels | ImageNet-pretrained ResNet-18 |
| Training images | 512 | 2,944 (5.75×) |
| Epochs per run | 6 | 24 (4×) |
| Training resolution | 96 × 96 | 128 × 128 for epochs 1–8, then 192 × 192 |
| Model selection | Mean validation Dice | Best validation epoch, then threshold and flip averaging |

![ResNet-18 encoder, skip connections and U-Net decoder](research_paper/figures/network.png)

The final model has 6.35 times as many parameters as the original Phase 1 U-Net. We used a batch size of 16, binary cross-entropy plus soft Dice, contrast and brightness augmentation, synchronized flips, gradient clipping and cosine decay. The encoder learning rate started at one fifth of the decoder rate.

### Learning curves and execution

![Three-seed validation Dice and training loss by epoch. The vertical dashed line marks the move to 192 × 192](enhanced/reports/figures/final_learning_curves.png)

| Mean validation Dice | Epoch 1 | Epoch 8 | Epoch 16 | Epoch 24 | Selected and calibrated |
| --- | ---: | ---: | ---: | ---: | ---: |
| FA | 93.71% | 95.92% | 97.45% | 97.55% | 97.79% |
| ABC | 92.55% | 96.04% | 97.25% | 97.42% | 97.72% |
| BA | 92.17% | 95.46% | 97.24% | 97.38% | 97.65% |
| Wide U-Net | 73.00% | 83.95% | 91.36% | 93.09% | 93.43% |
| Fixed U-Net | 67.25% | 79.37% | — | — | 80.19% |

Nine finalist fits completed **216 epochs**. The wide and fixed controls added 72 and 24, respectively, bringing the total to **312 epochs** across 15 runs. Of these, 221 ran locally on CPU. A Kaggle Tesla T4 completed the remaining 91 in a 44 min 51 s job that also included setup, evaluation and packaging. The workloads differ, so these timings cannot establish a CPU-to-GPU speed ratio.

[Every epoch](enhanced/reports/final_epoch_history.csv) · [Selected checkpoints](enhanced/runs/final-gpu/frozen.json) · [Validation threshold sweep](research_paper/supplement/measurements/validation_thresholds.csv) · [Kaggle execution log](notebooks/Kaggle_Execution.ipynb)


## Dataset, metrics and limitations

The [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) covers 37 breeds. A deterministic split of the 3,680 official development photographs assigned 2,944 to training and 736 to validation. The test set contains 3,669 other images. [Split lists](research_paper/supplement/splits/) and [label coverage](research_paper/supplement/tables/table_7_coverage.csv) are included.

- **Labels.** Trimap values 1 and 2 represent pet and background. We excluded value 3 from both loss and scoring. It covered 12.29% of test pixels on average. The results therefore measure the confidently labelled regions. Precise fur and boundary recovery needs a separate evaluation.
- **Scoring.** We resized logits to 128 × 128, computed each metric per image, then averaged images and training seeds. Accuracy counts correct foreground and background decisions. Dice measures twice the intersection divided by the sum of mask areas. IoU divides the intersection by the union.
- **Selection.** We chose the checkpoint with the best validation Dice, then evaluated seven cutoffs from 0.35 to 0.65 with and without horizontal flip averaging for the enhanced models. We froze the settings before the final test. Earlier experiments had examined these test images, so the final evaluation is a reassessment.
- **Interpretation.** Only 0.18 Dice points separated the finalists. Pretraining, architecture, augmentation, image size, inference and training length changed together. The results establish the gain from the complete procedure. To isolate the effect of search, the next experiment should hold the pretrained network and training budget fixed, compare with random search and evaluate on independent images.

### Comparison with published results

| Study | Task | Pixel accuracy | Dice | IoU |
| --- | --- | ---: | ---: | ---: |
| [Parkhi et al., 2012](https://www.robots.ox.ac.uk/~vgg/publications/2012/parkhi12a/parkhi12a.pdf) | Oxford-IIIT Pet, proposed method | — | — | 65.00% |
| [Sundarrajan et al., 2023](https://www.iieta.org/journals/ts/paper/10.18280/ts.400129) | Oxford-IIIT Pet, three-class U-Net ensemble | — | — | 94.80% |
| Sundarrajan et al., 2023 | Three-class U-Net and FPN fusion | — | — | 98.68% |
| [Saifullah and Dreżewski, 2025](https://arxiv.org/abs/2503.19152) | PSO-UNet, BraTS 2021 MRI | — | 95.78% | 91.94% |
| **This project, Firefly** | **Oxford-IIIT Pet, binary foreground** | **98.67%** | **97.84%** | **96.35%** |

A dash means the row does not report that metric. The 98.68% published fusion score measures three-class IoU, while 98.67% here measures binary pixel accuracy. Different labels, scoring rules and datasets prevent a direct ranking. See the [extended comparison](enhanced/reports/literature_comparison.csv) and [paper reference index](research_paper/supplement/references/reference_index.csv).

## Read or download the study

| Resource | Where to start |
| --- | --- |
| Research paper | [PDF](research_paper/Oxford_Pet_Segmentation.pdf) · [Word](research_paper/Oxford_Pet_Segmentation.docx) · [Supplement](research_paper/supplement/) · [Citation library](research_paper/supplement/references/References.ris) |
| Technical report | [PDF](enhanced/reports/FINAL_TECHNICAL_REPORT.pdf) · [Word](enhanced/reports/FINAL_TECHNICAL_REPORT.docx) · [Results summary](enhanced/reports/FINAL_PHASE_RESULTS.md) |
| Saved notebooks | [Phase 1](notebooks/phase1.ipynb) · [Phase 2](notebooks/phase2.ipynb) · [Final results](notebooks/Final_Results.ipynb) · [Kaggle training](notebooks/Kaggle_Resume.ipynb) |
| Experimental records | [Optimizer comparison](results/optimizer_campaign/) · [Ablations](enhanced/evidence/) · [Final run](enhanced/runs/final-gpu/) · [Figures](research_paper/figures/) |
| Implementation | [Original model](src/) · [Search algorithms](src/optimizers.py) · [Final training and scoring](enhanced/final_phase.py) · [Reproduction guide](enhanced/REPRODUCIBILITY_GUIDE.md) |

The side-by-side Phase 1 and final tables are on **page 2 of the report** and **page 10 of the paper**. The report also includes all seed-level scores on page 7 and published comparisons on pages 16–18.

### Saved results and weights

Open the [executed notebook](notebooks/Final_Results.ipynb) in VS Code or use the [offline results ZIP](https://github.com/Hossam-elsabbagh/PSO-UNet-Image-Segmentation/releases/download/v1.0.0/NIC_Final_Results.zip) to review the project without training. The [paper package](https://github.com/Hossam-elsabbagh/PSO-UNet-Image-Segmentation/releases/download/v1.0.0/Oxford_Pet_Research_Paper.zip) includes the manuscript, editable source, plots and numerical supplement.

The [full submission](https://github.com/Hossam-elsabbagh/PSO-UNet-Image-Segmentation/releases/tag/v1.0.0) includes checkpoints, the Kaggle input snapshot, training source, notebooks and evidence. It is a 3.17 GB ZIP split into 24 numbered files. The raw Oxford images and the Python environment are excluded. With Python 3.11 or newer, run the following from the repository root to download missing parts, verify each SHA-256 digest and assemble the ZIP. Allow about 6.4 GB for the parts and the assembled file before extraction.

~~~bash
python -B scripts/restore_submission.py downloads --download
~~~

If the 24 parts are already in the downloads folder, omit the download flag. The [manifest](releases/v1.0.0/NIC_Final_Submission.parts.json) lists their sizes and checksums. After extracting the complete ZIP, open a terminal **in the extracted folder** and verify the original files before regenerating any output.

~~~bash
python -B -m scripts.package_final_submission --verify-extracted
python -B -m scripts.verify_final_results
~~~

## Reproduce the experiments

Use a fresh Python 3.11 environment. For the CPU environment, install the pinned PyTorch and torchvision builds first. For GPU training, use a compatible build from [PyTorch](https://pytorch.org/get-started/locally/).

~~~bash
git clone https://github.com/Hossam-elsabbagh/PSO-UNet-Image-Segmentation.git
cd PSO-UNet-Image-Segmentation
python -m venv .venv
~~~

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux and macOS.

~~~bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q tests enhanced/tests
~~~

### Repeat the final experiment

These commands download the dataset, rerun training and then score the frozen models. Choose a new run directory to keep the saved results intact. The pretrained encoder also requires ImageNet weights on first use.

~~~bash
python -m scripts.prepare_dataset
python -B -m enhanced.final_phase fit --profile full --output enhanced/runs/final-repeat --device auto --threads 4 --batch 16
python -B -m enhanced.final_phase test --profile full --output enhanced/runs/final-repeat --device auto --threads 4 --batch 16
~~~

For the original study, see the [Phase 1 workflow](PHASE_1.md) and [Phase 2 optimizer campaign](OPTIMIZER_CAMPAIGN.md). To reproduce the CPU studies, follow the [enhanced experiment instructions](enhanced/README.md). The [study guide](enhanced/REPRODUCIBILITY_GUIDE.md) explains how to verify the historical evidence, launch a separate run and rebuild the reports.
