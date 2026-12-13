# Phase 1 · Compact U-Net and particle swarm optimization

[Final comparison](README.md) · [Technical report](reports/Phase1_Report.pdf) · [Editable report](reports/Phase1_Report.md) · [Executed notebook](notebooks/phase1.ipynb) · [Test metadata](results/experiment_metadata.json)

The original experiment compared two eight-epoch models on the same split with seed 42. The fixed U-Net used a learning rate of 0.001, dropout of 0.10 and weight decay of 0.0001. PSO searched for those three settings, then trained a fresh compact U-Net using its best candidate. Both runs selected their checkpoint by validation Dice.

| Configuration | Validation Dice | Test Dice | Test IoU | Training time | Search time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 80.17% | 80.84% | 70.71% | 1,618.93 s | — |
| PSO | 85.16% | 85.47% | 77.33% | 1,766.50 s | 2,441.94 s |

The [original table](results/results.csv) contains Dice and foreground IoU. We obtained pixel accuracies of 87.99% and 90.89% by [reassessing the archived checkpoints](enhanced/runs/final-pilot/archived_test_reassessment.json). The subsequent phases reused the official test split.

![Phase 1 validation and test comparison](figures/training_curves/comparison_test.png)

## Data and architecture

A seed-42 split of 3,680 development images produced 2,944 training and 736 validation images. The official test set contains 3,669 photographs. We resized RGB inputs to 128 × 128 using bilinear interpolation, converted them to floats between 0 and 1 and resized the trimaps by nearest neighbor. Synchronized horizontal flips applied only during training.

The compact U-Net encoder has 16, 32, 64 and 128 channels. A 256-channel bottleneck with dropout connects it to decoder stages with 128, 64, 32 and 16 channels. A final 1 × 1 convolution returns one foreground logit per pixel. The loss equally weights masked binary cross-entropy and soft Dice. Predictions use a sigmoid and a 0.5 threshold. See the [architecture and pipeline diagrams](figures/architecture/).

## Search design

Each particle encodes the log learning rate, dropout and log weight decay. Bounds were 0.0001–0.003 for learning rate, 0–0.3 for dropout and 0.000001–0.001 for decay. Three particles ran for two rounds, with inertia 0.7 and both attraction coefficients set to 1.5. Each candidate trained for two epochs. The objective was one minus validation Dice. The selected configuration used AdamW with a batch size of 16.

![PSO candidate convergence](figures/training_curves/pso_convergence.png)

[PSO history](results/pso_history.csv) · [Selected hyperparameters](results/best_pso_parameters.json) · [Fixed training history](results/training_history.csv) · [PSO training history](results/pso_training_history.csv)

## Reproduction

Follow the [environment setup](README.md#reproduce-the-experiments). The repository contains finalized experiment metadata. For a fresh independent run, use a separate working copy and archive that copy’s existing results/experiment_metadata.json outside the active results directory before training. Keep the published records intact.

~~~bash
python -m scripts.prepare_dataset
python -m scripts.train_baseline
python -m scripts.run_pso
python -m scripts.evaluate_models
python -m scripts.generate_results
~~~

The optional dataset mirror is available through `python -m scripts.prepare_dataset --mirror huggingface`. For synthetic integration checks, pass `--smoke` to the training commands. The preliminary subset records are separate from the full results.

## Phase 2 sensitivity study

Before comparing eleven optimizers, we tested three PSO variants across nine runs. Mean best validation Dice was 61.83% for the wide setting, 63.21% for the deep setting and 62.83% for low inertia. These small screening runs used a different budget from the initial eight-epoch experiment.

![PSO sensitivity study](results/phase2/search_study.png)

[Summary](results/phase2/search_summary.csv) · [Candidates](results/phase2/candidates.csv) · [Paired test measurements](results/phase2/paired_test.csv) · [Failure examples](results/phase2/failure_examples.png) · [Phase 2 report](reports/Phase_2_Report.pdf)

Run `python run_phase2.py --smoke --no-download` for a small integration check once the data are available. The full study uses `python run_phase2.py --no-download` and can resume completed searches. The [eleven-optimizer campaign](OPTIMIZER_CAMPAIGN.md) follows this experiment.
