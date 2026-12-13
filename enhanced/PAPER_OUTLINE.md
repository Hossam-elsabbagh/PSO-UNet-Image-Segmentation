# Research paper outline

> Historical Phase 2 document from November 2026. The final three-model experiment finished on 13 December. See the [final protocol and results](reports/FINAL_TECHNICAL_REPORT.pdf) and [execution registry](PROGRESS.md) for the completed work.

**Working title** — Budget-matched nature-inspired hyperparameter search for U-Net pet segmentation

**Status** — Research draft for student review and revision. Replace proposed result panels with verified outputs at the corresponding protocol fidelity.

## Abstract

State the question in terms of the marginal value of adaptive search over the fixed recipe and uniform random search. Identify Oxford-IIIT Pet, the valid-pixel foreground Dice objective and the staged evaluation. Report only completed run counts, paired refit outcomes and uncertainty. Disclose whether observed results are development-only, an official-test reassessment or an independent external evaluation.

## 1. Introduction

- Motivate reliable binary foreground masks under a CPU budget. Explain why original Phase 2 scores were measured on a narrower model trained with less data at lower resolution.
- Ask three questions. Which training choices improve a matched fixed reference? Does adaptive proposal generation improve on random search under equal resources? How reliably does proxy performance transfer to higher-fidelity refits?
- Describe the contributions as an audit of the archive, a configurable and resumable protocol, and the completed controlled experiments. [Audit](AUDIT_REPORT.md), [protocol](EXPERIMENT_PROTOCOL.md)

## 2. Related work

- Cover U-Net and Oxford-IIIT Pet trimaps, plus Group Normalization and focal loss as motivations for controlled training ablations.
- Discuss PSO segmentation precedent, ranked-Gaussian continuous ACO, and computationally matched random search. Explain the change in how online and batched continuous ACO sample archived ranks.
- Review fidelity and model-selection bias, stochastic training variation and paired seed-level inference. [Literature review](reports/LITERATURE_REVIEW.pdf)

## 3. Dataset, models and metric policy

- Include an allocation diagram for full trainval, deterministic train/validation split, disjoint validation slices and the previously inspected official test set. Document image/trimap pairing, interpolation, RGB scaling, synchronized flipping and excluded trimap pixels.
- Show the historical Compact U-Net beside the residual GroupNorm U-Net. List width, depth, upsampling, normalization, parameter count, loss, learning-rate schedule and checkpoint rule.
- Give equations for valid-pixel Dice and IoU and define empty-mask behavior, segmentation loss and Boundary F1 coverage. Document the scoring tolerance and its dependence on resolution.
- Describe reproduction and one-factor ablations before attributing a combined recipe effect. Include held-out development metrics with paired seed counts on each ablation row. [Model](model.py), [metrics](metrics.py), [ablation runner](ablate.py)

## 4. Search, refit and statistical methods

- Define the normalized three-coordinate search space and its decoding. Provide a compact method table for PSO, GWO, continuous ACO, ABC, FA, WOA, BA, CS, GA, DE and HS with default controls, tuned controls, proposal rule and stopping condition.
- Draw the pipeline from low-cost proxy evaluation to higher-fidelity promotion and fixed-rule refit. Give sample counts, resolution, model width, epochs, population, queries, distinct search and training seeds, aggregation, tie handling, cache rules and the selection freeze.
- Describe query matching and measure actual fits, fit time and CPU/GPU environment. Publish extended-budget measurements under their own protocol.
- Define the paired seed-level Dice differences and uncertainty. Include seed-level values, descriptive intervals and multiplicity treatment. Treat image-level variation as conditional on the fitted checkpoints. [Optimizer audit](optimizer_audit.md), [reproducibility guide](REPRODUCIBILITY_GUIDE.md)

## 5. Results

### 5.1 Historical context

These values are preserved test results. Differences across the two historical protocols do not estimate the effect of any one changed hyperparameter or training factor.

| Historical protocol | Model | Test Dice | Test IoU | Refit seeds |
| --- | --- | ---: | ---: | ---: |
| Phase 1 | Original fixed U-Net | 0.808435 | 0.707085 | 1 |
| Phase 1 | PSO-selected U-Net | 0.854659 | 0.773328 | 1 |
| Phase 2 | Fixed campaign baseline | 0.667261 | 0.520827 | 3 |
| Phase 2 equal | ABC | 0.684629 | 0.542592 | 3 |
| Phase 2 extended | BA | 0.692457 | 0.551253 | 3 |

[Phase 1 metrics](../results/results.csv), [Phase 2 archive leaderboard](../results/optimizer_campaign/leaderboard.csv)

### 5.2 New U-Net evidence

1. Reproduction table with the historical seed, exact configuration and development Dice/IoU. Show the trained loss curves and compare with the original validation checkpoint.
2. One-factor ablation table with actual settings, held-out validation Dice and IoU, change versus the matched control, seed count, variability and cost. Label a joint model change as a combined recipe.
3. Matched refit table with one row for each of fixed, random, PSO, GWO, continuous ACO, ABC, FA, WOA, BA, CS, GA, DE and HS. Use columns for protocol, seeds, mean/SD/min/max Dice, IoU, Boundary F1 coverage, paired changes, intervals, actual fits, time and checkpoint IDs. If a method stopped early, show the available evidence and mark its missing outcomes.
4. Fidelity transfer panel pairing each selected recipe's proxy score with its own promotion score. Compare rank agreement and explain training budgets on both axes.
5. Official-test reassessment table only when the registered full profile completed and test evaluation followed the frozen design. Report any experimental extension and independent test set in their own panels. Use historical values solely for contextual comparison.

### 5.3 Optimizer controls and collapse analysis

The synthetic control experiment used shared bounds, a population of six, 60 queries, two analytic landscapes and three held-out check seeds. The selected DE variant had lower mean check regret on both functions. FA and WOA traded improvement on one landscape for degradation on the other. The selected GA variant underperformed its default on both. The batch ACOR option had higher check regret than the online default on both functions. These observations characterize analytic objective behavior. [Synthetic results](evidence/optimizer_benchmark/summary.csv)

For archived equal-budget ACO seed 502, validation Dice was 0.003125 for all six epochs and all 3,669 stored test predictions had empty valid foreground. Both test overlap scores were 0.001908 from empty-reference matches. The same seed with the extended settings reached 0.693191 test Dice and produced nonempty masks on all 3,669 images. The change across settings does not isolate the responsible training factor. Pair the failure trace with the finite-loss curve and preselected mask examples. [ACO audit](evidence/aco_archive_audit.json), [learning curves](evidence/aco_figures/aco_learning_curves.pdf), [mask examples](evidence/aco_figures/aco_archived_masks.pdf)

## 6. Discussion and limitations

- Answer whether the strongest evaluated method outperformed the matched controls at the corresponding budget and fidelity. Report practical magnitude and statistical uncertainty together.
- Describe which failures came from model training, optimizer behavior or a transfer between fidelities. Use the fixed mask panel and any predeclared best, median and worst cases when describing foreground misses and boundary errors.
- Explain limited seed power, prior inspection of Oxford's official test split, ignored trimap pixels and compute-driven incomplete stages. Describe additional measurements as future experiments.

## 7. Reproducibility and submission checklist

- Reference code and configuration hashes, data membership hashes, RNG seeds, dependencies, environment, checkpoint selection, completeness/failure records and final archive verification.
- Give commands for a small end-to-end smoke run, archive audit, validation pilot and explicit frozen full evaluation. Identify generated charts and which artifacts are needed to reproduce them.
- Have the student team verify author names, team IDs, citations, course submission rules and the correspondence between numerical claims and result tables. [Reproducibility guide](REPRODUCIBILITY_GUIDE.md)

## CPU screening evidence

The completed reduced-data study gives a six-way tie at 0.6610 mean development Dice for PSO, ABC, WOA, CS, DE and uniform random search. The fixed reference scored 0.6248. The six methods used an identical selected recipe, which explains the tie. Each comparison used three paired training seeds. All adjusted p-values versus fixed were 1.0. Use the successor full-scale protocol to test adaptive search at higher fidelity. See runs/cpu-screening/validation_leaderboard.csv, runs/cpu-screening/promotion.csv and evidence/README.md.
