# NIC Phase 2 enhancement implementation plan

> Historical Phase 2 document from November 2026. The final three-model experiment finished on 13 December. See the [final protocol and results](reports/FINAL_TECHNICAL_REPORT.pdf) and [execution registry](PROGRESS.md) for the completed work.

**Goal.** Quantify the effect of restoring training fidelity, compare all eleven search methods with strong matched references, and produce a reproducible package tied to actual saved evidence.

**Architecture.** Keep historical artifacts and runner behavior available. Add an isolated enhanced study with explicit configuration, per-run outputs, validation-only selection, checkpoint and prediction provenance, and a report generated from recorded outcomes. Use the existing dataset and overlap definitions as the common comparison foundation.

**Stack.** Python 3.11, PyTorch, torchvision, NumPy, pytest, Jupyter and LaTeX. Exact environment details belong with each run.

**Source requirements.** Phase 2 research enhancement request of 29 November 2026. Historical evidence and observed limitations appear in the [audit](AUDIT_REPORT.md). The implementation's [registered protocol](EXPERIMENT_PROTOCOL.md) supplies the exact levels, seeds and budgets.

## Guardrails

- The official test rows are a reassessment because earlier work has inspected the images. Freeze the experiment before official test scoring, including architecture, checkpoint selection, splits, hyperparameters, seeds, endpoint definitions and statistics. Verify the frozen manifest and weights before test evaluation.
- Keep Oxford trimap labels 1 and 2 as foreground and background and exclude label 3 consistently. Reuse the existing threshold and image-level aggregation for legacy comparisons. Prespecify boundary, precision and recall conventions as secondary metrics. When comparing across training losses, also measure the common Phase 1 loss.
- Use the same split, staged data pool and architecture for all methods within a common-space comparison. Pair training seeds but keep optimizer RNG streams independently reproducible. Track queries separately from actual fits, repeats, failures and timings.
- Archive every attempted validation experiment and report the distinction between a smoke test, a proxy, a full-data run and a full matched comparison. A result remains pending until the corresponding artifacts exist.
- Run a timed pilot before scheduling large matrices. Use measured time and memory to cap new trials. Report exhausted budgets and incomplete comparisons explicitly. Current CPU timings suggest a five-seed full-data comparison alone would take roughly 29 hours before search.

## 1. Preserve and define exact inputs

- [x] Verify historical headline scores and the provenance of the frozen Phase 2 inputs. Read the code and local artifacts before changing shared behavior.
- [x] Verify the historical archive and record the Git revision, working-tree state, artifact hashes and runtime environment. All 1,218 archived files matched their manifest SHA-256.
- [ ] Record every enhanced run in an independent output path. Sign the configuration, code revisions, ordered dataset IDs and checkpoint selection rule. Reject incompatible resumes. Accept a newly named run on a clean environment.
- [ ] Keep independent effective settings for the Phase 1 reproduction, reduced Phase 2 reference and enhanced study. Include geometry, channels, epochs, batch size, loss, resource policy and purpose in each.

## 2. Build and verify the enhanced pipeline

- [ ] Keep the original Compact U-Net available for comparison. Add alternative architecture and training choices only where they can be tested under well-defined protocols.
- [ ] Test image and mask alignment, deterministic split memberships, ignored-label loss, metrics on exact toy masks, U-Net forward and backward execution, finite training, and checkpoint restoration.
- [ ] Save the best validation checkpoint and enough incremental training state for the advertised recovery mode. Test an interrupted and resumed fixture against an uninterrupted fixture. Document recovery granularity if a fit must restart.
- [ ] Run one CPU-only synthetic integration smoke test that reaches training, optimization, artifact generation and verified recovery. Record it apart from Oxford results.

## 3. Explain the Phase 1 to Phase 2 performance gap

- [ ] Reproduce the historical fixed and PSO configurations if resources permit. Distinguish an independent retrain from an evidence audit or a frozen-checkpoint reevaluation.
- [ ] Establish a strong conventional baseline before attributing improvements to NIC. Preserve the historical training recipe as a control and compare shortlisted changes on validation only.
- [ ] Change one factor at a time where practical. Prioritize train sample count, input resolution, initial width and epochs. Candidate levels can include 128, 160, 192, 224 and 256 px, depth 3–5, width 8–64 and training schedules from 8 to 100 epochs subject to measured cost. Test residual blocks, normalization, augmentation, loss and scheduler changes as separate arms. Report all executed arms, their sample counts, matched seeds and cost.
- [ ] If a single setting changes multiple factors, report a recipe comparison and avoid attributing its gain to one component. Repeat candidates when the variance is close to the observed gain.
- [ ] Compare proxy rankings and medium-fidelity rankings on the same settings. Predefine the promotion rule using a validation-only metric. Keep promotion cost in the record.

## 4. Audit and compare search methods

- [ ] Exercise PSO, GWO, continuous ACO, ABC, FA, WOA, BA, CS, GA, DE and HS on bounded known benchmark functions with deterministic seeds. Test exact query limits, best-so-far and point tracking, boundary handling, and fail-fast non-finite results.
- [ ] Document algorithm-specific control settings. Use compact validation-selected control cohorts for each method while giving random search the same prompt-access query count. Keep additional budget experiments in a separate track. Record effective population sizes when a budget cannot support a control setting.
- [ ] Begin with a common normalized domain. Decode learning rate and weight decay logarithmically, dropout linearly, and any approved discrete/categorical choices explicitly. Cache exact effective decoded matches within the same compatible context. Report unique decoded settings, repeats, actual fits, epochs, elapsed time, memory and selection checkpoints where measurable.
- [ ] Use repeated validation-only evaluations for promoted settings where budget permits. Keep one validation-only selection per method and refit all eligible methods with the same fixed training setup and independently initialized weights.
- [ ] Investigate ACO collapse with the archived recipe as a diagnostic anchor. Compare the same candidate across seeds and a narrow learning-rate or schedule perturbation while holding model and split fixed. Measure finite losses, validation Dice, predicted foreground fractions and empty predictions. Distinguish corrected search defects from training-sensitivity evidence.

## 5. Freeze, evaluate and report

- [ ] Freeze the comparison and create its checksum before opening the official test evaluation in the enhanced runner. Check required methods, seeds, result provenance and checkpoint hashes. Score only the eligible frozen comparison. Document any missing rows rather than inferring their result.
- [ ] Compare matched seed-level gains with an a priori practical margin and report mean, standard deviation, median, range and uncertainty. Keep seed and paired image uncertainty distinguishable. Use exact paired resampling where appropriate and a declared family correction for multiple tests. Report the realized resolution of exact small-seed p-values. Mark all three-seed pilots exploratory.
- [ ] Report quantitative Dice, IoU, precision, recall, boundary F1 and historical comparable loss where measured. Pair per-image and per-seed results by stable ID. Use fixed common panels plus predefined best, median and worst selection rules when ground-truth and matched predictions exist.
- [ ] Produce a reproducible ablation table, convergence and cost figures, a technical report, a literature review and an execution and analysis notebook. Include the historical scores alongside the enhanced stages with distinct protocols. Include all relevant code, configs, artifacts, verified hashes and student-review caveats in the final bundle.

## Review focus

| Failure mode | Verification evidence |
| --- | --- |
| Legacy configuration silently enters the new benchmark | Data and configuration fingerprint differs and new output paths leave legacy hashes intact. |
| Cached candidates merge incomparable fits | Same point under a different architecture, seed or preprocessing cannot resume from the old signature. |
| Validation or test leakage affects selection | Search cannot construct the test loader and the evaluator checks the frozen layout and matching experimental roles. |
| All-background prediction appears competitive | Paired Dice, foreground rates, collapse diagnostics and worst-case panels expose the absence of valid foreground predictions. |
| Apparent gain comes from a budget mismatch | Comparison table exposes searches, actual fits, epochs, seeds, refit fidelity and time for each row. |
| Correlated images inflate statistical claims | Primary comparisons use fitted seed pairs. Image uncertainty is reported separately and multiplicity is declared. |
