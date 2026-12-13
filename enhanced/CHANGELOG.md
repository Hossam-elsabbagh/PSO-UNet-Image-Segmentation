# Phase 2 enhancement changelog

## 2026-12-13

**Complete on 13 December 2026.** All three finalists finished 24 epochs on each of seeds 501–503. The final run contains 216/216 finalist epochs and 312/312 epochs including both controls. All 15 checkpoints were evaluated on 3,669 Oxford-IIIT Pet test images each. The local CPU contributed 221 epochs and Kaggle completed 91 on a Tesla T4.

Updated the technical report and status files, linked the published comparison data and prepared the full project and results-only archives.

## 2026-11-29

- Preserved the historical Git baseline under the nic-phase2-before-enhancement tag. Hashed historical artifacts and copied lightweight evidence to a dedicated archive.
- Audited all Oxford image and trimap pairs and validated the original split reconstruction, historical metrics and archived classifier outputs.
- Added configurable plain and residual U-Nets, masked loss controls, per-image metrics and a labeled-transition boundary proxy.
- Added validation checks for all optimizer settings, a batch ACOR reference variant, Sphere and Rastrigin benchmark evidence, and a dedicated ACO collapse analysis.
- Added separate historical, synthetic, CPU screening, pilot and full experiment configurations, a shared-budget runner, trial-level replay, source and data fingerprints and a frozen test gate.
- Added matched ablation, validation mask and plotting tools, notebooks, primary-source review and an evidence-driven technical report generator.
- Started a new CPU screening track after measuring the larger pilot. Kept the registered larger pilot and partial evidence for resumption on a compatible environment.
