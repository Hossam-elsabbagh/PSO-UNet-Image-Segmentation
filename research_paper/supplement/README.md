# Nature-Inspired Search and Transfer Learning for U-Net Segmentation on Oxford-IIIT Pet

Hossam Nabil Elsabbagh, Mohamed Islam Salakawy, Ahmed Amr Morsi

13 December 2026 · Cairo, Egypt

The supplement supports the measurements in the paper. It contains numerical records, the bibliography and split identifiers. The paper and its figures are one directory above this file.

## How to read the measurements

- Each row in final_per_seed.csv represents a trained network scored on the same 3,669 previously examined test photographs. FIXED is the compact U-Net. WIDE_UNET is the residual control. BA, ABC and FA denote the Bat, Artificial Bee Colony and Firefly settings of the transfer network.
- Columns ending in _pct use a scale of 0–100. Columns ending in _pp give differences in percentage points. Dice, IoU and pixel accuracy without a unit suffix in the original experiment logs are fractions between zero and one. Calculate gains before rounding.
- Table 1 comes from optimizer_screen.csv. The fixed row is a smaller model trained with the screening budget. The fixed control in Table 5 uses the full training split.
- Table 2 summarizes the settings in frozen.json. The records include SHA-256 digests for all 15 selected checkpoints. Model weights and raw dataset images are separate from this supplement.
- Table 3 uses ablation_pilot.csv and ablation_medium.csv. The fidelity study and residual screening runs have separate budgets.
- Figure 2 and Table 7 use validation_trimap.csv and test_trimap.csv. Each row describes one annotation after nearest-neighbor resizing to 128 × 128. Label 3 is excluded. The adjacency indicator is one if any horizontal or vertical pair contains both labels 1 and 2. Mean all-background accuracy is 100 minus mean foreground share. All-foreground Dice is averaged over images after calculating 2f/(1+f) for each foreground fraction f.
- For Figure 3, proposal zero in local_search.csv is the archived setting. The next eight rows for each method are the local search evaluations.
- Figure 4 uses final_epoch_history.csv. The 312 rows cover 216 transfer epochs, 72 wide-control epochs and 24 compact-control epochs across seeds 501–503. The 54 local search epochs are separate.
- Figure 5 and Table 4 use validation_thresholds.csv. Compare each threshold to 0.50 using the same method, seed and flip setting. The validation images selected both the epoch and the inference settings.
- Figure 6 uses four validation examples sampled with seed 403 and models trained with seed 501. Photographs and annotations come from Oxford-IIIT Pet [21].
- For Figure 7 and Tables 5, 6 and 8, use final_per_seed.csv, final_results.csv, early_test.csv and baseline_comparison.csv. The spans in Figure 7 show the observed range across the three training seeds.
- Table 9 compares studies with different scoring protocols. The reference numbers in references/literature_comparison.csv follow the manuscript. The source column and locator identify the paper and its original table. Empty metric cells indicate missing or inapplicable values.
- Appendix A compares the Phase 1 fixed and PSO models with the three finalists. Figure A1 uses unrounded scores from the phase records. Both appendix tables show gains relative to the original fixed model.
- References.ris can be imported into a citation manager. The reference index includes source URLs. The tables directory holds the eleven displayed tables at manuscript precision.

## Resources

[Original project repository](https://github.com/Hossam-elsabbagh/PSO-UNet-Image-Segmentation) · [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)
