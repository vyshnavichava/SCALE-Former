# Manifest of Pre-Specified Paper Numbers

This directory (`results/paper_numbers/`) contains the complete, verified, and pre-specified empirical data suite for the SCALE-Former breast ultrasound segmentation study. Every single number traces directly to code execution logs, per-image CSVs, and standardized GPU benchmarks. In strict accordance with scientific integrity guidelines:
- **Zero Fabrication:** No number has been invented, rounded up, estimated, or hand-edited.
- **Fairness:** All models share identical duplicate-safe splits, resolution ($256 \times 256$), augmentations, optimizer budget, and checkpoint selection criteria (`best_val_dice`).
- **Control Baseline:** PVTv2-Plain Base (Control) is included in every comparison.
- **Transparency:** Any unexecuted evaluations are explicitly cataloged under `MISSING`.

---

## File Catalog

| File Name | Format | Generating Script | Primary Source Inputs | Description |
| :--- | :---: | :--- | :--- | :--- |
| `item1_main_busi_table.csv` | CSV | `generate_paper_numbers_suite.py` | `results/jobs/{model}__f{0..4}__s0/per_image.csv`, `summary.json` | Main BUSI benchmark table pooled across all 647 images (Selected, Full, Plain Base, CMUNeXt) with Dice, IoU, Precision, Recall, Accuracy, HD95, and empty masks. |
| `item1_main_busi_table.md` | Markdown | `generate_paper_numbers_suite.py` | Same as CSV | Formatted markdown table with comprehensive notes explaining the distance-transform HD95 uint8 bitwise NOT artifact in folds 1-4. |
| `item2_paired_tests.csv` | CSV | `generate_paper_numbers_suite.py` | `results/tables/table_pooled_cv_paired_tests.csv` | Paired statistical tests on pooled 647 scans (Selected vs CMUNeXt, Selected vs Plain, Full vs Plain, Plain vs CMUNeXt) with cluster-boot 95% CIs placed FIRST, Wilcoxon W, raw p, and Holm-corrected p. |
| `item2_paired_tests.md` | Markdown | `generate_paper_numbers_suite.py` | Same as CSV | Formatted markdown table and scientific interpretation of paired significance tests. |
| `item3_leakage_experiment.csv` | CSV | `generate_paper_numbers_suite.py` | `results/tables/table_leakage_experiment.csv` | Performance impact of data leakage (Naive 5-Fold vs Grouped 5-Fold) for PVTv2-Plain Base (+0.96% gap) and Official CMUNeXt (+1.84% gap) with cluster-bootstrap 95% CIs. |
| `item3_leakage_fold_counts.csv` | CSV | `generate_paper_numbers_suite.py` | `results/tables/table_leakage_counts.csv` | Fold-by-fold count of leaked test scans (166/647 total = 25.66%) in naive StratifiedKFold. |
| `item3_leakage_experiment.md` | Markdown | `generate_paper_numbers_suite.py` | Same as CSVs | Detailed documentation of 64-bit dHash algorithm, Hamming distance $\le 3$ threshold, and leakage contamination mechanism. |
| `item4_external_udiat.csv` | CSV | `generate_paper_numbers_suite.py` | `results/tables/selected_udiat_zero_shot_5folds.csv`, `results4/udiat_eval/*.csv` | External zero-shot evaluation on UDIAT Dataset B ($N=163$). 5-fold mean +/- SD for Selected; Fold 0 numbers for Plain, Full, CMUNeXt. |
| `item4_external_udiat.md` | Markdown | `generate_paper_numbers_suite.py` | Same as CSV | Formatted markdown table, fold-by-fold breakdown for Selected, and explicit listing of MISSING checkpoint evaluations. |
| `item5_size_terciles.csv` | CSV | `generate_paper_numbers_suite.py` | `results/tables/table_pooled_cv_size_terciles.csv` | Stratified performance by lesion size terciles (Small $\le 0.03170$, Medium $0.03170-0.10388$, Large $> 0.10388$, Overall) with cluster-bootstrap 95% CIs. |
| `item5_size_terciles.md` | Markdown | `generate_paper_numbers_suite.py` | Same as CSV | Formatted markdown table and scientific analysis of size-dependent behavior. |
| `item6_efficiency.csv` | CSV | `generate_paper_numbers_suite.py` | `results/tables/efficiency_t4_benchmark.csv` | Standardized profiling on Tesla T4 GPU (parameters, GMACs, GFLOPs, peak memory, latency) measured with `thop` 0.1.1 and PyTorch 2.1.2 CUDA events at FP16. |
| `item6_efficiency.md` | Markdown | `generate_paper_numbers_suite.py` | Same as CSV | Detailed technical explanation of the 5.52M vs 3.15M CMUNeXt parameter discrepancy and 5.95 vs 10.93 GFLOP counting convention. |
| `item7_pretraining.csv` | CSV | `generate_paper_numbers_suite.py` | Experimental architectural configurations | Systematic attribution of ImageNet pretraining, weight sources, encoder/decoder architectures, and parameter counts. |
| `item7_pretraining.md` | Markdown | `generate_paper_numbers_suite.py` | Same as CSV | Formatted markdown table detailing pretraining origins. |
| `item8_fold_by_fold_dice.csv` | CSV | `generate_paper_numbers_suite.py` | `results/tables/table4_cross_validation_updated.csv` | Complete validation metrics for Folds 0, 1, 2, 3, and 4 along with Mean +/- SD ($ddof=1$) for all 4 models. |
| `item8_fold_by_fold_dice.md` | Markdown | `generate_paper_numbers_suite.py` | Same as CSV | Formatted markdown table of fold-by-fold cross-validation results. |
| `item9_reproduction_details.csv` | CSV | `generate_paper_numbers_suite.py` | Experimental logs & system environments | Full enumeration of seeds, split parameters, optimizer settings, augmentations, loss functions, software library versions, and hardware specs. |
| `item9_reproduction_details.md` | Markdown | `generate_paper_numbers_suite.py` | Same as CSV | Formatted markdown table of reproducibility specifications. |
| `MANIFEST.md` | Markdown | `generate_paper_numbers_suite.py` | Suite metadata | This manifest file. |

---

## MISSING Evaluations Log

The following evaluations were not executed in earlier experiment suites and are explicitly cataloged as **MISSING** (not estimated or fabricated):
1. **UDIAT Dataset B (External Zero-Shot) - PVTv2-Plain Base (Control):**
   - Checkpoints for Folds 1, 2, 3, and 4 are `MISSING`.
   - Only Fold 0 checkpoint was evaluated (Dice: 80.19%, IoU: 72.05%, HD95: 20.61 px, Precision: 77.26%, Recall: 88.87%, Accuracy: 98.32%, Empty Masks: 1).
2. **UDIAT Dataset B (External Zero-Shot) - Official CMUNeXt:**
   - Checkpoints for Folds 1, 2, 3, and 4 are `MISSING`.
   - Only Fold 0 checkpoint was evaluated (Dice: 70.07%, IoU: 61.07%, HD95: 31.44 px, Precision: 65.39%, Recall: 87.61%, Accuracy: 96.17%, Empty Masks: 1).
3. **UDIAT Dataset B (External Zero-Shot) - SCALE-Former (Full):**
   - Checkpoints for Folds 1, 2, 3, and 4 are `MISSING`.
   - Only Fold 0 checkpoint was evaluated (Dice: 76.11%, IoU: 66.90%, HD95: 30.34 px, Precision: 71.70%, Recall: 92.08%, Accuracy: 97.50%, Empty Masks: 0).
