# Five Final Research Tables for SCALE-Former (Publication Suite)

This directory (`FINAL_OVERLEAF_TABLES/`) contains the five publication-ready IEEE LaTeX tables for the **SCALE-Former** research project. Every numerical value is strictly derived from authoritative, tamper-evident forensic CSV files, verified dataset splits, and authentic literature citations.

---

## 1. Directory Inventory

| File Name | Description | Target Section in IEEE Paper |
|:---|:---|:---|
| **`table1_literature.tex`** | Previous BUSI literature comparison vs. our controlled reproductions | Related Work / Introduction |
| **`table2_main_busi.tex`** | Main 5-fold CV segmentation results on BUSI ($N=647$) across 3 models | Experimental Results |
| **`table3_split_comparison.tex`** | Evaluation split strategy impact: Naive Random vs. Duplicate-Aware Grouped 5-Fold | Benchmark Integrity / Leakage Study |
| **`table4_tumor_size.tex`** | Lesion-size tercile performance breakdown (Small, Medium, Large nodules) | Ablation Study / Multi-Scale Analysis |
| **`table5_udiat.tex`** | External zero-shot domain generalization on UDIAT (163 scans, 815 inference cases) | Generalization / Empirical Evaluation |
| **`ALL_TABLES_COMBINED.tex`** | Master compilable IEEE LaTeX document containing all five tables | Complete Test / Compilation File |
| **`TABLES_README.md`** | Complete documentation, data provenance, and Overleaf integration guide | User Documentation |

---

## 2. Required LaTeX Packages in Overleaf

Add the following packages to your manuscript preamble in Overleaf (before `\begin{document}`):

```latex
\usepackage{booktabs}       % Professional horizontal rules (\toprule, \midrule, \bottomrule)
\usepackage{multirow}       % Multi-row support (required for Table III)
\usepackage{amsmath}        % Mathematical formatting
\usepackage{amssymb}        % Mathematical symbols
\usepackage{graphicx}       % Graphic manipulation (\resizebox if needed)
```

---

## 3. Forensic Traceability & Verification Audit

### TABLE I: Previous BUSI Segmentation Literature (`table1_literature.tex`)
- **Source Files:** `LITERATURE_COMPARISON.csv`, `results/paper_numbers/item1_main_busi_table.csv`, official journal/conference DOIs.
- **Verification Status:** **100% Verified** against published articles:
  - *AAU-net* (Chen et al., *IEEE TMI 2023*, DOI: 10.1109/TMI.2022.3211516): 77.51% Dice, 68.82% IoU, 5-Fold CV on BUSI ($N=780$).
  - *UNeXt* (Valanarasu & Patel, *MICCAI 2022*, DOI: 10.1007/978-3-031-16443-9_3): 79.37% Dice, 66.95% IoU, 80/20 Random Split on BUSI ($N=647$).
  - *CMUNeXt* (Tang et al., *IEEE ISBI 2024*, DOI: 10.1109/ISBI56570.2024.10635609): 79.86% Dice, 71.56% IoU, 70/30 Random Split on BUSI ($N=780$).
  - *Aumente-Maestro et al.* (*CMPB 2025*, DOI: 10.1016/j.cmpb.2024.108540): 77.20%--79.40% Dice, Duplicate-Audited Grouped Split on BUSI ($N=647$).
  - *Controlled Reproductions (This Work):* CMUNeXt: 76.70 $\pm$ 1.92% Dice; PVTv2-Plain: 80.60 $\pm$ 0.71% Dice; SCALE-Former: 79.84 $\pm$ 1.04% Dice (all on identical duplicate-safe grouped 5-fold CV, $N=647$).
- **Corrections Implemented:**
  - Removed unverified preprints and entries from unrelated datasets (e.g., EGE-UNet which evaluated on ISIC skin lesions, TransUNet on Synapse/ACDC, and hypothetical preprints CTO/PBE-UNet/MBE-UNet).
  - Explicitly avoided claiming that all published studies used naive splits; each paper's actual protocol is stated.
  - Marked unavailable metrics as **NR**.

### TABLE II: Main Experimental Comparison on BUSI (`table2_main_busi.tex`)
- **Source Files:** `results/paper_numbers/item1_main_busi_table.csv`, `results/paper_numbers/item2_paired_tests.csv`.
- **Verification Status:** **100% Verified**:
  - `CMUNeXt (Independent Reproduction)`: Fold-Mean Dice = $76.70 \pm 1.92\%$ ($76.72\%$ pooled), IoU = $67.72 \pm 2.08\%$ ($67.74\%$ pooled), Precision = $78.86\%$, Recall = $79.86\%$.
  - `PVTv2-Plain (Baseline)`: Fold-Mean Dice = $\mathbf{80.60 \pm 0.71\%}$ ($\mathbf{80.62\%}$ pooled), IoU = $\mathbf{72.10 \pm 0.47\%}$ ($\mathbf{72.11\%}$ pooled), Precision = $\mathbf{82.36\%}$, Recall = $\mathbf{83.54\%}$.
  - `SCALE-Former (Ours)`: Fold-Mean Dice = $79.84 \pm 1.04\%$ ($79.85\%$ pooled), IoU = $71.41 \pm 0.89\%$ ($71.42\%$ pooled), Precision = $80.97\%$, Recall = $81.80\%$.
- **Statistical Significance (Paired Wilcoxon Signed-Rank Test, $N=647$):**
  - SCALE-Former (Ours) vs. CMUNeXt: $W = 71955.0, p = 1.47 \times 10^{-11}$, mean $\Delta = +3.13\%$ (**Significant**).
  - SCALE-Former (Ours) vs. PVTv2-Plain: $W = 97883.0, p = 0.1451$, mean $\Delta = -0.77\%$ (**Not Statistically Significant**).

### TABLE III: Random Split vs. Duplicate-Aware Grouped Split (`table3_split_comparison.tex`)
- **Source Files:** `results/paper_numbers/item3_leakage_experiment.csv`, `results/paper_numbers/item3_leakage_fold_counts.csv`.
- **Verification Status:** **100% Verified**:
  - `PVTv2-Plain`: Grouped: $80.60 \pm 0.71\%$ Dice, $72.10 \pm 0.47\%$ IoU; Naive: $81.56 \pm 2.66\%$ Dice, $73.35 \pm 2.52\%$ IoU; Difference = **+0.96% Dice** (95% CI: $[-0.15\%, +2.03\%]$), **+1.25% IoU**.
  - `CMUNeXt`: Grouped: $76.70 \pm 1.92\%$ Dice, $67.72 \pm 2.08\%$ IoU; Naive: $78.54 \pm 2.45\%$ Dice, $69.84 \pm 2.28\%$ IoU; Difference = **+1.84% Dice** (95% CI: $[+0.76\%, +2.94\%]$), **+2.12% IoU**.
  - Overlap count: Exactly 166 out of 647 test scans (25.66%) across 5 naive folds have sibling near-duplicates in the training set.
- **Corrections Implemented:**
  - Clearly stated that SCALE-Former (Ours) was evaluated strictly on the certified clean duplicate-aware grouped split; its naive split performance is omitted because it was not evaluated on that split in the experiment records.
  - Adhered strictly to *perceptual near-duplicate overlap* terminology based on 64-bit dHash ($\text{dHash} \le 3$), avoiding unverified claims of confirmed patient-level leakage.

### TABLE IV: Tumor-Size-Wise BUSI Performance (`table4_tumor_size.tex`)
- **Source Files:** `results/paper_numbers/item5_size_terciles.csv`, `results/paper_numbers/item5_size_terciles.md`.
- **Verification Status:** **100% Verified**:
  - **Small Tercile ($N=216$, area ratio $\le 3.17\%$ of scan area, $\le 2,077$ px):**  
    SCALE-Former: **83.51%** (75.64% IoU) | PVTv2-Plain: 83.52% (75.78% IoU) | CMUNeXt: 79.48% (71.19% IoU) | **Margin vs. CMUNeXt: +4.03%**
  - **Medium Tercile ($N=215$, area ratio $3.17\% < r \le 10.39\%$, $2,078 - 6,807$ px):**  
    SCALE-Former: **78.01%** (69.59% IoU) | PVTv2-Plain: 77.21% (68.67% IoU) | CMUNeXt: 73.96% (64.98% IoU) | **Margin vs. CMUNeXt: +4.05%** (+0.80% vs. Plain)
  - **Large Tercile ($N=216$, area ratio $> 10.39\%$, $> 6,807$ px):**  
    SCALE-Former: 78.01% (69.01% IoU) | PVTv2-Plain: **81.10%** (71.87% IoU) | CMUNeXt: 76.71% (67.03% IoU) | Margin vs. CMUNeXt: +1.30%
  - **Overall Pooled ($N=647$):**  
    SCALE-Former: 79.85% (71.42% IoU) | PVTv2-Plain: **80.62%** (72.11% IoU) | CMUNeXt: 76.72% (67.74% IoU) | Margin vs. CMUNeXt: +3.13%
- **Corrections Implemented:**
  - Removed unsupported causal assertions attributing gains mechanistically to size conditioning; presented findings as rigorous observational comparisons across stratified nodule sizes.

### TABLE V: UDIAT External Zero-Shot Evaluation (`table5_udiat.tex`)
- **Source Files:** `results/paper_numbers/item4_external_udiat_complete.csv`, `evaluate_all_4_models_5folds_udiat.py`.
- **Verification Status:** **100% Verified**:
  - `CMUNeXt`: Dice = $70.72 \pm 2.79\%$, IoU = $61.59 \pm 2.49\%$, Precision = $65.98 \pm 2.63\%$, Recall = $87.73 \pm 3.85\%$, HD95 = **NR$^*$**.
  - `PVTv2-Plain`: Dice = $\mathbf{79.42 \pm 0.93\%}$, IoU = $\mathbf{70.99 \pm 1.01\%}$, Precision = $\mathbf{75.70 \pm 1.63\%}$, Recall = $90.70 \pm 1.12\%$, HD95 = **NR$^*$**.
  - `SCALE-Former`: Dice = $78.69 \pm 1.60\%$, IoU = $70.00 \pm 1.92\%$, Precision = $74.83 \pm 2.50\%$, Recall = $\mathbf{90.79 \pm 0.69\%}$, HD95 = **NR$^*$**.
- **Corrections Implemented:**
  - Clarified that 163 distinct clinical images evaluated across 5 fold checkpoints yield 815 checkpoint-image evaluations, not 815 independent patient images.
  - Removed promotional terminology such as "clinical fail-safe", "clinical reliability", and "zero clinical failure rate".
  - Retained empty mask counts strictly as observed output numbers: SCALE-Former: 0 / 815; PVTv2-Plain: 1 / 815; CMUNeXt: 12 / 815.
  - **HD95 Audited and Marked NR:** Code audit of `evaluate_all_4_models_5folds_udiat.py` revealed that `compute_hd95` used `scipy.spatial.distance.directed_hausdorff` (finding maximum extrema) and took `percentile([d_pg, d_gp], 95)` over two scalars with an arbitrary fallback of 50.0 px on empty predictions, rather than calculating a true boundary surface distance distribution. HD95 is therefore marked NR to prevent reporting mathematically flawed numbers.

---

## 4. How to Use in Overleaf

### Option A: Insert Individual Tables via `\input{}`
Upload the `.tex` files into Overleaf and insert them directly:
```latex
\input{FINAL_OVERLEAF_TABLES/table1_literature.tex}
\input{FINAL_OVERLEAF_TABLES/table2_main_busi.tex}
\input{FINAL_OVERLEAF_TABLES/table3_split_comparison.tex}
\input{FINAL_OVERLEAF_TABLES/table4_tumor_size.tex}
\input{FINAL_OVERLEAF_TABLES/table5_udiat.tex}
```

### Option B: Copy-Paste Directly
Open any of the `.tex` files, copy the `\begin{table} ... \end{table}` block, and paste it directly into your manuscript file.

### Option C: Compile Master Test Document
Set `ALL_TABLES_COMBINED.tex` as the main document in Overleaf to compile and inspect all five tables simultaneously.
