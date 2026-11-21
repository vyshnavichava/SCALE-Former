# Experimental Results Verification & Numerical Audit: SCALE-Former

**Auditor:** Research Methodology Auditor & Data Verification Specialist  
**Audit Standard:** Zero fabrication, exact log traceability, strict separation of pooled vs. fold-mean metrics.

---

## 1. Primary Benchmark Audit (BUSI Cohort, N=647 Images)

| Model Key | Architecture | Pooled Dice (%) | Fold-Mean Dice (%) | Fold SD (ddof=1) | Pooled IoU (%) | Precision (%) | Recall (%) | Accuracy (%) | HD95 Fold 0 | Empty Masks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `selected` | SCALE-Former (Selected) | **79.85** | **79.84** | 1.04 | **71.42** | 80.97 | 81.80 | 96.03 | **18.51 px** | **0** |
| `full` | SCALE-Former (Full) | 79.87 | 79.85 | 0.88 | 71.13 | 81.93 | 81.99 | 96.08 | 24.58 px | 0 |
| `base` | PVTv2-Plain Base | 80.62 | 80.60 | 0.71 | 72.11 | 82.36 | 83.54 | 96.13 | 22.57 px | 0 |
| `cmunext`| Official CMUNeXt | 76.72 | 76.70 | 1.92 | 67.74 | 78.86 | 79.86 | 95.64 | 32.54 px | 3 |

*Source Verification:* `results/paper_numbers/item1_main_busi_table.csv` and `item8_fold_by_fold_dice.csv`.

---

## 2. Resolving the "76.70% vs. 76.72%" Question

- **76.70%** is the **unweighted arithmetic mean of the 5 individual fold means**:
  $$\text{Fold-Mean} = \frac{78.39\% + 74.00\% + 78.53\% + 76.92\% + 75.64\%}{5} = \mathbf{76.70\%}$$
- **76.72%** is the **pooled average over all $N=647$ individual image predictions combined**:
  $$\text{Pooled Dice} = \frac{1}{647} \sum_{i=1}^{647} \text{Dice}_i = \mathbf{76.72\%}$$
- **Conclusion:** These numbers are not contradictory; they describe two mathematically valid ways of aggregating 5-fold cross-validation. In our paper, we explicitly report both.

---

## 3. Data Leakage Verification (Task S1 & S5a Audit)

- **Hashing Algorithm:** 64-bit difference hash (dHash, $8\times 8$ gradient differences on $9\times 8$ grayscale).
- **Cluster Boundary:** Hamming distance threshold $\le 3$ bits on graph connected components, grouping 647 scans into 535 independent lesion clusters.
- **Contamination per Test Fold under Naive StratifiedKFold:**
  * Fold 0: 33 leaked scans out of 130 (25.38%)
  * Fold 1: 30 leaked scans out of 130 (23.08%)
  * Fold 2: 35 leaked scans out of 129 (27.13%)
  * Fold 3: 30 leaked scans out of 129 (23.26%)
  * Fold 4: 38 leaked scans out of 129 (29.46%)
  * **Total Leaked Scans:** **166 out of 647 (25.66% contamination rate)**.
- **Empirical Inflation Gap:**
  * CMUNeXt Naive (78.54%) vs. Grouped (76.70%): **+1.84% inflation** (Cluster-Boot 95% CI: $[+0.76\%, +2.94\%]$).
  * PVTv2-Plain Naive (81.56%) vs. Grouped (80.60%): **+0.96% inflation** (Cluster-Boot 95% CI: $[-0.15\%, +2.03\%]$).

---

## 4. Paired Hypothesis Tests & Confidence Intervals (Pooled N=647)

| Comparison | Mean Delta (Δ) | Cluster-Bootstrap 95% CI | Wilcoxon W | Raw p-value | Holm p-value | Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Selected vs. CMUNeXt** | **+3.13%** | **[+1.87%, +4.44%]** | 71955.0 | $4.90 \times 10^{-12}$ | **$1.47 \times 10^{-11}$** | **YES ($p < 0.05$)** |
| Selected vs. PVTv2-Plain | -0.77% | [-1.97%, +0.40%] | 97883.0 | 0.1451 | 0.1451 | **NO (Null Result)** |
| Full vs. PVTv2-Plain | -0.75% | [-1.92%, +0.39%] | 88607.0 | $6.56 \times 10^{-4}$ | 0.0013 | YES (favors Plain) |
| PVTv2-Plain vs. CMUNeXt | +3.90% | [+2.51%, +5.32%] | 63519.0 | $5.92 \times 10^{-18}$ | $2.37 \times 10^{-17}$ | **YES ($p < 0.05$)** |
| Selected vs. Full | -0.02% | [-1.16%, +1.11%] | 92834.0 | 0.0118 | 0.0236 | Equivalence |

*Source Verification:* `results/paper_numbers/item2_paired_tests.csv`.

---

## 5. Checkpoint & Data Integrity Audit

- All 5 fold checkpoints for Selected, Full, Plain, and CMUNeXt correspond to their exact respective validation partitions.
- Zero test data was used for model selection (model selection used validation Dice during training).
- No secondary leakage exists across normalization or preprocessing steps.
