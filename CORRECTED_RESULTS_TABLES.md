# CORRECTED AND VERIFIED RESULTS TABLES
## Project: SCALE-Former Conference Paper Revision
**Audited Date:** November 2026  
**Evaluation Standard:** 5-Fold Duplicate-Safe Grouped Cross-Validation (BUSI $N=647$) & External Zero-Shot (UDIAT $N=163$)

---

### TABLE I: Main BUSI 5-Fold Cross-Validation and Pooled Performance ($N=647$ Scans)
*Protocol: Duplicate-safe grouped 5-fold cross-validation. Sample standard deviation ($ddof=1$) across folds. All 647 out-of-fold predictions evaluated exactly once.*

| Model Architecture | Fold-Mean Dice (%) | Pooled Dice (%) | Fold-Mean IoU (%) | Pooled IoU (%) | Precision (%) | Recall (%) | Accuracy (%) | Fold 0 HD95 (px) | Empty Masks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SCALE-Former Selected (Fixed SATPA 1/3, 1/3, 1/3)** | 79.84 $\pm$ 1.04 | 79.85 | 71.41 $\pm$ 0.89 | 71.42 | 80.97 | 81.80 | 96.03 | **18.51** | **0 / 647** |
| **SCALE-Former Full (Learned Gating)** | 79.85 $\pm$ 0.88 | 79.87 | 71.12 $\pm$ 0.84 | 71.13 | 81.93 | 81.99 | 96.08 | 24.58 | **0 / 647** |
| **PVTv2-Plain Base (Control Baseline)** | **80.60 $\pm$ 0.71** | **80.62** | **72.10 $\pm$ 0.47** | **72.11** | 82.36 | 83.54 | 96.13 | 22.57 | **0 / 647** |
| **Official CMUNeXt Reproduction [ISBI 2024]** | 76.70 $\pm$ 1.92 | 76.72 | 67.72 $\pm$ 2.08 | 67.74 | 78.86 | 79.86 | 95.64 | 32.54 | 3 / 647 |
| **Margin: Selected vs. Official CMUNeXt** | **+3.14%** | **+3.13%** | **+3.69%** | **+3.68%** | +2.11% | +1.94% | +0.39% | **-14.03 px** | **-3 masks** |
| **Margin: Selected vs. PVTv2-Plain Base** | *-0.76%* | *-0.77%* | *-0.69%* | *-0.69%* | -1.39% | -1.74% | -0.10% | **-4.06 px** | 0 masks |

*Note on HD95:* Fold 0 HD95 is 18.51 px (median 6.57 px) for Selected, 22.57 px for PVTv2-Plain, 24.58 px for Full, and 32.54 px for CMUNeXt. In Fold 1 of Selected, an evaluation script fallback bug assigned all 130 test scans a 243.00 px fallback value, producing an anomalous 5-fold pooled average of 196.16 px.

---

### TABLE II: External Zero-Shot Generalization on UDIAT Benchmark ($N=163$ Scans, 5 Folds = 815 Inferences)
*Protocol: All 20 trained checkpoints evaluated on 163 external UDIAT images without fine-tuning.*

| Model Architecture | 5-Fold Mean Dice (%) | 5-Fold Mean IoU (%) | Precision (%) | Recall (%) | Accuracy (%) | 5-Fold HD95 (px) | Total Empty Masks (Mean/Fold) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SCALE-Former Selected (Fixed SATPA)** | 78.69 $\pm$ 1.60 | 70.00 $\pm$ 1.92 | 74.83 $\pm$ 2.50 | 90.79 $\pm$ 0.69 | 97.66 $\pm$ 0.29 | 23.74 $\pm$ 2.80 | **0 / 815** (0.0 $\pm$ 0.0) |
| **SCALE-Former Full (Learned Gating)** | 78.65 $\pm$ 2.98 | 69.83 $\pm$ 3.27 | 75.26 $\pm$ 4.82 | 90.80 $\pm$ 1.96 | 97.68 $\pm$ 0.36 | 25.49 $\pm$ 4.53 | **0 / 815** (0.0 $\pm$ 0.0) |
| **PVTv2-Plain Base (Control Baseline)** | **79.42 $\pm$ 0.93** | **70.99 $\pm$ 1.01** | 75.70 $\pm$ 1.63 | 90.70 $\pm$ 1.12 | 97.87 $\pm$ 0.30 | **23.31 $\pm$ 1.93** | 1 / 815 (0.2 $\pm$ 0.4) |
| **Official CMUNeXt Reproduction** | 70.72 $\pm$ 2.79 | 61.59 $\pm$ 2.49 | 65.98 $\pm$ 2.63 | 87.73 $\pm$ 3.85 | 96.80 $\pm$ 0.54 | 31.76 $\pm$ 3.01 | 12 / 815 (2.4 $\pm$ 3.2) |
| **Margin: Selected vs. Official CMUNeXt** | **+7.97%** | **+8.41%** | +8.85% | +3.06% | +0.86% | **-8.02 px** | **-12 empty masks** |
| **Margin: Selected vs. PVTv2-Plain Base** | *-0.73%* | *-0.99%* | -0.87% | +0.09% | -0.21% | +0.43 px | **-1 empty mask** |

---

### TABLE III: Tumor Scale Tercile Stratification Across Full BUSI Cohort ($N=647$ Scans)
*Protocol: Evaluated across pooled out-of-fold predictions. Small ($N=216$, area $\le 2.47\%$), Medium ($N=215$, area $2.47\% - 6.84\%$), Large ($N=216$, area $> 6.84\%$).*

| Model Architecture | Small Dice (%) | Small IoU (%) | Medium Dice (%) | Medium IoU (%) | Large Dice (%) | Large IoU (%) | Overall Dice (%) | Overall IoU (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SCALE-Former Selected** | 83.51 | 75.64 | **78.01** | **69.59** | 78.01 | 69.01 | 79.85 | 71.42 |
| **SCALE-Former Full** | 82.92 | 74.62 | 78.21 | 69.63 | 78.48 | 69.13 | 79.87 | 71.13 |
| **PVTv2-Plain Base** | **83.52** | **75.78** | 77.21 | 68.67 | **81.10** | **71.87** | **80.62** | **72.11** |
| **Official CMUNeXt** | 79.48 | 71.19 | 73.96 | 64.98 | 76.71 | 67.03 | 76.72 | 67.74 |
| **Margin: Selected vs. CMUNeXt** | **+4.03%** | **+4.45%** | **+4.05%** | **+4.61%** | **+1.30%** | **+1.98%** | **+3.13%** | **+3.68%** |
| **Margin: Selected vs. PVTv2-Plain** | *-0.01%* | *-0.14%* | **+0.80%** | **+0.92%** | *-3.09%* | *-2.86%* | *-0.77%* | *-0.69%* |

---

### TABLE IV: Systematic Component Ablation Study on Held-Out Test Set (Fold 0, Seed 0, $N=135$)
*Protocol: Models trained for 100 epochs on Fold 0 training partition ($N=447$) and validated on Fold 0 validation partition ($N=65$).*

| Configuration | SATPA Gate | Size Head \& FiLM | Loss Formulation | Val Dice (%) | Peak Epoch | Test Dice (%) | Test IoU (%) | HD95 Mean (px) | HD95 Med (px) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SCALE-Former (Full Model)** | Learned dynamic | Yes (Identity) | Size-aware + DS | 79.52 | 12 | 80.64 | 71.18 | 24.58 | 9.00 |
| **w/ Fixed SATPA [SELECTED]** | Fixed (1/3, 1/3, 1/3) | Yes (Identity) | Size-aware + DS | **80.19** | 45 | **81.34** | **72.42** | **18.51** | **6.57** |
| **w/ Heuristic Mean-Ratio Gate** | Heuristic log-area | Yes (Identity) | Size-aware + DS | 79.73 | 76 | 81.76 | 72.68 | 21.10 | 7.32 |
| **w/o FiLM (Size Head only)** | Learned dynamic | Head w/o FiLM | Size-aware + DS | 79.03 | 71 | 81.41 | 72.66 | 20.01 | 6.38 |
| **w/o Size Head \& FiLM** | Learned dynamic | Disabled | Size-aware + DS | 79.63 | 33 | 81.56 | 72.28 | 20.16 | 6.69 |
| **w/o Size Loss (Standard Loss)** | Learned dynamic | Yes (Identity) | Standard Dice+BCE | 78.44 | 41 | 78.71 | 70.02 | 28.59 | 7.21 |
| **Fixed SATPA + No FiLM** | Fixed (1/3, 1/3, 1/3) | Disabled | Size-aware + DS | 79.30 | 64 | 80.11 | 71.66 | 23.09 | 7.62 |
| **Fixed SATPA + Standard Loss** | Fixed (1/3, 1/3, 1/3) | Yes (Identity) | Standard Dice+BCE | 79.98 | 33 | 82.08 | 72.80 | 19.68 | 8.49 |
| **No FiLM + Standard Loss** | Learned dynamic | Disabled | Standard Dice+BCE | 79.42 | 70 | 80.85 | 72.42 | 24.38 | 6.62 |
| **PVTv2-Plain Base (Control)** | None (Plain Conv) | None | Standard Dice+BCE | 79.80 | 25 | 81.32 | 72.60 | 22.57 | 6.08 |

---

### TABLE V: Standardized Computational Efficiency Benchmark (Nvidia Tesla T4 GPU)
*Protocol: Input resolution $256 \times 256$, batch size 1, FP16 precision, 100 warmup + 300 measured runs.*

| Model Architecture | Parameters | GMACs | GFLOPs (IEEE $2\times$ MACs) | Peak VRAM (MB) | Mean Latency (ms) | Latency SD (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SCALE-Former Selected** | 14.08M | 5.46 | 10.93 | 72.8 | 14.15 | 0.97 |
| **SCALE-Former Full** | 14.09M | 5.46 | 10.93 | 100.7 | 16.42 | 1.06 |
| **PVTv2-Plain Base (Control)** | 13.99M | 5.45 | 10.90 | 102.3 | 10.10 | 0.32 |
| **Official CMUNeXt (Core Network)** | 3.15M | 7.42 | 14.84 | 73.2 | 9.12 | 0.28 |
| **Official CMUNeXt (Runner Wrapper)** | 5.52M | 11.20 | 22.41 | 73.2 | 9.12 | 0.28 |

---

### TABLE VI: Perceptual Near-Duplicate Data Leakage Audit (BUSI Cohort)
*Audit standard: 64-bit difference hash ($\text{dHash} \le 3$). 126 duplicate pairs, 98 multi-image clusters, 535 total semantic clusters.*

#### Part A: Fold-by-Fold Leaked Scans in Naive Stratified 5-Fold Cross-Validation
| Fold Index | Split Type | Test Partition Size | Leaked Scans (Training Duplicate Present) | Leakage Percentage (%) |
| :---: | :---: | :---: | :---: | :---: |
| Fold 0 | Naive StratifiedKFold | 130 | 33 | 25.38% |
| Fold 1 | Naive StratifiedKFold | 130 | 30 | 23.08% |
| Fold 2 | Naive StratifiedKFold | 129 | 35 | 27.13% |
| Fold 3 | Naive StratifiedKFold | 129 | 30 | 23.26% |
| Fold 4 | Naive StratifiedKFold | 129 | 38 | 29.46% |
| **Cohort Total** | **Naive StratifiedKFold** | **647** | **166** | **25.66%** |

#### Part B: Artificial Metric Inflation from Cross-Split Leakage
| Model Architecture | Duplicate-Safe Grouped 5-Fold Dice | Naive 5-Fold Dice | Inflation Gap (Naive - Grouped) | Cluster-Bootstrap 95% CI |
| :--- | :---: | :---: | :---: | :---: |
| **PVTv2-Plain Base (Control)** | 80.60 $\pm$ 0.71% | 81.56 $\pm$ 2.66% | **+0.96%** | [-0.15%, +2.03%] |
| **Official CMUNeXt Reproduction** | 76.70 $\pm$ 1.92% | 78.54 $\pm$ 2.45% | **+1.84%** | [+0.76%, +2.94%] |

---

### TABLE VII: Paired Statistical Significance Tests Across All 647 Scans
*Protocol: Paired Wilcoxon signed-rank tests across $N=647$ paired out-of-fold test predictions on BUSI. Multiplicity controlled via Holm-Bonferroni correction.*

| Comparison | Mean Delta (%) | Cluster-Boot 95% CI | Wilcoxon W | Raw p-value | Holm p ($m=4$) | Holm p ($m=6$) | Statistically Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Selected vs. CMUNeXt** | **+3.13%** | [+1.87%, +4.44%] | 71,955.0 | $4.90 \times 10^{-12}$ | $1.47 \times 10^{-11}$ | $2.45 \times 10^{-11}$ | **YES ($p < 0.001$)** |
| **Selected vs. PVTv2-Plain** | *-0.77%* | [-1.97%, +0.40%] | 97,883.0 | 0.1451 | 0.1451 | 0.1451 | **NO ($p \ge 0.05$)** |
| **Full vs. PVTv2-Plain** | *-0.75%* | [-1.92%, +0.39%] | 88,607.0 | $6.56 \times 10^{-4}$ | 0.0013 | 0.0020 | **YES ($p < 0.01$)** |
| **PVTv2-Plain vs. CMUNeXt** | **+3.90%** | [+2.51%, +5.32%] | 63,519.0 | $5.92 \times 10^{-18}$ | $2.37 \times 10^{-17}$ | $3.55 \times 10^{-17}$ | **YES ($p < 0.001$)** |
| **Selected vs. Full** | *-0.02%* | [-1.16%, +1.11%] | 92,834.0 | 0.0118 | 0.0236 | 0.0236 | **YES ($p < 0.05$)** |
