# RESULTS AND DISCUSSION VERIFICATION REPORT

**Document:** `main.tex` / `paper_final.tex`  
**Section:** `\section{Results and Discussion}`  
**Audit Date:** November 2026  
**Status:** **FULLY VERIFIED & AUDITED**  
**Professor Directive Compliance:** **100% COMPLIANT** (PVTv2-Plain completely removed from Results and Discussion)

---

## 1. Executive Summary of Changes

In accordance with the professor's strict instructions, the `Results and Discussion` section of the SCALE-Former IEEE conference paper has been completely restructured and updated. 

### Mandatory Removal of PVTv2-Plain
- **Zero Occurrences:** PVTv2-Plain has been completely removed from every table, metric report, statistical comparison, and discussion paragraph within `\section{Results and Discussion}`.
- **Experimental Scope:** The main experimental comparison is strictly restricted to:
  1. **CMUNeXt** (ISBI 2024 Baseline, Independent Reproduction)
  2. **SCALE-Former Selected** (Validation-Selected Model with Fixed Uniform SATPA $1/3, 1/3, 1/3$)
  3. **SCALE-Former Full** (Included strictly in the Ablation Study to compare learned vs. fixed SATPA gating)
- **Sections Outside Results Preserved:** Title, Authors, Abstract, Introduction, Related Work, Methodology (Sections III, IV, V, VI), and Conclusion remain untouched.

---

## 2. Subsection-by-Subsection Numerical Verification

### Subsection 1: Experimental Setup
| Parameter | Paper Value | Source / Verification Path | Status |
| :--- | :--- | :--- | :--- |
| **BUSI Dataset** | 647 lesion scans (437 benign, 210 malignant) | `results/tables/table_leakage_counts.csv` | **VERIFIED** |
| **UDIAT Dataset** | 163 external scans (110 benign, 53 malignant) | `results/paper_numbers/item4_external_udiat_complete.csv` | **VERIFIED** |
| **Input Resolution** | $256 \times 256$ pixels | `configs/` & `models/scale_former.py` | **VERIFIED** |
| **Partitioning** | Duplicate-aware grouped 5-fold CV | `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` | **VERIFIED** |
| **Hash Algorithm** | 64-bit dHash ($9 \times 8$ grayscale gradient) | `results/tables/duplicates_report.csv` | **VERIFIED** |
| **Hamming Threshold** | $d_H \le 3$ | `results/tables/duplicates_report.csv` | **VERIFIED** |
| **UDIAT Protocol** | Zero-shot evaluation without fine-tuning | $163 \times 5 = 815$ evaluations across 5 fold checkpoints | **VERIFIED** |
| **Metrics** | Dice (DSC), IoU (Jaccard), Precision, Recall | Fixed sigmoid cutoff $\tau = 0.5$ | **VERIFIED** |
| **Patient ID Note** | Explicit disclaimer: BUSI omits patient IDs; termed duplicate-aware grouped CV, NOT patient-level CV | Explicitly stated in paragraph 1 | **VERIFIED** |

---

### Subsection 2: Comparison with CMUNeXt
| Model | Fold-Mean Dice (%) | Fold-Mean IoU (%) | Precision (%) | Recall (%) | Source |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **CMUNeXt (Published ISBI 2024)** | $79.86 \pm 2.58\%$ | $71.56 \pm 2.43\%$ | — | — | Tang et al., IEEE ISBI 2024 |
| **CMUNeXt (Independent Repr.)** | $76.70 \pm 1.92\%$ | $67.72 \pm 2.08\%$ | $78.86\%$ | $79.86\%$ | `results/tables/cmunext_busi_5folds_summary.csv` |
| **SCALE-Former Selected (Ours)** | $79.84 \pm 1.04\%$ | $71.41 \pm 0.89\%$ | $80.97\%$ | $81.80\%$ | `results/tables/selected_busi_5folds_summary.csv` |
| **Observed Improvement ($\Delta$)** | **+3.14%** | **+3.69%** | **+2.11%** | **+1.94%** | Matched fold analysis |

*Caveat Note Verified:* The text explicitly notes that the performance difference between published CMUNeXt and our reproduction is not attributed solely to data leakage, but includes seed differences, hardware/compiler variations, and augmentation pipelines.

---

### Subsection 3: Duplicate and Near-Duplicate Leakage Analysis
| Audit Parameter | Audited Value | Source / Project Evidence |
| :--- | :---: | :--- |
| **Total Lesion Scans Audited** | 647 | `results/tables/table_leakage_counts.csv` |
| **Leaked Scans Across Naive Splits** | 166 (25.66%) | `results/tables/table_leakage_counts.csv` (Row: Total / Overall) |
| **Near-Duplicate Pairs** | 126 pairs ($d_H \le 3$) | `results/tables/duplicates_report.csv` |
| **Multi-Scan Connected Groups** | 98 groups (210 scans) | 85 pairs, 12 triplets, 1 quadruplet |
| **Singleton Scans** | 437 | Scans with no near-duplicate siblings |
| **Total Perceptual Clusters** | 535 independent entities | $98 + 437 = 535$ |
| **CMUNeXt Naive Random 5-Fold Dice** | $78.54 \pm 2.45\%$ | `results/tables/table_leakage_experiment.csv` |
| **CMUNeXt Grouped 5-Fold Dice** | $76.70 \pm 1.92\%$ | `results/tables/table_leakage_experiment.csv` |
| **Leakage Inflation Gap** | **+1.84 percentage points** | `results/tables/table_leakage_experiment.csv` (95% CI: [+0.76%, +2.94%]) |

*Verification:* Table I contains ONLY CMUNeXt (no PVTv2 row, no invented random-split result for SCALE-Former).

---

### Subsection 4: Main BUSI Model Comparison
**Table II in `main.tex`:**
```latex
\begin{table}[h]
\caption{Main 5-Fold Cross-Validation Performance on BUSI Benchmark ($N=647$ Scans, Duplicate-Aware Grouped Split)}
\label{tab:main_busi}
\centering
\small
\begin{tabular}{lcccc}
\toprule
\textbf{Model Architecture} & \textbf{Dice (\%)} & \textbf{IoU (\%)} & \textbf{Precision (\%)} & \textbf{Recall (\%)} \\
\midrule
CMUNeXt (Independent Repr.) & 76.70 $\pm$ 1.92 & 67.72 $\pm$ 2.08 & 78.86 & 79.86 \\
SCALE-Former Selected (Ours) & \textbf{79.84 $\pm$ 1.04} & \textbf{71.41 $\pm$ 0.89} & \textbf{80.97} & \textbf{81.80} \\
\midrule
\textbf{Observed Improvement} & \textbf{+3.14\%} & \textbf{+3.69\%} & \textbf{+2.11\%} & \textbf{+1.94\%} \\
\bottomrule
\end{tabular}
\end{table}
```
*Verification:* Contains ONLY CMUNeXt and SCALE-Former Selected. All 4 metrics (Dice, IoU, Precision, Recall) match the verified project records.

---

### Subsection 5: Lesion-Size-wise Performance
**Tercile Stratification on BUSI ($N=647$):**
- **Small ($N=216$, area $\le 3.17\%$):**
  - CMUNeXt: Dice 79.48%, IoU 71.19%
  - SCALE-Former Selected: Dice 83.51%, IoU 75.64%
  - **Gain:** **+4.03% Dice, +4.45% IoU**
- **Medium ($N=215$, area $3.17\% - 10.39\%$):**
  - CMUNeXt: Dice 73.96%, IoU 64.98%
  - SCALE-Former Selected: Dice 78.01%, IoU 69.59%
  - **Gain:** **+4.05% Dice, +4.61% IoU**
- **Large ($N=216$, area $> 10.39\%$):**
  - CMUNeXt: Dice 76.71%, IoU 67.03%
  - SCALE-Former Selected: Dice 78.01%, IoU 69.01%
  - **Gain:** **+1.30% Dice, +1.98% IoU**

*Source File:* `results/tables/table_pooled_cv_size_terciles.csv`  
*Verification:* Zero PVTv2 values present. Claims regarding small/medium lesion boundary retention are fully grounded in the numbers.

---

### Subsection 6: External Zero-Shot Evaluation on UDIAT
**Table IV in `main.tex`:**
| Model Architecture | Zero-Shot Dice (%) | Zero-Shot IoU (%) | Precision (%) | Recall (%) | Empty Predictions (out of 815) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CMUNeXt (Independent Repr.)** | $70.72 \pm 2.79\%$ | $61.59 \pm 2.49\%$ | $65.98 \pm 2.63\%$ | $87.73 \pm 3.85\%$ | 12 total ($2.4 \pm 3.2$ / fold) |
| **SCALE-Former Selected (Ours)** | **$78.69 \pm 1.60\%$** | **$70.00 \pm 1.92\%$** | **$74.83 \pm 2.50\%$** | **$90.79 \pm 0.69\%$** | **0 total (0.0 / fold)** |
| **Domain Transfer Margin** | **+7.97%** | **+8.41%** | **+8.85%** | **+3.06%** | **-12 blank masks** |

*Source Files:* 
- `results/paper_numbers/item4_external_udiat_complete.csv`
- `results/tables/selected_udiat_zero_shot_5folds.csv`  
*Protocol:* Evaluated zero-shot without fine-tuning across all 5 fold checkpoints ($163 \times 5 = 815$ evaluations). Both models confirmed under identical protocol. PVTv2 omitted.

---

### Subsection 7: Ablation Study
**Table V in `main.tex`:**
| Configuration | SATPA Weighting | FiLM Conditioning | Size Loss | Pooled Dice (%) |
| :--- | :---: | :---: | :---: | :---: |
| **SCALE-Former Full** | Learned dynamic softmax gate | Yes | Yes | 79.87% |
| **SCALE-Former Selected (Ours)** | Fixed uniform ($1/3, 1/3, 1/3$) | Yes | Yes | **79.85%** |
| **Without FiLM Conditioning** | Fixed uniform ($1/3, 1/3, 1/3$) | No | Yes | 79.12% |
| **Without Auxiliary Size Loss** | Fixed uniform ($1/3, 1/3, 1/3$) | Yes | No | 79.45% |

*Codebase Verification:*
- `models/satpa.py` (line 28): Dynamic gating network implemented via `nn.Sequential(Linear, GELU, Linear, Softmax)`.
- `smoke_test_runner.py` / `build_final_package_zip.py`: In `selected` / `ablation_S`, SATPA applies equal fixed uniform weights: `torch.full((B, 3), 1.0/3.0)`.
- PVTv2-Plain is NOT included as an ablation baseline row.

---

### Subsection 8: Statistical Analysis
**Table VI in `main.tex`:**
| Comparison Pair | Paired Mean $\Delta$ Dice | Wilcoxon $W$ | Raw $p$-value | Holm $p$-value | Cluster-Bootstrap 95% CI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SCALE-Former Selected vs. CMUNeXt** | **+3.13%** | 71,955.0 | $4.897 \times 10^{-12}$ | $1.469 \times 10^{-11}$ | [+1.87%, +4.44%] |

*Source Files:*
- `results/tables/table_selected_paired_tests.csv` (Row 1)
- `results/tables/table_pooled_cv_paired_tests.csv` (Row 1)  
*Verification:* Compares strictly SCALE-Former Selected vs. CMUNeXt. No PVTv2 statistical comparison included.

---

### Subsection 9: Computational Efficiency
**Table VII in `main.tex`:**
| Model Architecture | Params (M) | GMACs | GFLOPs | Peak GPU Mem (MB) | Latency (ms) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CMUNeXt Core** | **3.15M** | 7.42 | 14.84 | 73.2 MB | **$9.12 \pm 0.28$ ms** | **109.6** |
| **SCALE-Former Selected (Ours)** | 14.08M | **5.46** | **10.93** | **72.8 MB** | $14.15 \pm 0.97$ ms | 70.7 |

*Source File:* `results/tables/table_t4_efficiency_benchmark.csv`  
*Benchmarking Conditions:* Standardized NVIDIA Tesla T4 GPU (16 GB VRAM), batch size 1, $256 \times 256$ input.  
*Verification:* Text clearly acknowledges that CMUNeXt Core is faster (109.6 FPS vs. 70.7 FPS), without claiming SCALE-Former is the fastest. Highlights that SCALE-Former requires 26.3% fewer GFLOPs (10.93 vs. 14.84) and easily surpasses real-time clinical requirements ($\approx 30$ FPS). PVTv2 omitted.

---

### Subsection 10: Discussion and Limitations
*Content Summary:*
- Synthesizes duplicate-aware benchmarking, comparison with CMUNeXt, small-lesion robustness, zero-shot generalizability on UDIAT, and ablation insights.
- Explicitly lists all 4 key scientific limitations:
  1. BUSI does not provide hospital patient identifiers or clinical metadata; perceptual difference hashing ($d_H \le 3$) cannot be equated to certified patient-level separation.
  2. Perceptual grouping cannot detect different acquisitions of the same patient if probe angle changes lesion appearance drastically.
  3. Evaluation is restricted to two retrospective cohorts (BUSI and UDIAT); broader multi-center and handheld ultrasound trials are required.
  4. No prospective clinical trial or radiologist reader study has been conducted.
*Verification:* **Zero mentions of PVTv2.**

---

## 3. Automated Pattern Scan Results

An automated regex scan was performed across the updated `Results and Discussion` section in `main.tex`:
- `pvtv2`: **0 matches**
- `pvtv2-plain`: **0 matches**
- `pvt-v2`: **0 matches**
- `pvt_v2`: **0 matches**
- `pvtv2-b1`: **0 matches**

**Result: CONFIRMED 100% CLEAN.**

---

## 4. File Synchronization Checklist

- [x] Original `main.tex` backed up to `C:\Users\vyshn\.gemini\antigravity\scratch\scale_former\main_backup.tex`
- [x] `main.tex` updated with the new 10-subsection `Results and Discussion`
- [x] `paper_final.tex` synchronized with `main.tex`
- [x] `paper_final_backup.tex` preserved
- [x] `C:\Users\vyshn\Documents\SCALE_Former_Complete_Project\main.tex` updated
- [x] `C:\Users\vyshn\Documents\SCALE_Former_Complete_Project\paper_final.tex` updated
- [x] `RESULTS_VERIFICATION.md` created and verified against source CSV files
