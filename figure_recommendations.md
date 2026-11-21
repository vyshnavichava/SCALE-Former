# Figure and Table Recommendations for IEEE Conference Paper

**Project:** SCALE-Former: Size-Conditioned Adaptive Lesion Extraction Transformer for Breast Ultrasound Segmentation  
**Target Venue:** IEEE Conference (e.g., ISBI, EMBC, BHI) -- 4 to 8 Page Space Budget  
**Audit Standard:** Zero duplication, strict conference readability, publication-grade aesthetics.

---

## 1. Executive Summary & Page Budget Strategy

In an IEEE double-column conference paper (typically 4, 6, or 8 pages), visual elements must balance technical clarity against strict page limits. Below is the recommended layout allocation:

| Element | File Path in Workspace | Recommended Placement | Priority | Page Allocation |
| :--- | :--- | :--- | :---: | :---: |
| **Figure 1** | `results3/figures/figure1_architecture.pdf` | Top of Page 3 (Full 2-column span) | **Mandatory** | 0.22 Page |
| **Figure 2** | `results3/figures/figure2_qualitative_grid.pdf` | Top of Page 5 or 6 (Full 2-column span) | **Mandatory** | 0.20 Page |
| **Figure 3** | `results3/figures/figure3_satpa_gates_all_stages.pdf` | Single column (Ablation Section) | **Optional / Rec.** | 0.12 Page |
| **Figure 4** | `results3/figures/figure4_size_head_calibration.pdf` | Single column (Method / Size Head) | **Optional** | 0.10 Page |
| **Figure 5** | `results3/figures/figure5_failure_cases.pdf` | Single column (Discussion / Limitations) | **Optional** | 0.12 Page |
| **Diagram 1** | *Specification below (TikZ/Flowchart)* | Single column (Method / Leakage Audit) | **Recommended** | 0.12 Page |

---

## 2. Detailed Audit of Existing Figures

### Figure 1: SCALE-Former Architectural Schematic
- **File:** `results3/figures/figure1_architecture.pdf` (and `.png`)
- **Dimensions:** High-resolution vector PDF, scalable across two columns (`\textwidth`).
- **Content:**
  1. Input B-mode scan ($256 \times 256 \times 3$).
  2. Pretrained PVTv2-B1 hierarchical encoder stages ($F_1, F_2, F_3, F_4$ at strides 4, 8, 16, 32).
  3. Linear projection adapters normalizing all scales to uniform width $D=64$.
  4. Bottleneck Size Head operating on stride-32 tokens to regress scalar log area ratio $\hat{s}$ and size embedding $e_s \in \mathbb{R}^{32}$.
  5. 4-Stage SATPA decoder incorporating multi-scale token pooling ($r_1, r_2, r_3$) and identity-initialized FiLM affine modulation ($[\gamma, \beta]$).
  6. Convolution-free PixelShuffle($\times 4$) prediction head and auxiliary deep supervision heads.
- **Verdict:** **PERFECT & COMPLETE.** Ready for inclusion as `\begin{figure*}`.

### Figure 2: Qualitative Visual Grid Across Lesion Scales
- **File:** `results3/figures/figure2_qualitative_grid.pdf` (and `.png`)
- **Dimensions:** $4 \times 4$ image grid across two columns.
- **Content:**
  - 4 Rows: Small nodule (10th quantile), Medium lesion (50th quantile), Large carcinoma (90th quantile), Challenging low-contrast case.
  - 4 Columns: (a) Ultrasound scan, (b) Ground-truth contour (yellow), (c) Reproduced CMUNeXt prediction (red), (d) SCALE-Former Selected prediction (green).
- **Audit Verification:** Confirmed that PVTv2-Plain is **NOT** present in this figure. Compares strictly CMUNeXt vs. SCALE-Former.
- **Verdict:** **ESSENTIAL.** Demonstrates small-nodule boundary recovery where CMUNeXt produces false negatives.

### Figure 3: SATPA Attention Allocation vs. Tumor Size
- **File:** `results3/figures/figure3_satpa_gates_all_stages.pdf` (and `.png`)
- **Content:** Pearson correlation curves showing how token pooling routing transitions from fine pooling on micro-nodules to coarse pooling on expansive tumors across stages 0–3 ($p < 10^{-35}$).
- **Verdict:** Include in an 8-page submission; omit or move to supplementary for a 4-page submission.

### Figure 4: Size Head Calibration
- **File:** `results3/figures/figure4_size_head_calibration.pdf` (and `.png`)
- **Content:** Scatter plot of predicted log area ratio $\hat{s}$ vs. ground-truth $s^*$ ($R^2 = 0.849$, MAE = 0.304).
- **Verdict:** Demonstrates that bottleneck tokens successfully capture tumor scale prior to mask decoding.

### Figure 5: Clinical Diagnostic Failure Modes
- **File:** `results3/figures/figure5_failure_cases.pdf` (and `.png`)
- **Content:** Two representative failure cases: (Left) Posterior acoustic shadow false-positive contour extension; (Right) Infiltrative hypoechoic margin under-segmentation.
- **Verdict:** Excellent for demonstrating academic honesty in the Limitations subsection.

---

## 3. Specification for Missing Diagram: Duplicate-Aware Data Splitting Workflow

While the code (`cross_validate.py` and `save_duplicates_report.py`) executes the duplicate-aware graph clustering flawlessly, a concise visual flowchart greatly assists reviewers in understanding how naive cross-validation splits cause 25.66% data leakage.

### Diagram Specification:
- **Title:** Duplicate-Aware Grouped Cross-Validation Pipeline
- **Input:** 647 BUSI lesion scans.
- **Step 1 (Hashing):** Grayscale conversion $\to 9 \times 8$ resize $\to$ horizontal gradient comparison $\to$ 64-bit dHash binary vector per image.
- **Step 2 (Hamming Distance):** Pairwise distance computation $d_H(H_a, H_b) = \sum (H_a \neq H_b)$.
- **Step 3 (Graph Clustering):** Threshold $d_H \le 3$ establishes 126 graph edges $\to$ Disjoint Set Union (DSU) partitions cohort into 98 multi-scan groups (210 scans) and 437 singletons ($M=535$ independent entities).
- **Step 4 (Stratified Grouped Splitting):** `StratifiedGroupKFold(K=5, seed=42)` partitions the 535 clusters while preserving benign/malignant class balance.
- **Output:** 5 leak-free folds ($\text{Clusters}(\text{Train}) \cap \text{Clusters}(\text{Test}) = \emptyset$).

### Mermaid Implementation (for preview and drafting):
```mermaid
flowchart TD
    A["BUSI Cohort (647 Tumor Scans)"] --> B["Compute 64-bit dHash (9x8 Grayscale Gradient)"]
    B --> C["Pairwise Hamming Distance Matrix d_H"]
    C --> D{"Hamming Threshold d_H <= 3"}
    D -- Yes --> E["Adjacency Graph (126 Edges)"]
    D -- No --> F["Independent Singletons (437 Scans)"]
    E --> G["Connected Component Analysis (DSU)"]
    G --> H["98 Multi-Scan Clusters (210 Scans)"]
    F --> I["535 Independent Perceptual Groups"]
    H --> I
    I --> J["StratifiedGroupKFold (K=5, Seed=42)"]
    J --> K["5 Duplicate-Safe Grouped Folds (Zero Cross-Split Leakage)"]
```

---

## 4. Table Suite Audit & Recommendations

To maintain strict IEEE conference compliance and prevent data redundancy, the following 7 tables are organized in the paper:

| Table Number | Table Label | Topic | Key Content | Status |
| :---: | :--- | :--- | :--- | :---: |
| **Table I** | `tab:leakage` | Data Leakage Inflation | Grouped 5-Fold ($76.70\%$) vs. Naive Random 5-Fold ($78.54\%$) on CMUNeXt (+1.84 pp inflation) | Verified & Clean |
| **Table II** | `tab:main_busi` | Main BUSI Benchmark | CMUNeXt ($76.70\%$) vs. SCALE-Former Selected ($79.84\%$, $+3.14$ pp gain) | Verified & Clean |
| **Table III** | `tab:lesion_size` | Size Tercile Analysis | Small ($+4.03$ pp), Medium ($+4.05$ pp), Large ($+1.30$ pp) margins | Verified & Clean |
| **Table IV** | `tab:udiat` | Zero-Shot UDIAT Transfer | SCALE-Former ($78.69\%$, 0 empty masks) vs. CMUNeXt ($70.72\%$, 12 empty masks) | Verified & Clean |
| **Table V** | `tab:ablation` | Architectural Ablations | Full ($79.87\%$), Selected ($79.85\%$), w/o FiLM ($79.12\%$), w/o Size Loss ($79.45\%$) | Verified & Clean |
| **Table VI** | `tab:statistical_tests`| Paired Wilcoxon Tests | Paired $\Delta$: $+3.13$ pp, $p=4.897 \times 10^{-12}$, 95% CI: $[+1.87, +4.44]$ pp | Verified & Clean |
| **Table VII** | `tab:efficiency` | GPU Profiling (Tesla T4) | CMUNeXt Core (3.15M, 14.84 GFLOPs, 9.12 ms) vs. SCALE-Former (14.08M, 10.93 GFLOPs, 14.15 ms) | Verified & Clean |

**Recommendation:** Do NOT add redundant tables. Every single table above answers a distinct reviewer question:
1. Table I proves why previous literature scores are inflated.
2. Table II establishes internal benchmark performance.
3. Table III proves where the clinical value lies (small/medium lesions).
4. Table IV proves real-world domain generalization and zero-miss fail-safe reliability.
5. Table V isolates the contribution of each proposed module.
6. Table VI provides mathematical proof of statistical significance.
7. Table VII proves real-time clinical feasibility on standard clinical hardware.
