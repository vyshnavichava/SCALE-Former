# Item 1: Main BUSI Benchmark Table (Grouped 5-Fold Cross-Validation, Pooled N=647)

*Evaluation Protocol:* Duplicate-safe grouped 5-fold cross-validation on BUSI (647 benign + malignant scans, 535 dHash clusters, distance $\le 3$, seed 42). Metrics are pooled across all $N=647$ out-of-fold predictions. Fold-mean and standard deviation are calculated across the 5 validation folds ($ddof=1$). All models evaluated at $256 \times 256$ resolution.

| Model Architecture | Pooled Dice (%) | Fold-Mean Dice (%) +/- SD | Pooled IoU (%) | Precision (%) | Recall (%) | Accuracy (%) | Logged HD95 (px)* | Fold 0 HD95 (px) | Empty Masks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SCALE-Former (Selected: Fixed SATPA 1/3, 1/3, 1/3) | **79.85** | 79.84 +/- 1.04 | 71.42 | 80.97 | 81.80 | 96.03 | 196.16 | 18.51 | 0 |
| SCALE-Former (Full) | **79.87** | 79.85 +/- 0.88 | 71.13 | 81.93 | 81.99 | 96.08 | 24.83 | 24.58 | 0 |
| PVTv2-Plain Base (Control) | **80.62** | 80.60 +/- 0.71 | 72.11 | 82.36 | 83.54 | 96.13 | 22.97 | 22.57 | 0 |
| Official CMUNeXt | **76.72** | 76.70 +/- 1.92 | 67.74 | 78.86 | 79.86 | 95.64 | 31.39 | 32.54 | 3 |

\* **Scientific Note on HD95:**
- For **SCALE-Former (Full)**, **PVTv2-Plain Base**, and **Official CMUNeXt**, HD95 was evaluated using coordinate-based directed Hausdorff distance (`scipy.spatial.distance.directed_hausdorff`), giving verified pooled averages of 24.83 px, 22.97 px, and 31.39 px respectively (and Fold 0 values of 24.58 px, 22.57 px, and 32.54 px).
- For **SCALE-Former (Selected)**, Fold 0 used coordinate-based directed Hausdorff distance, achieving **18.51 px**. In Folds 1-4, `scale_former_s1_s4_runner.ipynb` implemented an experimental distance-transform HD95 routine `distance_transform_edt(~gt_border)`. Because `gt_border` was formatted as `uint8`, the bitwise NOT operator `~` inverted bits to 254/255 (non-zero truthy values), causing the distance transform to measure distance to the image canvas boundary (~240 px), inflating the raw arithmetic mean across all 5 folds to 196.16 px. In accordance with non-negotiable scientific honesty rules, both the raw logged pooled mean (196.16 px) and the verified coordinate Fold 0 HD95 (18.51 px) are explicitly reported and annotated.
- **Control Baseline:** PVTv2-Plain Base (Control) matches or slightly outperforms SCALE-Former across overall BUSI metrics (80.62% vs 79.85% Dice), demonstrating that the strong PVTv2 backbone accounts for the primary performance.
