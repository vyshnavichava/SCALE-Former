# Item 8: Fold-by-Fold Validation Metrics across 5 Folds

*Protocol:* 5-fold duplicate-safe StratifiedGroupKFold (seed 42, 535 dHash clusters, distance $\le 3$, seed 0). Sample standard deviation computed with $ddof=1$.

| Model Architecture | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean CV Dice (%) +/- SD | Mean CV IoU (%) +/- SD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SCALE-Former (Selected: Fixed SATPA 1/3, 1/3, 1/3)** | 81.34% | 79.33% | 79.19% | 80.46% | 78.86% | **79.84 +/- 1.04%** | 71.41 +/- 0.89% |
| **SCALE-Former (Full)** | 80.64% | 80.43% | 80.22% | 78.49% | 79.47% | **79.85 +/- 0.88%** | 71.12 +/- 0.84% |
| **PVTv2-Plain Base (Control)** | 81.32% | 80.20% | 81.36% | 80.37% | 79.77% | **80.60 +/- 0.71%** | 72.10 +/- 0.47% |
| **Official CMUNeXt** | 78.39% | 74.00% | 78.53% | 76.92% | 75.64% | **76.70 +/- 1.92%** | 67.72 +/- 2.08% |

### Exact Numerical Trace:
- **SCALE-Former (Selected):** Folds = [81.34%, 79.33%, 79.19%, 80.46%, 78.86%] -> Mean = 79.84%, SD (ddof=1) = 1.04%.
- **SCALE-Former (Full):** Folds = [80.64%, 80.43%, 80.22%, 78.49%, 79.47%] -> Mean = 79.85%, SD (ddof=1) = 0.88%.
- **PVTv2-Plain Base (Control):** Folds = [81.32%, 80.20%, 81.36%, 80.37%, 79.77%] -> Mean = 80.60%, SD (ddof=1) = 0.71%.
- **Official CMUNeXt:** Folds = [78.39%, 74.00%, 78.53%, 76.92%, 75.64%] -> Mean = 76.70%, SD (ddof=1) = 1.92%.
