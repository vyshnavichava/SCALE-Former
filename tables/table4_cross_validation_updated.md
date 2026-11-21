# Task S2: Complete 5-Fold Cross-Validation Benchmark on Duplicate-Safe Grouped BUSI

| Model Architecture                                 | Mean CV Dice (%)   | Mean CV IoU (%)   | Fold 0   | Fold 1   | Fold 2   | Fold 3   | Fold 4   |
|:---------------------------------------------------|:-------------------|:------------------|:---------|:---------|:---------|:---------|:---------|
| SCALE-Former (Selected: Fixed SATPA 1/3, 1/3, 1/3) | 79.84 +/- 1.04%    | 71.41 +/- 0.89%   | 81.34%   | 79.33%   | 79.19%   | 80.46%   | 78.86%   |
| SCALE-Former (Full)                                | 79.85 +/- 0.88%    | 71.12 +/- 0.84%   | 80.64%   | 80.43%   | 80.22%   | 78.49%   | 79.47%   |
| PVTv2-Plain Base (Control)                         | 80.60 +/- 0.71%    | 72.10 +/- 0.47%   | 81.32%   | 80.20%   | 81.36%   | 80.37%   | 79.77%   |
| Official CMUNeXt                                   | 76.70 +/- 1.92%    | 67.72 +/- 2.08%   | 78.39%   | 74.00%   | 78.53%   | 76.92%   | 75.64%   |

*Evaluation Details:* Duplicate-safe StratifiedGroupKFold (seed 42), 100 epochs, AdamW, cosine annealing, seed 0.
