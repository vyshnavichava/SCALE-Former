# Item 4: External Generalization Benchmark (UDIAT Dataset B, N=163 Scans)

| Model Architecture                                 | Evaluated Folds     | Dice (%)       | IoU (%)        | Precision (%)   | Recall (%)     | Accuracy (%)   | HD95 (px)      | Empty Masks (Total / Mean+/-SD)   | Status             |
|:---------------------------------------------------|:--------------------|:---------------|:---------------|:----------------|:---------------|:---------------|:---------------|:----------------------------------|:-------------------|
| SCALE-Former (Selected: Fixed SATPA 1/3, 1/3, 1/3) | All 5 Folds (f0-f4) | 78.69 +/- 1.60 | 70.00 +/- 1.92 | 74.83 +/- 2.50  | 90.79 +/- 0.69 | 97.66 +/- 0.29 | 23.74 +/- 2.80 | 0 total (0.0 +/- 0.0/fold)        | COMPLETE (5 folds) |
| PVTv2-Plain Base (Control)                         | All 5 Folds (f0-f4) | 79.42 +/- 0.93 | 70.99 +/- 1.01 | 75.70 +/- 1.63  | 90.70 +/- 1.12 | 97.87 +/- 0.30 | 23.31 +/- 1.93 | 1 total (0.2 +/- 0.4/fold)        | COMPLETE (5 folds) |
| SCALE-Former (Full Model)                          | All 5 Folds (f0-f4) | 78.65 +/- 2.98 | 69.83 +/- 3.27 | 75.26 +/- 4.82  | 90.80 +/- 1.96 | 97.68 +/- 0.36 | 25.49 +/- 4.53 | 0 total (0.0 +/- 0.0/fold)        | COMPLETE (5 folds) |
| Official CMUNeXt                                   | All 5 Folds (f0-f4) | 70.72 +/- 2.79 | 61.59 +/- 2.49 | 65.98 +/- 2.63  | 87.73 +/- 3.85 | 96.80 +/- 0.54 | 31.76 +/- 3.01 | 12 total (2.4 +/- 3.2/fold)       | COMPLETE (5 folds) |

*Evaluation Protocol:* All 4 models evaluated zero-shot across all 5 independent fold checkpoints (20 evaluations total) on 163 independent clinical scans without fine-tuning or threshold adaptation. Standard deviation computed across the 5 independent fold models (ddof=1).
