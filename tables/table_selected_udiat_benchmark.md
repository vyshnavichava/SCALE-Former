# Task S3: External Zero-Shot Generalization Benchmark on UDIAT Dataset B (N=163 Scans)

| Model                                        |   N | Dice (%)       | IoU (%)        | HD95 Mean (px)   | Recall (%)     | Accuracy (%)   | Empty Preds   |
|:---------------------------------------------|----:|:---------------|:---------------|:-----------------|:---------------|:---------------|:--------------|
| SCALE-Former (Selected, 5-Fold Mean)         | 163 | 78.69 +/- 1.60 | 70.00 +/- 1.92 | 23.74 +/- 2.80   | 90.79 +/- 0.69 | 97.66 +/- 0.29 | 0 total       |
| SCALE-Former (Selected: ablation_S) (Fold 0) | 163 | 79.91          | 71.11          | 21.70            | 89.88          | 97.90          | 0             |
| PVTv2-Plain Base (Control) (Fold 0)          | 163 | 80.19          | 72.05          | 20.61            | 88.87          | 98.32          | 1             |
| SCALE-Former (Full) (Fold 0)                 | 163 | 76.11          | 66.90          | 30.34            | 92.08          | 97.50          | 0             |
| Official CMUNeXt (Fold 0)                    | 163 | 70.07          | 61.07          | 31.44            | 87.61          | 96.17          | 1             |
| PBE-UNet (arXiv 2026) (Fold 0)               | 163 | 60.04          | 52.19          | 28.81            | 63.65          | 97.21          | 16            |

*Evaluation Protocol:* All models evaluated zero-shot on 163 independent clinical scans without fine-tuning or threshold adaptation. SCALE-Former (Selected) is evaluated across all 5 independent fold checkpoints (reporting 5-fold Mean +/- SD and total empty predictions across all 5 evaluations).
