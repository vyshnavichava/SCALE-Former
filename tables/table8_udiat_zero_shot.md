# Table 8: External Zero-Shot Generalization on UDIAT Dataset B (N=163 Scans)

| Model                               |   N |   Dice (%) |   IoU (%) |   HD95 Mean (px) |   HD95 Median (px) |   Recall (%) |   Accuracy (%) |   Empty Preds |
|:------------------------------------|----:|-----------:|----------:|-----------------:|-------------------:|-------------:|---------------:|--------------:|
| SCALE-Former (Selected: ablation_S) | 163 |      79.91 |     71.11 |            21.7  |               7.85 |        89.88 |          97.9  |             0 |
| PVTv2-Plain Base (Control)          | 163 |      80.19 |     72.05 |            20.61 |               8.22 |        88.87 |          98.32 |             1 |
| SCALE-Former (Full)                 | 163 |      76.11 |     66.9  |            30.34 |              13.35 |        92.08 |          97.5  |             0 |
| Official CMUNeXt                    | 163 |      70.07 |     61.07 |            31.44 |              13    |        87.61 |          96.17 |             1 |
| PBE-UNet (arXiv 2026)               | 163 |      60.04 |     52.19 |            28.81 |              17.39 |        63.65 |          97.21 |            16 |

*Evaluation Protocol:* All models were trained exclusively on the BUSI dataset (Fold 0 hold-out training split) and evaluated directly on the independent UDIAT Dataset B (163 scans) without any fine-tuning, domain adaptation, or hyperparameter adjustment.
