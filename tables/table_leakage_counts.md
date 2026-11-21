# Data Leakage Audit: Near-Duplicate Contamination in Naive Random Stratified 5-Fold Splits

| Fold            | Split Type            |   Test Size |   Leaked Test Scans |   Leakage Percentage (%) |
|:----------------|:----------------------|------------:|--------------------:|-------------------------:|
| 0               | Naive StratifiedKFold |         130 |                  33 |                    25.38 |
| 1               | Naive StratifiedKFold |         130 |                  30 |                    23.08 |
| 2               | Naive StratifiedKFold |         129 |                  35 |                    27.13 |
| 3               | Naive StratifiedKFold |         129 |                  30 |                    23.26 |
| 4               | Naive StratifiedKFold |         129 |                  38 |                    29.46 |
| Total / Overall | Naive StratifiedKFold |         647 |                 166 |                    25.66 |

*Methodology:* Near-duplicate scans defined by perceptual difference hash (dHash) Hamming distance <= 3. Evaluated across 647 BUSI benign and malignant ultrasound scans under standard 5-fold StratifiedKFold (random_state=42).
