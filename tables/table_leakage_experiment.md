# Task S1: Empirical Data Leakage Impact (Naive Random StratifiedKFold vs. Duplicate-Safe Grouped)

| Model                      | Grouped 5-Fold Dice (%)   | Naive 5-Fold Dice (%)   | Dice Inflation Gap (Naive - Grouped)   | Bootstrap 95% CI   | Fold Gaps (f0 to f4)                   |
|:---------------------------|:--------------------------|:------------------------|:---------------------------------------|:-------------------|:---------------------------------------|
| PVTv2-Plain Base (Control) | 80.60 +/- 0.71%           | 81.56 +/- 2.66%         | +0.96%                                 | [-0.15%, +2.03%]   | +2.47%, +1.64%, -3.37%, +3.94%, +0.09% |
| Official CMUNeXt           | 76.70 +/- 1.92%           | 78.54 +/- 2.45%         | +1.84%                                 | [+0.76%, +2.94%]   | +3.22%, +5.27%, -3.25%, +2.64%, +1.34% |

*Evaluation Details:* Trained with identical optimizer budget (100 epochs, AdamW, cosine annealing, batch 8, seed 0). Naive split uses standard StratifiedKFold (seed 42); Grouped split enforces dHash <= 3 patient lesion clustering.
