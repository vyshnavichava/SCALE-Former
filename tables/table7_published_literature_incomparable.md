# Table 7: Published Literature Results on BUSI (Incomparable Split Protocol)

> [!WARNING]
> **NOT DIRECTLY COMPARABLE TO OUR RUNS:**  
> The results below are transcribed directly from Table I of the PBE-UNet paper (arXiv:2604.13791, 2026). These experiments utilized naive non-grouped random cross-validation splits. As rigorously audited by Aumente-Maestro et al. (CMPB 2025), non-grouped splits on the BUSI dataset suffer from severe cross-split data leakage due to ~40% near-duplicate patient scans, artificially inflating reported Dice scores by +3.5% to +5.0% across all models (e.g. CMUNeXt reports 83.05% under random splits vs. 78.39% / 76.70% under leak-free duplicate-safe grouping).
>
> These numbers are provided solely for literature completeness and must **never** be mixed or directly contrasted with the strictly leak-free, grouped benchmark runs in Tables 1–6.

| Model | Venue / Source | Dice (%) | IoU (%) | HD95 (px) | Evaluation Split Protocol | Data Leakage Guard |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PBE-UNet** | arXiv:2604.13791 (2026) | 85.34 | 77.52 | 11.66 | Naive Random 5-Fold CV | None (Cross-split leakage present) |
| **MBE-UNet** | IEEE JBHI 2026; 30(1): 575–585 | 84.14 | 75.02 | 14.12 | Naive Random 5-Fold CV | None (Cross-split leakage present) |
| **CTO** | Med. Image Anal. 2025 / arXiv:2505.04652 | 83.79 | 75.96 | 13.51 | Naive Random 5-Fold CV | None (Cross-split leakage present) |
| **CMUNeXt** *(as reported in PBE-UNet)* | ISBI 2024 / cited in arXiv:2604.13791 | 83.05 | 74.91 | 14.34 | Naive Random 5-Fold CV | None (Cross-split leakage present) |
| *(Official CMUNeXt - Original Paper)* | ISBI 2024 (Tang et al.) | 79.86 | 71.56 | — | Naive Random Hold-Out Split | None (Cross-split leakage present) |
| **Official CMUNeXt (Our Run)** | Verified Kaggle Execution | **78.39** | **69.47** | **32.54** | **Duplicate-Safe Hold-Out (Fold 0)** | **Strict dHash $\le 3$ grouping** |
| **Official CMUNeXt (Our Run)** | Verified Kaggle Execution | **76.70 $\pm$ 1.71** | **67.72 $\pm$ 1.86** | **31.36** | **Duplicate-Safe 5-Fold CV** | **Strict dHash $\le 3$ grouping** |
| **SCALE-Former (Our Run)** | Verified Kaggle Execution | **80.64** | **71.18** | **24.58** | **Duplicate-Safe Hold-Out (Fold 0)** | **Strict dHash $\le 3$ grouping** |
| **SCALE-Former (Our Run)** | Verified Kaggle Execution | **79.85 $\pm$ 0.79** | **71.12 $\pm$ 0.75** | **24.86** | **Duplicate-Safe 5-Fold CV** | **Strict dHash $\le 3$ grouping** |
