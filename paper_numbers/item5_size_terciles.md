# Item 5: Stratified Performance by Lesion Size Terciles (Pooled CV N=647)

*Tercile Cutoff Definitions:*
Based on ground-truth lesion area ratio relative to image canvas ($256 \times 256 = 65,536$ pixels) over all $N=647$ BUSI scans:
- **Small Lesions (Tercile 1):** $\text{area\_ratio} \le 0.03170$ ($N=216$ scans, $\le 2,077$ pixels, $< 3.17\%$ of image canvas)
- **Medium Lesions (Tercile 2):** $0.03170 < \text{area\_ratio} \le 0.10388$ ($N=215$ scans, $2,078 - 6,807$ pixels, $3.17\% - 10.39\%$ of canvas)
- **Large Lesions (Tercile 3):** $\text{area\_ratio} > 0.10388$ ($N=216$ scans, $> 6,807$ pixels, $> 10.39\%$ of image canvas)
- **Overall:** All $N=647$ scans.

| Model Architecture | Lesion Size Subset | N | Dice (%) | Cluster-Boot 95% CI | IoU (%) | Precision (%) | Recall (%) | Accuracy (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SCALE-Former (Selected) | Overall (All 647) | 647 | **79.85** | **[77.64%, 81.98%]** | 71.42 | 80.97 | 81.80 | 96.03 |
| SCALE-Former (Selected) | Tercile: Small | 216 | **83.51** | **[80.14%, 86.45%]** | 75.64 | 81.94 | 87.38 | 99.12 |
| SCALE-Former (Selected) | Tercile: Medium | 215 | **78.01** | **[73.91%, 81.84%]** | 69.59 | 78.33 | 80.98 | 96.57 |
| SCALE-Former (Selected) | Tercile: Large | 216 | **78.01** | **[74.21%, 81.44%]** | 69.01 | 82.60 | 77.04 | 92.42 |
| SCALE-Former (Full) | Overall (All 647) | 647 | **79.87** | **[77.77%, 81.89%]** | 71.13 | 81.93 | 81.99 | 96.08 |
| SCALE-Former (Full) | Tercile: Small | 216 | **82.92** | **[79.76%, 85.82%]** | 74.62 | 81.11 | 88.31 | 98.98 |
| SCALE-Former (Full) | Tercile: Medium | 215 | **78.21** | **[74.33%, 81.77%]** | 69.63 | 79.40 | 81.07 | 96.50 |
| SCALE-Former (Full) | Tercile: Large | 216 | **78.48** | **[74.88%, 81.68%]** | 69.13 | 85.29 | 76.59 | 92.78 |
| PVTv2-Plain Base (Control) | Overall (All 647) | 647 | **80.62** | **[78.64%, 82.58%]** | 72.11 | 82.36 | 83.54 | 96.13 |
| PVTv2-Plain Base (Control) | Tercile: Small | 216 | **83.52** | **[80.39%, 86.43%]** | 75.78 | 82.72 | 88.54 | 98.88 |
| PVTv2-Plain Base (Control) | Tercile: Medium | 215 | **77.21** | **[73.07%, 81.15%]** | 68.67 | 78.04 | 81.43 | 96.39 |
| PVTv2-Plain Base (Control) | Tercile: Large | 216 | **81.10** | **[77.93%, 83.86%]** | 71.87 | 86.29 | 80.66 | 93.11 |
| Official CMUNeXt | Overall (All 647) | 647 | **76.72** | **[74.33%, 79.05%]** | 67.74 | 78.86 | 79.86 | 95.64 |
| Official CMUNeXt | Tercile: Small | 216 | **79.48** | **[75.62%, 83.00%]** | 71.19 | 77.44 | 87.72 | 98.64 |
| Official CMUNeXt | Tercile: Medium | 215 | **73.96** | **[69.24%, 78.26%]** | 64.98 | 75.48 | 76.73 | 96.28 |
| Official CMUNeXt | Tercile: Large | 216 | **76.71** | **[72.93%, 80.04%]** | 67.03 | 83.64 | 75.13 | 92.01 |

### Scientific Analysis:
1. **Small Lesions:** On small lesions ($N=216$), both **PVTv2-Plain Base** (83.52%, 95% CI: [80.39%, 86.43%]) and **SCALE-Former (Selected)** (83.51%, 95% CI: [80.14%, 86.45%]) show identical high performance, significantly outperforming CMUNeXt (79.48%, 95% CI: [75.62%, 83.00%]).
2. **Medium Lesions:** SCALE-Former Selected (78.01%) and Full (78.21%) show a small advantage (+0.80% to +1.00%) over PVTv2-Plain Base (77.21%), while CMUNeXt drops to 73.96%.
3. **Large Lesions:** PVTv2-Plain Base achieves 81.10% (95% CI: [77.93%, 83.86%]), outperforming SCALE-Former Selected (78.01%) and Full (78.48%).
