# Pooled 5-Fold Cross-Validation Performance Stratified by Lesion Size Terciles (N=647 Scans)

| Model                      | Subset            |   N |   Dice (%) | Cluster-Boot 95% CI   |   IoU (%) |   Prec (%) |   Rec (%) |   Acc (%) |
|:---------------------------|:------------------|----:|-----------:|:----------------------|----------:|-----------:|----------:|----------:|
| SCALE-Former (Selected)    | Overall (All 647) | 647 |      79.85 | [77.64%, 81.98%]      |     71.42 |      80.97 |     81.8  |     96.03 |
| SCALE-Former (Selected)    | Tercile: Small    | 216 |      83.51 | [80.14%, 86.45%]      |     75.64 |      81.94 |     87.38 |     99.12 |
| SCALE-Former (Selected)    | Tercile: Medium   | 215 |      78.01 | [73.91%, 81.84%]      |     69.59 |      78.33 |     80.98 |     96.57 |
| SCALE-Former (Selected)    | Tercile: Large    | 216 |      78.01 | [74.21%, 81.44%]      |     69.01 |      82.6  |     77.04 |     92.42 |
| SCALE-Former (Full)        | Overall (All 647) | 647 |      79.87 | [77.77%, 81.89%]      |     71.13 |      81.93 |     81.99 |     96.08 |
| SCALE-Former (Full)        | Tercile: Small    | 216 |      82.92 | [79.76%, 85.82%]      |     74.62 |      81.11 |     88.31 |     98.98 |
| SCALE-Former (Full)        | Tercile: Medium   | 215 |      78.21 | [74.33%, 81.77%]      |     69.63 |      79.4  |     81.07 |     96.5  |
| SCALE-Former (Full)        | Tercile: Large    | 216 |      78.48 | [74.88%, 81.68%]      |     69.13 |      85.29 |     76.59 |     92.78 |
| PVTv2-Plain Base (Control) | Overall (All 647) | 647 |      80.62 | [78.64%, 82.58%]      |     72.11 |      82.36 |     83.54 |     96.13 |
| PVTv2-Plain Base (Control) | Tercile: Small    | 216 |      83.52 | [80.39%, 86.43%]      |     75.78 |      82.72 |     88.54 |     98.88 |
| PVTv2-Plain Base (Control) | Tercile: Medium   | 215 |      77.21 | [73.07%, 81.15%]      |     68.67 |      78.04 |     81.43 |     96.39 |
| PVTv2-Plain Base (Control) | Tercile: Large    | 216 |      81.1  | [77.93%, 83.86%]      |     71.87 |      86.29 |     80.66 |     93.11 |
| Official CMUNeXt           | Overall (All 647) | 647 |      76.72 | [74.33%, 79.05%]      |     67.74 |      78.86 |     79.86 |     95.64 |
| Official CMUNeXt           | Tercile: Small    | 216 |      79.48 | [75.62%, 83.00%]      |     71.19 |      77.44 |     87.72 |     98.64 |
| Official CMUNeXt           | Tercile: Medium   | 215 |      73.96 | [69.24%, 78.26%]      |     64.98 |      75.48 |     76.73 |     96.28 |
| Official CMUNeXt           | Tercile: Large    | 216 |      76.71 | [72.93%, 80.04%]      |     67.03 |      83.64 |     75.13 |     92.01 |

*Statistics:* Cluster bootstrap with B=10,000 resamples grouped by near-duplicate lesion clusters.
