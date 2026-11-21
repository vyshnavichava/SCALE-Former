# Table 5: Multi-Seed Robustness Evaluation (Held-Out Test Set, Fold 0, Seeds 0, 1, 2, N=135)

| Model                                         |   Seed 0 (%) | Seed 1 (%)   | Seed 2 (%)   |   Mean Dice (%) | Dice Std (sample, ddof=1)   | Dice Std (pop, ddof=0)   |   Mean IoU (%) | IoU Std (sample, ddof=1)   |
|:----------------------------------------------|-------------:|:-------------|:-------------|----------------:|:----------------------------|:-------------------------|---------------:|:---------------------------|
| SCALE-Former (Full)                           |        80.64 | 80.09        | 80.17        |           80.3  | 0.29                        | 0.24                     |          71.15 | 0.08                       |
| SCALE-Former (Selected) (1/3 seeds completed) |        81.34 | N/A          | N/A          |           81.34 | N/A                         | N/A                      |          72.42 | N/A                        |
| Official CMUNeXt                              |        78.39 | 79.78        | 78.08        |           78.75 | 0.9                         | 0.74                     |          69.6  | 1.16                       |
| PVTv2-Plain Base (Control)                    |        81.32 | 81.43        | 81.94        |           81.56 | 0.33                        | 0.27                     |          72.62 | 0.48                       |