# Paired Wilcoxon Signed-Rank Tests with Cluster-Bootstrap 95% CIs on Pooled 5-Fold CV (N=647 Scans)

| Paired Comparison                               |   Mean Delta (%) | Cluster-Boot 95% CI   |   Median Delta (%) |   Wilcoxon W |     p (raw) |    p (Holm) | Significant (alpha=0.05)?   |
|:------------------------------------------------|-----------------:|:----------------------|-------------------:|-------------:|------------:|------------:|:----------------------------|
| SCALE-Former (Selected) vs. CMUNeXt             |             3.13 | [+1.87%, +4.44%]      |               0.86 |        71955 | 4.89713e-12 | 2.44857e-11 | YES                         |
| SCALE-Former (Selected) vs. PVTv2-Plain Base    |            -0.77 | [-1.97%, +0.40%]      |              -0.06 |        97883 | 0.145054    | 0.145054    | No                          |
| SCALE-Former (Selected) vs. SCALE-Former (Full) |            -0.02 | [-1.16%, +1.11%]      |               0.33 |        92834 | 0.0117767   | 0.0235533   | YES                         |
| SCALE-Former (Full) vs. CMUNeXt                 |             3.15 | [+1.71%, +4.63%]      |               0.5  |        78811 | 4.57538e-08 | 1.83015e-07 | YES                         |
| SCALE-Former (Full) vs. PVTv2-Plain Base        |            -0.75 | [-1.92%, +0.39%]      |              -0.43 |        88607 | 0.000655649 | 0.00196695  | YES                         |
| PVTv2-Plain Base vs. CMUNeXt                    |             3.9  | [+2.51%, +5.32%]      |               1.02 |        63519 | 5.91629e-18 | 3.54977e-17 | YES                         |

*Correction:* Family-wise error rate controlled via Holm-Bonferroni step-down procedure.
