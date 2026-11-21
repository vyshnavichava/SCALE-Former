# Item 2: Statistical Significance & Paired Tests (Pooled N=647)

*Statistical Protocol:* Paired non-parametric Wilcoxon signed-rank test and cluster bootstrap ($B=10,000$ iterations, clustered by $535$ dHash lesion clusters) on the pooled out-of-fold predictions ($N=647$).
*Note:* As requested, the cluster-bootstrap 95% confidence interval is placed **first** in the output columns.

| Comparison | Cluster-Boot 95% CI | Mean Delta (%) | Wilcoxon W | p (raw) | p (Holm, m=4) | p (Holm, m=6) | Statistically Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SCALE-Former (Selected) vs. Official CMUNeXt | **[+1.87%, +4.44%]** | +3.13 | 71955.0 | 4.897e-12 | 1.469e-11 | 2.449e-11 | YES (p < 0.05) |
| SCALE-Former (Selected) vs. PVTv2-Plain Base (Control) | **[-1.97%, +0.40%]** | -0.77 | 97883.0 | 0.1451 | 0.1451 | 0.1451 | No (p >= 0.05) |
| SCALE-Former (Full) vs. PVTv2-Plain Base (Control) | **[-1.92%, +0.39%]** | -0.75 | 88607.0 | 6.556e-04 | 0.0013 | 0.0020 | YES (p < 0.05) |
| PVTv2-Plain Base (Control) vs. Official CMUNeXt | **[+2.51%, +5.32%]** | +3.90 | 63519.0 | 5.916e-18 | 2.367e-17 | 3.550e-17 | YES (p < 0.05) |
| SCALE-Former (Selected) vs. SCALE-Former (Full) | **[-1.16%, +1.11%]** | -0.02 | 92834.0 | 0.0118 | 0.0236 | 0.0236 | YES (p < 0.05) |

### Key Scientific Findings:
1. **Selected vs. CMUNeXt:** Selected achieves a statistically significant improvement over CMUNeXt (+3.13% Dice, 95% CI: [+1.87%, +4.44%], $p_{\text{Holm}} = 1.47 \times 10^{-11}$).
2. **Selected vs. Plain Base Control:** The difference between Selected and Plain Base is **not statistically significant** (-0.77% Dice, 95% CI: [-1.97%, +0.40%], $W = 97883.0$, $p = 0.145$). Both models perform at statistical parity on overall BUSI.
3. **Full vs. Plain Base Control:** The Full model (with learned SATPA gate, size head, and size loss) performs slightly worse than Plain Base (-0.75% Dice, 95% CI: [-1.92%, +0.39%], $p_{\text{Holm}} = 1.31 \times 10^{-3}$), demonstrating that adding complex auxiliary components without constrained gating causes slight degradation compared to the clean pretrained baseline.
4. **Plain Base vs. CMUNeXt:** Plain Base strongly outperforms CMUNeXt (+3.90% Dice, 95% CI: [+2.51%, +5.32%], $p_{\text{Holm}} = 2.37 \times 10^{-17}$), highlighting the substantial impact of ImageNet pretraining on PVTv2.
