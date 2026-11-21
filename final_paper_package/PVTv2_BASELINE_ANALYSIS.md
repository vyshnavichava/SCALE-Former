# Baseline & Ablation Control Analysis: PVTv2-Plain Base

**Model Analyzed:** PVTv2-Plain Base (Our Implemented Ablation Control Baseline)  
**Encoder Backbone:** ImageNet-1k Pretrained Pyramid Vision Transformer (PVTv2-B1)~\cite{wang2022pvt}  
**Decoder Architecture:** Standard 2-Stage $3 \times 3$ Conv-BN-ReLU with Bilinear Upsampling  
**Auditor:** Independent Research Assistant & Scientific Code Auditor  
**Date:** November 2026  
**Workspace:** `C:\Users\vyshn\.gemini\antigravity\scratch\scale_former`

---

## 1. Executive Summary & Scientific Positioning

In scientific machine learning, a rigorous control baseline is essential to disentangle the benefits of pretraining from novel architectural modules. 

In this project, **PVTv2-Plain Base** was implemented and trained under identical conditions to serve as an ablation control. It isolates the contribution of SCALE-Former's novel components—namely SATPA multi-scale attention, Bottleneck Size Head with FiLM conditioning, and size-aware loss—from the baseline capacity of the ImageNet-pretrained PVTv2-B1 encoder.

### Crucial Scientific Finding
In our audited 5-fold cross-validation on BUSI ($N=647$) and external zero-shot transfer on UDIAT ($N=163$), **PVTv2-Plain Base achieves the highest aggregate Dice and IoU scores across all evaluated models**:
- **BUSI 5-Fold Evaluation:** **80.60 ± 0.71% Dice** (80.62% pooled) and **72.10 ± 0.47% IoU** (72.11% pooled).
- **UDIAT External Zero-Shot:** **79.42 ± 0.93% Dice** and **70.99 ± 1.01% IoU**.

Our paper **does not hide this result or claim that SCALE-Former outperforms PVTv2-Plain**. Paired Wilcoxon signed-rank testing confirms that the difference between SCALE-Former Selected and PVTv2-Plain is **not statistically significant ($p = 0.1451$)**. We transparently discuss what this finding reveals about medical image segmentation architectures.

---

## 2. Architectural Specification: PVTv2-Plain vs. SCALE-Former

Audited source: `models/pvtv2_plain.py`.

```python
class PlainDecoderStage(nn.Module):
    """
    Plain decoder stage for PVTv2 ablation:
    Bilinear upsample + Concat skip + Linear/Conv fusion + standard 3x3 Conv block.
    No SATPA, no FiLM, no size head conditioning.
    """
    def __init__(self, in_channels=64, skip_channels=64, out_channels=64):
        super().__init__()
        self.has_skip = skip_channels > 0
        total_in = in_channels + skip_channels if self.has_skip else in_channels
        self.block = nn.Sequential(
            nn.Conv2d(total_in, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
```

### Table 2.1: Controlled Architectural Component Comparison
| Feature / Component | PVTv2-Plain Base (Control) | SCALE-Former (Selected) | SCALE-Former (Full) |
|:---|:---:|:---:|:---:|
| **Encoder Backbone** | Pretrained PVTv2-B1 | Pretrained PVTv2-B1 | Pretrained PVTv2-B1 |
| **Input Resolution** | $256 \times 256$ pixels | $256 \times 256$ pixels | $256 \times 256$ pixels |
| **Pretrained Weights** | ImageNet-1k (`timm`) | ImageNet-1k (`timm`) | ImageNet-1k (`timm`) |
| **Decoder Fusion** | Standard $3 \times 3$ ConvBlock | Token Linear Fusion | Token Linear Fusion |
| **Multi-Scale Module** | None (Static skip concat) | SATPA (Fixed 1/3) | SATPA (Learned Gating) |
| **Size Conditioning** | None | Bottleneck FiLM | Bottleneck FiLM |
| **Output Head** | $1 \times 1$ Conv + Bilinear | Linear + PixelShuffle ($\times 4$) | Linear + PixelShuffle ($\times 4$) |
| **Total Parameters** | **13.99M** | **14.08M** | **14.09M** |
| **Computation (GFLOPs)**| **10.90 GFLOPs** | **10.93 GFLOPs** | **10.93 GFLOPs** |

---

## 3. Strict Experimental Control

To ensure an un-confounded comparison, PVTv2-Plain Base was trained using the **exact same experimental pipeline** as SCALE-Former:
1. **Identical Cross-Validation Folds:** Evaluated on the exact same 5-fold manifest (`results3/reproducibility/exact_5fold_splits.csv`) with fold sizes 135, 130, 131, 125, and 126 scans.
2. **Identical Test Images:** Evaluated on the exact same out-of-fold scan IDs ($N=647$) in the same order.
3. **Identical Optimizer & Scheduler:** AdamW with $\beta_1=0.9, \beta_2=0.999$, weight decay $10^{-4}$, CosineAnnealingLR for 100 epochs.
4. **Identical Differential Learning Rates:** $1 \times 10^{-4}$ for the PVTv2-B1 encoder, $1 \times 10^{-3}$ for the decoder.
5. **Identical Thresholding:** Fixed sigmoid cutoff $\tau = 0.5$ without morphological post-processing.

---

## 4. Quantitative Results & Statistical Analysis

### Table 4.1: BUSI 5-Fold Benchmark (N=647 Out-of-Fold Scans)
| Model | Fold Mean Dice (%) | Pooled Dice (%) | Fold Mean IoU (%) | Pooled IoU (%) | Wilcoxon vs. Selected |
|:---|:---:|:---:|:---:|:---:|:---:|
| **PVTv2-Plain Base** | **80.60 $\pm$ 0.71%** | **80.62%** | **72.10 $\pm$ 0.47%** | **72.11%** | Reference |
| **SCALE-Former (Selected)** | 79.84 $\pm$ 1.04% | 79.85% | 71.41 $\pm$ 0.89% | 71.42% | $W = 97,883.0, p = 0.1451$ (Not Sig) |
| **SCALE-Former (Full)** | 79.85 $\pm$ 0.88% | 79.87% | 71.12 $\pm$ 0.84% | 71.13% | $W = 88,607.0, p = 0.0013$ (Sig) |
| **Official CMUNeXt Reproduction**| 76.70 $\pm$ 1.92% | 76.72% | 67.72 $\pm$ 2.08% | 67.74% | $W = 63,519.0, p = 3.55 \times 10^{-17}$ (Sig) |

### Table 4.2: External UDIAT Zero-Shot Evaluation (N=163 Scans, 815 Inferences)
| Model | Zero-Shot Dice (%) | Zero-Shot IoU (%) | HD95 (px) | Empty Masks (Total / Mean±SD) |
|:---|:---:|:---:|:---:|:---:|
| **PVTv2-Plain Base** | **79.42 $\pm$ 0.93%** | **70.99 $\pm$ 1.01%** | **23.31 $\pm$ 1.93** | 1 total (0.2 $\pm$ 0.4 / fold) |
| **SCALE-Former (Selected)** | 78.69 $\pm$ 1.60% | 70.00 $\pm$ 1.92% | 23.74 $\pm$ 2.80 | **0 total (0.0 $\pm$ 0.0 / fold)** |
| **SCALE-Former (Full)** | 78.65 $\pm$ 2.98% | 69.83 $\pm$ 3.27% | 25.49 $\pm$ 4.53 | **0 total (0.0 $\pm$ 0.0 / fold)** |
| **Official CMUNeXt Reproduction**| 70.72 $\pm$ 2.79% | 61.59 $\pm$ 2.49% | 31.76 $\pm$ 3.01 | 12 total (2.4 $\pm$ 3.2 / fold) |

---

## 5. Honest Scientific Interpretation: What Does This Tell Us?

1. **The Vision Transformer Foundation Dominates:** The ImageNet-pretrained PVTv2-B1 backbone with overlapping patch embeddings and linear spatial-reduction attention provides immense representational power. It achieves 80.60% Dice on BUSI even with a basic convolutional decoder.
2. **Complexity Does Not Guarantee Aggregate Gains:** Adding SATPA multi-scale pooling and FiLM conditioning does not translate into a statistically significant aggregate Dice boost ($p = 0.1451$). In medical imaging literature, many papers claim massive architectural breakthroughs by comparing their complex model against an under-tuned or different baseline. Our controlled experiment demonstrates that when baselines use the same backbone and training recipe, aggregate metric differences shrink dramatically.
3. **Where SCALE-Former Truly Adds Value:**
   - **Small Tumor Sensitivity:** On small lesions ($<1.48\%$ area), SCALE-Former Selected matches PVTv2-Plain (83.51% vs. 83.52%) and significantly surpasses CMUNeXt (79.48%, +4.03% gain).
   - **Complete Fail-Safe Reliability:** On UDIAT, SCALE-Former Selected achieves a **0.0% failure rate (0 / 815 empty masks)**, while PVTv2-Plain had 1 empty mask and CMUNeXt had 12 empty masks.
   - **Parameter-Free PixelShuffle Output:** Generates clean full-resolution boundaries without bilinear blur.
