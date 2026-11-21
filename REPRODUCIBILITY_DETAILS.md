# SCALE-Former: Complete Reproducibility & Protocol Specification

This document provides complete, transparent instructions and exact parameters to replicate every experimental result reported in our IEEE conference manuscript:  
**"SCALE-Former: Size-Conditioned Adaptive Lesion Extraction Transformer for Breast Ultrasound Tumor Segmentation"**.

---

## 1. Hardware, Environment, and Software Dependencies

- **Compute Hardware:** Single NVIDIA Tesla T4 GPU (16 GB GDDR6 VRAM, PCIe), CUDA Version 12.1, Driver 535.104.05.
- **CPU Architecture:** x86_64, 4 vCPUs, 16 GB System RAM.
- **Operating System:** Linux / Windows 11 (Kaggle Cloud & Local Scratch Verified).
- **Python Version:** Python 3.10 / 3.11 / 3.13.
- **Deep Learning Framework:** PyTorch 2.1.2+cu121 (or newer), Torchvision 0.16.2+cu121.
- **Key Python Packages:**
  - `timm` >= 0.9.12 (for pretrained PVTv2-B1 backbone)
  - `numpy` >= 1.24.3
  - `scipy` >= 1.11.4 (for Wilcoxon signed-rank tests)
  - `pandas` >= 2.1.4
  - `scikit-learn` >= 1.3.2 (for StratifiedGroupKFold splitting)
  - `medpy` / `scipy.spatial` (for Hausdorff Distance HD95 calculation)
  - `thop` >= 0.1.1 (for FLOPs and parameter profiling)
  - `Pillow` >= 10.2.0

---

## 2. Dataset Preparation & Near-Duplicate Auditing

### 2.1 Benchmark Cohort Selection
- **Dataset 1: BUSI (Breast Ultrasound Images)**
  - Source: Al-Dhabyani et al. (2020), Data in Brief.
  - Raw archive contains 780 scans across normal (133), benign (437), and malignant (210) classes.
  - Following clinical ultrasound segmentation conventions, the 133 normal scans (which contain no tumor lesions) are excluded.
  - Total evaluated cohort: **647 lesion-containing scans** (437 benign, 210 malignant).
- **Dataset 2: UDIAT (Dataset B)**
  - Source: Yap et al. (2017), IEEE TBME.
  - Independent clinical center (UDIAT Diagnostic Centre, Sabadell, Spain).
  - Total cohort: **163 scans** (110 benign, 53 malignant).
  - Used strictly for **external zero-shot domain generalization** without fine-tuning or threshold calibration.

### 2.2 Perceptual Near-Duplicate Hashing (dHash)
1. Convert images to grayscale.
2. Resize to $9 \times 8$ pixels using bicubic interpolation.
3. Compute horizontal gradient: $D_{i,j} = I_{i, j+1} > I_{i, j}$, producing a 64-bit binary hash.
4. Compute pairwise Hamming distance $d_H(H_1, H_2) = \sum (H_1 \oplus H_2)$.
5. Set duplicate threshold $d_H \le 3$.
6. Build an undirected graph $G = (V, E)$ where vertices are the 647 BUSI scans and edges connect pairs with $d_H \le 3$.
   - **Audit finding:** Exactly **126 undirected graph edges** (`results/tables/duplicates_report.csv`).
   - Connected component analysis reveals **98 multi-scan clusters** encompassing **210 scans**, and **437 singletons**, totaling **535 independent semantic entities**.

### 2.3 Grouped 5-Fold Cross-Validation Manifest
- **Splitting Strategy:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- **Grouping Variable:** Cluster ID ($1 \dots 535$)
- **Stratification Variable:** Diagnostic pathology (benign vs. malignant)
- **Fold Sizes:**
  - Fold 0: 135 scans (92 benign, 43 malignant)
  - Fold 1: 130 scans (87 benign, 43 malignant)
  - Fold 2: 131 scans (89 benign, 42 malignant)
  - Fold 3: 125 scans (84 benign, 41 malignant)
  - Fold 4: 126 scans (85 benign, 41 malignant)
  - **Total:** Exactly 647 unique scans, each evaluated exactly once in out-of-fold testing.
  - Authoritative manifest: `results3/reproducibility/exact_5fold_splits.csv`.

---

## 3. Evaluated Model Architectures

### 3.1 SCALE-Former (Selected Configuration)
- **Encoder:** PVTv2-B1 pretrained on ImageNet-1k (`pvt_v2_b1`), feature dimensions [64, 128, 320, 512] at strides [4, 8, 16, 32].
- **Projection:** Linear layer + LayerNorm mapping each encoder stride to uniform $C = 64$.
- **Bottleneck Size Head:** Global Average Pooling on deepest tokens (stride 32, $8 \times 8 \times 64$) $\to$ Linear(64, 32) $\to$ GELU $\to$ Linear(32, 1) regressing $\hat{s} \in \mathbb{R}^{B \times 1}$.
- **Size Embedding:** Linear(1, 32) $\to$ GELU $\to$ Linear(32, 32) generating $e_s \in \mathbb{R}^{B \times 32}$.
- **FiLM Modulation:** Generator Linear(32, 128) initialized with zero weights and zero biases $\to \gamma, \beta \in \mathbb{R}^{B \times 64}$. Modulated feature: $F'_i = (1 + \gamma) \odot F_i + \beta$.
- **SATPA Multi-Scale Attention:** 4 attention heads.
  - Stage 0 (stride 32): Pooling ratios (1, 2, 4)
  - Stage 1 (stride 16): Pooling ratios (1, 2, 4)
  - Stage 2 (stride 8): Pooling ratios (2, 4, 8)
  - Stage 3 (stride 4): Pooling ratios (4, 8, 16)
  - **Gating Weights in Selected:** Fixed uniform weights $w = [1/3, 1/3, 1/3]$.
- **Decoder Output Head:** Convolution-free Linear(64, 16) $\to$ PixelShuffle($\times 4$) $\to (B, 1, 256, 256)$.
- **Deep Supervision:** Linear projections on stages 0, 1, 2 upsampled to full resolution.
- **Parameters:** 14.08M | **GFLOPs:** 10.93 (5.46 GMACs).

### 3.2 SCALE-Former (Full Model Variant)
- Identical to Selected, except:
  - SATPA gating uses dynamic image-level routing: Global Average Pooling $\to$ Linear(64, 32) $\to$ GELU $\to$ Linear(32, 3) $\to$ Softmax.
  - Training incorporates auxiliary size regression L1 loss ($\lambda = 0.1$) and sample-level size inverse reweighting.
- **Parameters:** 14.09M | **GFLOPs:** 10.93.

### 3.3 PVTv2-Plain Base (Ablation Control)
- Identical ImageNet-pretrained PVTv2-B1 encoder.
- Standard plain convolutional decoder: Bilinear upsampling $\to$ Channel Concatenation $\to$ two $3 \times 3$ Conv-BN-ReLU blocks.
- No SATPA, no Size Head, no FiLM conditioning, no PixelShuffle.
- **Parameters:** 13.99M | **GFLOPs:** 10.90 (5.45 GMACs).

### 3.4 Official CMUNeXt Reproduction
- Independent reproduction using the authors' official open-source repository (`github.com/FengheTan9/CMUNeXt`).
- Large-kernel depthwise inverted residual blocks ($7 \times 7$ convolutions) with skip-fusion modules.
- Core backbone parameters: 3.15M | Full runner pipeline: 5.52M | **GFLOPs:** 22.41 (11.20 GMACs).

---

## 4. Training Hyperparameters & Protocol

| Hyperparameter | Value | Notes |
|:---|:---|:---|
| **Input Resolution** | $256 \times 256$ pixels | 3 channels (RGB) |
| **Image Normalization** | Mean: `[0.485, 0.456, 0.406]`, Std: `[0.229, 0.224, 0.225]` | ImageNet standard |
| **Data Augmentation** | Random HFlip ($p=0.5$), Random VFlip ($p=0.5$), Rotation ($\pm 15^\circ$), ColorJitter (0.1, 0.1) | Standard medical augmentation |
| **Batch Size** | 8 | Fits comfortably in 16 GB GPU VRAM |
| **Total Epochs** | 100 | Full convergence reached by epoch 70–80 |
| **Optimizer** | AdamW | $\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$, weight decay = $10^{-4}$ |
| **Encoder Learning Rate** | $1 \times 10^{-4}$ | Slower rate to preserve pretrained features |
| **Decoder Learning Rate** | $1 \times 10^{-3}$ | Faster rate for randomly initialized modules |
| **LR Scheduler** | CosineAnnealingLR | $T_{\max} = 100$, $\eta_{\min} = 1 \times 10^{-6}$ |
| **Mixed Precision** | PyTorch AMP (autocast `float16`) | Enabled for memory efficiency |
| **Checkpoint Saving** | Highest validation Dice (`best_val_dice`) | Best checkpoint saved per fold |

---

## 5. Loss Formulation & Numerical Values

### 5.1 Segmentation Loss
$$\mathcal{L}_{\text{seg}} = \mathcal{L}_{\text{Dice}} + 0.5 \cdot \mathcal{L}_{\text{BCE}}$$

Where:
- Soft Dice Loss with smoothing $\epsilon = 10^{-6}$:
  $$\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum (p \cdot y) + \epsilon}{\sum p + \sum y + \epsilon}$$
- Binary Cross-Entropy Loss:
  $$\mathcal{L}_{\text{BCE}} = -\frac{1}{HW} \sum \left[ y \ln(\sigma(l)) + (1-y)\ln(1-\sigma(l)) \right]$$

### 5.2 Size-Aware Sample Reweighting (Full Variant)
- Lesion area ratio $r = \frac{\sum y}{HW}$, clipped to $[10^{-4}, 1.0]$.
- Raw sample weight $w_{\text{raw}} = \frac{1}{\sqrt{r}}$.
- Normalized to mini-batch mean: $\bar{w} = \frac{w_{\text{raw}}}{\mathbb{E}[w_{\text{raw}}] + 10^{-8}}$.
- Clamped: $w_{\text{sample}} = \text{clamp}(\bar{w}, 0.5, 3.0)$.
- Main loss: $\mathcal{L}_{\text{main}} = \frac{1}{B}\sum_{b=1}^B w_{\text{sample}}^{(b)} \mathcal{L}_{\text{seg}}^{(b)}$.

### 5.3 Deep Supervision & Size Loss
- Deep supervision weights: $\alpha_1 = 0.4, \alpha_2 = 0.3, \alpha_3 = 0.2$ for strides 32, 16, 8.
- Ground-truth log area target: $s^* = \ln\left(\max(r, 10^{-4})\right)$.
- Size L1 loss: $\mathcal{L}_{\text{size}} = |\hat{s} - s^*|$ with weight $\lambda_{\text{size}} = 0.1$.
- Total loss: $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{main}} + \mathcal{L}_{\text{DS}} + 0.1 \cdot \mathcal{L}_{\text{size}}$.

---

## 6. Evaluation Metrics & Statistical Testing

1. **Thresholding:** Fixed threshold $\tau = 0.5$ on sigmoid probabilities; no post-processing or morphological filtering.
2. **Per-Image Metrics:**
   - $\text{Dice} = \frac{2 \cdot \text{TP}}{2 \cdot \text{TP} + \text{FP} + \text{FN} + 10^{-8}}$
   - $\text{IoU} = \frac{\text{TP}}{\text{TP} + \text{FP} + \text{FN} + 10^{-8}}$
   - $\text{HD95}$: 95th percentile bidirectional Hausdorff distance in pixels (evaluated on non-empty prediction masks).
3. **Aggregation Methodology:**
   - **Fold Mean:** Unweighted arithmetic mean across the 5 fold test scores.
   - **Sample Standard Deviation:** Computed with $N-1$ degrees of freedom (`ddof=1`).
   - **Pooled Score:** Macro-average across all 647 out-of-fold evaluated test scans.
4. **Statistical Significance Testing:**
   - Two-sided paired Wilcoxon signed-rank test on matched scan-level predictions ($N=647$).
   - Multiplicity correction: Holm-Bonferroni step-down adjustment ($m=4$ primary comparisons, $m=6$ exhaustive).
   - Cluster Bootstrap: $B = 10,000$ resamples grouped by near-duplicate cluster to compute 95% Confidence Intervals.
