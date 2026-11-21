# Project Understanding Report: SCALE-Former

**Project Title:** SCALE-Former: Size-Conditioned Adaptive Lesion Extraction Transformer for Breast Ultrasound Tumor Segmentation  
**Primary Investigators:** Deep Learning Medical Image Analysis Research Team  
**Audit Date:** November 2026  
**Auditor:** Independent Research Assistant & Scientific Code Auditor  
**Workspace:** `C:\Users\vyshn\.gemini\antigravity\scratch\scale_former`

---

## 1. Executive Summary & Core Research Thesis

Automated breast ultrasound (BUS) tumor segmentation is essential for computer-aided diagnosis and triage. However, accurate boundary delineation is impeded by severe lesion scale variability, high acoustic speckle noise, and lateral acoustic shadowing. Furthermore, published segmentation benchmarks on the popular Breast Ultrasound Images (BUSI) dataset suffer from a critical methodological flaw: **perceptual near-duplicate image redundancy from continuous cine sweeps**. Naive random or stratified cross-validation splits inadvertently leak visually near-identical scans across training and test partitions, inflating reported performance by up to +1.84% Dice and distorting architectural comparisons.

This project addresses these dual challenges through two foundational pillars:
1. **Benchmark Evaluation Integrity:** Establishing a rigorous Difference Hash (dHash) duplicate audit of the BUSI cohort, identifying 126 near-duplicate pairs (98 clusters, 210 scans) and formulating a strict duplicate-safe grouped 5-fold cross-validation protocol.
2. **Multi-Scale Architectural Representation:** Proposing **SCALE-Former**, a vision transformer architecture coupling an ImageNet-pretrained PVTv2-B1 backbone with Size-Adaptive Token Pooling Attention (SATPA), a Bottleneck Size Head with Feature-wise Linear Modulation (FiLM) conditioning, and an endogenous size-aware loss.

Crucially, this project **does not claim state-of-the-art dominance over its control baseline**. An audited control baseline, **PVTv2-Plain Base**, achieves the highest aggregate Dice (80.60 ± 0.71% vs. Selected's 79.84 ± 1.04%, paired Wilcoxon $p = 0.1451$). The true empirical value of SCALE-Former is **multi-scale robustness (especially on small lesions: 83.51% vs. CMUNeXt's 79.48%) and clinical zero-miss fail-safe reliability (0/815 empty masks on external UDIAT vs. 12 failures for CMUNeXt)**.

---

## 2. Complete Workspace Directory Structure & Asset Inventory

The audited project workspace is structured as follows:

```
scale_former/
├── configs/                     # Experiment YAML/JSON configuration files
├── data/                        # Dataset loaders, augmentations, and hashing
│   ├── dataset.py               # PyTorch Dataset implementation for BUSI & UDIAT
│   ├── augmentations.py         # Geometric and photometric data augmentations
│   ├── check_duplicates.py      # dHash generation and pairwise distance computation
│   └── split_cache.json         # Manifest cache for reproducibility
├── Dataset_BUSI_with_GT/        # Raw BUSI images and binary mask annotations (647 lesion scans)
├── Dataset_UDIAT/               # External zero-shot validation dataset (163 scans)
├── losses/                      # Loss function implementations
│   └── size_aware_loss.py       # Soft Dice, BCE, size-reweighting, deep supervision, L1 size loss
├── models/                      # Architectural definitions
│   ├── scale_former.py          # Primary SCALE-Former architecture (Selected & Full)
│   ├── pvtv2_plain.py           # Control baseline: PVTv2-B1 with plain convolutional decoder
│   ├── satpa.py                 # Size-Adaptive Token Pooling Attention module
│   ├── film.py                  # Bottleneck Size Head and FiLM generator
│   ├── pvtv2_backbone.py        # Standalone PVTv2-B1 fallback implementation
│   └── cmunext.py               # CMUNeXt model definitions
├── official_cmunext/            # Authors' official open-source codebase for reproduction
│   ├── network/CMUNeXt.py       # Official CMUNeXt architecture (3.15M params)
│   └── split.py                 # Official data splitting routines
├── results/                     # Primary experiment logs, checkpoints, and tables
│   ├── jobs/                    # 100-epoch training jobs for each fold and model
│   │   ├── selected__f{0..4}__s0/ # SCALE-Former Selected 5-fold runs
│   │   ├── full__f{0..4}__s0/     # SCALE-Former Full 5-fold runs
│   │   ├── base__f{0..4}__s0/     # PVTv2-Plain Base 5-fold runs
│   │   └── cmunext__f{0..4}__s0/  # Official CMUNeXt 5-fold runs
│   ├── paper_numbers/           # Authoritative verified CSV and Markdown summary tables
│   ├── udiat_eval/              # External zero-shot evaluation per-image CSV files
│   ├── tables/                  # Generated LaTeX and CSV tables
│   └── figures/                 # Publication-grade figures (PDF and PNG)
├── results3/reproducibility/    # Authoritative manifests (exact splits, duplicate clusters)
│   ├── exact_5fold_splits.csv   # Exact fold assignments for all 647 BUSI scans
│   └── duplicate_clusters_summary.csv # Cluster assignments for 535 independent entities
├── graphs/scale_former/         # 10 high-resolution (300 DPI) PNG and PDF project curve figures
├── train.py                     # Main cross-validation training execution script
├── evaluate.py                  # Standardized inference and evaluation pipeline
└── paper_final.tex              # Complete IEEE conference LaTeX manuscript
```

---

## 3. The Proposed Model: SCALE-Former Architecture Deep Dive

SCALE-Former is designed to provide endogenous multi-scale adaptation without requiring auxiliary edge labels or boundary supervision.

```
+---------------------------------------------------------------------------------------------------+
|                                  SCALE-FORMER PIPELINE OVERVIEW                                   |
+---------------------------------------------------------------------------------------------------+
                                              Input Scan
                                        (3 x 256 x 256 pixels)
                                                  │
                                                  ▼
                                     ┌─────────────────────────┐
                                     │  PVTv2-B1 Pretrained    │
                                     │  Hierarchical Backbone  │
                                     └─────────────────────────┘
                                                  │
                  ┌────────────────┬──────────────┴────────────────┬────────────────┐
                  ▼                ▼                               ▼                ▼
             Stage 1 (s4)     Stage 2 (s8)                   Stage 3 (s16)    Stage 4 (s32)
              64 x 64x64      128 x 32x32                     320 x 16x16      512 x 8x8
                  │                │                               │                │
                  ▼                ▼                               ▼                ▼
             Linear Proj      Linear Proj                     Linear Proj      Linear Proj
              64 x 64x64       64 x 32x32                      64 x 16x16       64 x 8x8
                                                                                    │
                                                                   ┌────────────────┴────────────────┐
                                                                   ▼                                 ▼
                                                            Decoder Stage 0                   Size Head (s32)
                                                              (stride 32)                      GAP -> MLP -> s*
                                                                   │                                 │
                                                                   ▼                                 ▼
                                                            Decoder Stage 1 <───────────────  FiLM Modulation
                                                              (stride 16)                      Identity-init
                                                                   │                          gamma, beta (R^64)
                                                                   ▼                                 │
                                                            Decoder Stage 2 <────────────────────────┤
                                                              (stride 8)                             │
                                                                   │                                 │
                                                                   ▼                                 ▼
                                                            Decoder Stage 3 <────────────────────────┘
                                                              (stride 4)
                                                                   │
                                                                   ▼
                                                            PixelShuffle(x4)
                                                          (1 x 256 x 256 mask)
```

### 3.1 Pretrained PVTv2-B1 Backbone & Channel Projections
- **Backbone Selection:** ImageNet-1k pretrained PVTv2-B1 (`timm`). It extracts four feature maps at spatial strides 4, 8, 16, and 32 with channel depths 64, 128, 320, and 512.
- **Linear Projection:** To eliminate architectural parameter bloat, each stage feature map is flattened into tokens and projected to a uniform channel width $C = 64$ via `nn.Linear(C_in, 64)` followed by `nn.LayerNorm(64)`.

### 3.2 Bottleneck Size Head & FiLM Conditioning
- **Operational Scope:** Operates on the deepest bottleneck tokens ($8 \times 8 \times 64$ at stride 32).
- **Mathematical Operation:** Spatial tokens are globally average-pooled into a 64-dimensional vector $\bar{z}$. A two-layer MLP with GELU activation regresses the scalar prediction $\hat{s}$:
  $$\hat{s} = W_2 \cdot \text{GELU}(W_1 \bar{z} + b_1) + b_2, \quad W_1 \in \mathbb{R}^{32 \times 64}, W_2 \in \mathbb{R}^{1 \times 32}$$
- **Training Target Definition:** The target $s^*$ is defined strictly as the **natural logarithm of the lesion area fraction**:
  $$s^* = \ln\left( \max\left( \frac{\sum y}{HW}, 10^{-4} \right) \right)$$
  *Scientific Disclaimer:* $\hat{s}$ represents a dimensionless geometric area ratio ($A_{\text{lesion}} / A_{\text{image}}$), not a physical clinical tumor diameter in millimeters, volume in cubic centimeters, or malignancy indicator.
- **Size Embedding:** $\hat{s}$ is projected into a 32-dimensional continuous embedding $e_s \in \mathbb{R}^{32}$.
- **FiLM Affine Modulation:** A linear generator projects $e_s$ into scale ($\gamma$) and shift ($\beta$) vectors in $\mathbb{R}^{64}$. Crucially, **weights and biases are initialized to exact zeros**:
  $$F'_{\text{film}} = (1.0 + \gamma(e_s)) \odot F_{\text{dec}} + \beta(e_s)$$
  Because $\gamma = \mathbf{0}$ and $\beta = \mathbf{0}$ at initialization, FiLM starts as a pure identity transformation ($F'_{\text{film}} \equiv F_{\text{dec}}$), guaranteeing zero early-stage training divergence.

### 3.3 SATPA: Size-Adaptive Token Pooling Attention
- **Module Expansion:** Size-Adaptive Token Pooling Attention (SATPA).
- **Mechanism:** Multi-head self-attention with 4 heads ($d_h = 16$).
  - **Queries ($Q$):** Projected from all full-resolution tokens ($N_k = H_k W_k$).
  - **Keys ($K$) and Values ($V$):** Generated from tokens pooled across three stage-specific spatial pooling ratios $\mathcal{R}_k$:
    - Stage 0 (stride 32): $(1, 2, 4)$
    - Stage 1 (stride 16): $(1, 2, 4)$
    - Stage 2 (stride 8): $(2, 4, 8)$
    - Stage 3 (stride 4): $(4, 8, 16)$
- **Routing Formulations:**
  - **Selected Model:** Fixed equal weights $w = [1/3, 1/3, 1/3]$ across all three pooling branches. This configuration avoids dynamic gating jitter and saves parameters.
  - **Full Model:** Dynamic image-level routing network: GAP $\to$ Linear(64, 32) $\to$ GELU $\to$ Linear(32, 3) $\to$ Softmax.

### 3.4 Convolution-Free PixelShuffle Decoder
At the final decoder stage (stride 4, $64 \times 64$ spatial tokens), tokens are linearly projected to $16 \times 1$ channels and upsampled via `nn.PixelShuffle(4)` directly to the $256 \times 256$ binary mask, completely eliminating convolutional interpolation artifacts.

---

## 4. Summary of Research Evidence & Findings

1. **Near-Duplicate Benchmark Leakage is Real:** Standard 5-fold cross-validation on BUSI leaks 166 scans (25.66%) across folds, artificially inflating Dice scores by +0.96% for PVTv2 and +1.84% for CMUNeXt. Grouped cross-validation is mandatory.
2. **Transparent Baseline Superiority:** PVTv2-Plain Base achieves 80.60 ± 0.71% Dice and 72.10 ± 0.47% IoU on BUSI, slightly outperforming SCALE-Former Selected (79.84 ± 1.04% Dice, $p = 0.1451$). The vision transformer backbone provides the foundation of aggregate segmentation performance.
3. **Multi-Scale Clinical Value:** On small lesions ($<1.48\%$ area, $N=216$), SCALE-Former Selected achieves **83.51% Dice**, outperforming CMUNeXt (79.48%) by **+4.03% Dice**.
4. **Zero-Miss Fail-Safe Reliability:** On external zero-shot transfer across 163 UDIAT scans (815 fold inferences), SCALE-Former Selected achieves **zero empty masks (0.0% failure rate)**, whereas CMUNeXt produces **12 completely blank masks**.
