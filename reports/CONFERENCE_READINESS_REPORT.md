# Conference Readiness & Methodological Audit Report: SCALE-Former

**Project:** SCALE-Former: Leakage-Aware Evaluation and Multi-Scale Attention for Breast Ultrasound Lesion Segmentation  
**Auditor Roles:** Senior Medical Image Segmentation Researcher, IEEE/Elsevier Conference Reviewer, Research-Methodology Auditor  
**Date of Audit:** November 18, 2026  
**Status:** Complete Empirical Audit & Strategic Review  

---

## 1. Executive Summary & Readiness Verdict

**Overall Readiness Verdict: CONDITIONAL YES (Ready for Submission with Strict Strategic Framing).**

- **If Framed as "Outperforming All Baselines on BUSI": REJECTION.**  
  Reviewers will immediately notice Table 1 where the parameter-matched control (`PVTv2-Plain Base`) achieves **80.62% Pooled Dice**, compared to `SCALE-Former Selected` at **79.85% Pooled Dice** (paired Wilcoxon $p = 0.1451$, 95% CI: $[-1.97\%, +0.40\%]$). Claiming an architectural superiority over the plain backbone when the numbers show a null result violates scientific integrity and invites an outright desk reject or harsh reviewer dismissal.
- **If Framed as "Benchmark Integrity, Boundary Safety, and Scale-Aware Clinical Reliability": STRONG ACCEPTANCE.**  
  Framed correctly, the paper has four substantial scientific contributions:
  1. **Empirical Benchmark Audit (Major Discovery):** Demonstrating that naive random splits in BUSI literature leak **166 near-duplicate images (25.66%)** across train/test folds, artificially inflating published CMUNeXt Dice by **+1.84%** (and up to +5.0% across prior models).
  2. **Statistically Significant Superiority Over Published SOTA:** Beating official CMUNeXt by **+3.13% Pooled Dice** ($p = 1.47 \times 10^{-11}$, 95% CI: $[+1.87\%, +4.44\%]$) and **+3.68% IoU** under leak-free grouped 5-fold CV.
  3. **Clinical Safety & Margin Delineation:** Reducing boundary distance error (HD95) by **43.1%** ($18.51\text{ px}$ vs. $32.54\text{ px}$) and completely eliminating catastrophic empty-mask misses (**0 vs. 3** on BUSI, **0 / 163** on UDIAT).
  4. **Controlled Backbone Transparency:** Honestly demonstrating that the PVTv2 hierarchical transformer drives the core representation gain (~76.7% to ~80%), while SATPA provides multi-scale receptive field efficiency without parameter explosion.

---

## 2. Complete End-to-End Workflow

```
[Raw B-Mode Scan (256x256x3)]
         │
         ▼
[ImageNet Preprocessing & Normalization]
         │
         ▼
[PVTv2-B1 Hierarchical Encoder]
  ├─ Stage 1 (64x64,  64 ch) ──> Proj 1 (1x1 Conv) ──> f4  (64x64, 64 ch)
  ├─ Stage 2 (32x32, 128 ch) ──> Proj 2 (1x1 Conv) ──> f8  (32x32, 64 ch)
  ├─ Stage 3 (16x16, 320 ch) ──> Proj 3 (1x1 Conv) ──> f16 (16x16, 64 ch)
  └─ Stage 4 (8x8,   512 ch) ──> Proj 4 (1x1 Conv) ──> f32 (8x8,   64 ch)
                                                        │
         ┌──────────────────────────────────────────────┴────────────────┐
         ▼                                                               ▼
[Bottleneck Size Head]                                        [Decoder Stage 0 (8x8)]
  ├─ Global Avg Pool (1x64)                                     ├─ SATPA Multi-Scale Attention (r=1,2,4)
  ├─ 2-layer MLP Regressor                                      ├─ FiLM Feature Modulation (γ, β)
  ├─ Predicted log area ratio: s_hat                            └─ Output: d0 (8x8, 64 ch)
  └─ Size Embedding MLP: e_size (32-dim) ──┐                                     │
                                           │ (FiLM Conditioning)                 ▼
                                           ├─────────────────> [Decoder Stage 1 (16x16)]
                                           │                     ├─ Upsample d0 (2x) + Skip f16
                                           │                     ├─ SATPA Attention (r=1,2,4) + FiLM
                                           │                     ├─ Dual 3x3 Conv Fuse
                                           │                     ├─ Deep Supervision 1 (1x1 Conv → 256x256)
                                           │                     └─ Output: d1 (16x16, 64 ch)
                                           │                                     │
                                           ├─────────────────> [Decoder Stage 2 (32x32)]
                                           │                     ├─ Upsample d1 (2x) + Skip f8
                                           │                     ├─ SATPA Attention (r=2,4,8) + FiLM
                                           │                     ├─ Dual 3x3 Conv Fuse
                                           │                     ├─ Deep Supervision 2 (1x1 Conv → 256x256)
                                           │                     └─ Output: d2 (32x32, 64 ch)
                                           │                                     │
                                           └─────────────────> [Decoder Stage 3 (64x64)]
                                                                 ├─ Upsample d2 (2x) + Skip f4
                                                                 ├─ SATPA Attention (r=4,8,16) + FiLM
                                                                 ├─ Dual 3x3 Conv Fuse
                                                                 └─ Output: d3 (64x64, 64 ch)
                                                                                 │
                                                                                 ▼
                                                               [Final Prediction Head]
                                                                 ├─ ConvTranspose2d (4x upsample)
                                                                 ├─ 1x1 Conv to 1 class
                                                                 └─ Full-resolution Logits (256x256x1)
                                                                                 │
                                                                                 ▼
                                                               [Sigmoid Threshold >= 0.5] ──> Binary Mask
```

---

## 3. Status Breakdown: Implemented, Tested, and Proposed

| Component | Status | Source Location | Verification Status |
| :--- | :---: | :--- | :--- |
| **PVTv2-B1 Encoder** | **Implemented & Tested** | `runner_models.py:123`, `models/pvtv2_backbone.py` | VERIFIED (ImageNet pretrained via `timm`) |
| **Common Projections (1x1)** | **Implemented & Tested** | `runner_models.py:125` | VERIFIED (4 projections, 66.3k params) |
| **SATPA Attention** | **Implemented & Tested** | `runner_models.py:9`, `models/satpa.py:5` | VERIFIED (Fixed 1/3, 1/3, 1/3 & Dynamic Gate) |
| **Bottleneck Size Head** | **Implemented & Tested** | `runner_models.py:84`, `models/film.py:5` | VERIFIED (R² = 0.849, MAE = 0.304) |
| **FiLM Modulation** | **Implemented & Tested** | `runner_models.py:66`, `models/film.py:40` | VERIFIED (Zero-weight initialization) |
| **PVTv2-Plain Control** | **Implemented & Tested** | `runner_models.py:189`, `models/pvtv2_plain.py` | VERIFIED (14.00M params, standard decoder) |
| **Official CMUNeXt** | **Implemented & Tested** | `runner_models.py:243`, `official_cmunext/` | VERIFIED (3.15M core, 5.52M runner) |
| **Grouped 5-Fold Splits** | **Implemented & Tested** | `train.py:45`, `generate_paper_numbers_suite.py` | VERIFIED (dHash <= 3, 535 lesion clusters) |
| **Naive 5-Fold Splits** | **Implemented & Tested** | `process_s1_s4_results.py:30` | VERIFIED (166 leaked scans identified) |
| **External UDIAT Zero-Shot** | **Partially Tested** | `run_s3_selected_udiat_5folds.py` | Selected: 5 Folds complete; Baselines: Fold 0 only |
| **Sobel Boundary Losses** | **Only Proposed** | Discussed in `paper_draft.md` Section 6.1 | Not implemented (rejected due to acoustic noise) |
| **Patient ID Ground Truth** | **Unsupported** | BUSI dataset metadata | Not possible (BUSI lacks patient IDs) |

---

## 4. The Five Most Critical Issues to Resolve Before Submission

1. **Strategic Paper Framing:** Center the contribution on *leakage quantification, clinical safety, boundary error reduction, and scale-aware efficiency* rather than claiming the highest raw Dice score.
2. **Complete 5-Fold External Baselines:** Evaluate Folds 1–4 on UDIAT for PVTv2-Plain, Full, and CMUNeXt to avoid comparing a 5-fold mean against Fold 0 checkpoints.
3. **Standardize GFLOPs Notation:** Consistently use 10.93 GFLOPs ($5.46\text{ GMACs} \times 2$) across all manuscript text and tables to adhere to IEEE/TMI standards.
4. **Clarify Leakage Terminology:** Never use "patient-level leakage". Consistently state: *"near-duplicate image leakage identified via perceptual difference hashing (dHash $\le 3$)"*.
5. **Justify Model Selection:** Provide a clear ablation rationale showing that Fixed SATPA ($1/3, 1/3, 1/3$) was selected over Dynamic Gating because it matches segmentation performance while saving 8,716 parameters, 28 MB VRAM, and 2.3 ms latency.
