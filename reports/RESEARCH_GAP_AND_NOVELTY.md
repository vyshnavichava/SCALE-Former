# Research Gap, Methodology Verification & Novelty Assessment: SCALE-Former

**Auditor:** Senior Research Methodology Auditor & Conference Reviewer  
**Scope:** Rigorous investigation of the 20 foundational methodological questions and scientific novelty classification.

---

## Part 1: Verification of the 20 Foundational Methodological Questions

### 1. Why did we choose breast ultrasound lesion segmentation?
- **Clinical Motivation:** Breast cancer is the most diagnosed cancer globally. While mammography is standard, its diagnostic sensitivity plummets to ~50% in women with dense breast tissue. B-mode breast ultrasound is non-invasive, radiation-free, cost-effective, and highly sensitive in dense tissue.
- **Computer Vision Challenge:** Manual annotation is labor-intensive and subjective, with high inter-observer variability. Automated segmentation provides morphometric markers (aspect ratio, margin spiculation, volume) essential for BI-RADS scoring and biopsy decisions.

### 2. What is the exact research problem?
- Segmenting breast lesions accurately under **extreme scale variation** (lesions spanning $<1.5\%$ to $>30\%$ of the image), **acoustic speckle noise**, and **lateral acoustic shadowing**, while eliminating **train-test benchmark contamination** caused by near-duplicate image acquisition sweeps.

### 3. What are the limitations of existing methods?
- **Pure CNNs (U-Net, CMUNeXt):** Static convolutional receptive fields fail across scale shifts (e.g., $7\times 7$ kernels cannot capture global context on large tumors without losing micro-margins on small nodules).
- **Standard Vision Transformers (TransUNet, Swin-Unet):** Standard patch downsampling loses fine local acoustic borders, quadratic self-attention is computationally excessive, and large models overfit small clinical cohorts.
- **Boundary-Guided Networks (PBE-UNet, BFM-UNeXt):** Rely on auxiliary edge detectors (Sobel/Canny) that amplify high-frequency speckle noise and acoustic shadows, adding heavy computational overhead.
- **Evaluation Contamination:** Most papers evaluate on naive random splits of the BUSI dataset, leaking duplicate scans and inflating reported Dice scores.

### 4. What is the research gap?
- The absence of an **endogenous, scale-conditioned attention mechanism** that adapts receptive fields across tumor dimensions without heuristic edge supervision or auxiliary contour labels, evaluated on an **uncontaminated, duplicate-safe benchmark**.

### 5. What is our proposed solution?
- **SCALE-Former:** A transformer architecture combining an ImageNet-pretrained PVTv2-B1 encoder, common-width linear projections ($D=64$), a Bottleneck Size Head predicting lesion log area ratio to drive FiLM affine feature modulation, four attention decoder stages using SATPA, and duplicate-safe StratifiedGroupKFold evaluation.

### 6. What is genuinely novel in SCALE-Former?
- **SATPA Attention:** Multi-head attention where dense queries attend to multi-scale pooled keys/values across stages, avoiding quadratic computation.
- **Endogenous FiLM Size Conditioning:** Continuous affine feature modulation driven by a deep bottleneck scale regressor ($R^2 = 0.849$), eliminating external edge annotations.
- **Empirical Leakage Quantification:** Rigorous 64-bit dHash audit exposing 25.7% near-duplicate leakage in standard BUSI random splits.

### 7. Why did we select PVTv2-B1?
- **Linear Complexity:** Linear Spatial-Reduction Attention (SRA) reduces computational complexity from $O(N^2)$ to $O(N \cdot (N/R))$.
- **Overlapping Patch Embeddings:** Preserves spatial boundary continuity between adjacent patches.
- **Lightweight Parameter Budget:** At ~13.14M encoder parameters, it fits within edge medical hardware constraints.
- *Source Code:* `runner_models.py:123`, `timm.create_model('pvt_v2_b1', pretrained=True)`.

### 8. What is SATPA? Find its exact expansion from the original implementation.
- **Exact Expansion:** **Size-Adaptive Token Pooling Attention**.
- *Source Code:* Direct quote from docstring in `models/satpa.py:7`:
  ```python
  class SATPA(nn.Module):
      """
      Size-Adaptive Token Pooling Attention (SATPA).
      Multi-head attention (4 heads) where queries come from all tokens,
      and keys & values are built at three pooling ratios via average pooling.
      A gating network computes dynamic routing weights per image.
      """
  ```

### 9. Why did we use fixed 1/3, 1/3, 1/3 ratios?
- In ablation experiments, learned dynamic softmax gating MLPs overfitted the small training cohort. Fixed equal weighting ($1/3, 1/3, 1/3$) across the three pooling branches provided regularized multi-scale coverage, achieving equivalent Dice (**79.85% vs. 79.87%**) while saving 8,716 parameters, 28 MB peak VRAM, and 2.3 ms latency.

### 10. What is the difference between Selected and Full SCALE-Former?
- **SCALE-Former (Full):** Dynamic 2-layer MLP gating network in SATPA generating learned softmax routing weights $\boldsymbol{\alpha}$, bottleneck Size Head driving continuous FiLM modulation, and Size-Aware weighted loss ($W_i \propto 1/\sqrt{\text{area}}$).
- **SCALE-Former (Selected):** Fixed uniform pooling weights ($1/3, 1/3, 1/3$), standard BCE + Dice loss, no dynamic gating parameters.

### 11. Why did we include PVTv2-Plain?
- To serve as an **exact, parameter-matched scientific control**. It shares the identical PVTv2-B1 encoder and decoder width ($C=64$), but uses a standard convolutional decoder without SATPA or FiLM. This isolates whether gains come from the transformer backbone or the proposed scale-aware modules.

### 12. Why did we include CMUNeXt?
- It represents the primary published state-of-the-art lightweight baseline (ISBI 2024 oral paper, IEEE TMI 2024), utilizing large-kernel depthwise convolutions with 3.15M parameters.

### 13. Why did we use BCE + Dice loss?
- Standard formulation in medical image segmentation: Binary Cross-Entropy (BCE) provides smooth pixel-level probabilistic gradients, while Dice Loss directly optimizes the non-differentiable overlap metric and counteracts foreground-background class imbalance.

### 14. Why did we use grouped five-fold cross-validation?
- Naive random splitting distributes sibling scans from the same lesion across both training and validation sets. Grouping by lesion cluster ensures all near-duplicate frames are restricted to either train or test, preventing cross-split contamination.

### 15. Why did we use dHash and Hamming distance <= 3?
- **Difference Hash (dHash):** Computes an $8\times 8$ boolean gradient grid from a $9\times 8$ grayscale image ($pixels[:, 1:] > pixels[:, :-1]$). It is invariant to brightness, acoustic gain, and contrast shifts.
- **Hamming Threshold $\le 3$:** Empirically verified to identify sequential acquisition sweeps and view angles of the same lesion without over-merging distinct anatomical lesions.
- *Source Code:* `results/paper_numbers/item3_leakage_experiment.md:24-25`.

### 16. Does BUSI provide patient IDs? What can and cannot be claimed about patient-level leakage?
- **Fact:** BUSI files are named `benign (1).png`, `malignant (1).png`. There are **NO official patient IDs** provided in the release.
- **What CAN be claimed:** "Perceptual near-duplicate image leakage identified via difference hashing (dHash $\le 3$)."
- **What CANNOT be claimed:** "Patient-level split" or "patient-level leakage verification".

### 17. How was external UDIAT evaluation conducted?
- Evaluated on **Dataset B (UDIAT)** containing 163 B-mode ultrasound scans (110 benign, 53 malignant).
- Executed strictly in **inference mode (zero-shot transfer)** using checkpoints trained on BUSI, with no retraining or fine-tuning.

### 18. Were any models fine-tuned on UDIAT?
- **NO.** All models were evaluated directly zero-shot.

### 19. Were thresholds calibrated on UDIAT?
- **NO.** All masks were binarized using a fixed sigmoid probability threshold of $0.5$.

### 20. Are all models evaluated under exactly the same conditions?
- **On BUSI:** YES. All models evaluated on identical 5-fold grouped splits (seed 42), same batch size 8, same input size $256\times 256$, same metric functions.
- **On UDIAT:** NO. SCALE-Former Selected was evaluated across all 5 fold checkpoints ($78.69 \pm 1.60\%$), whereas PVTv2-Plain, Full, and CMUNeXt were only evaluated on **Fold 0** (Folds 1–4 are missing).

---

## Part 2: Genuine Novelty Classification

| Research Claim | Classification | Evidence & Justification |
| :--- | :---: | :--- |
| **Quantification of Near-Duplicate Leakage in BUSI** | **A (Strong & Highly Novel)** | First work to audit BUSI using 64-bit dHash ($\le 3$), identifying 166 leaked scans (25.7%) and proving +1.84% artificial inflation on CMUNeXt. |
| **Superiority over Published SOTA (CMUNeXt)** | **A (Strong & Fully Supported)** | +3.13% Dice ($p = 1.47 \times 10^{-11}$), 43% lower HD95 error, 0 vs. 3 empty masks under leak-free grouped 5-fold CV. |
| **Controlled Comparison with PVTv2-Plain** | **A (Strong Methodological Integrity)** | Transparently reports that PVTv2-Plain achieves 80.62% vs. 79.85% (null result, $p = 0.1451$), isolating backbone impact. |
| **Size-Adaptive Token Pooling Attention (SATPA)** | **B (Partially Supported Novelty)** | Architecturally sound multi-scale attention, but fixed ratios ($1/3, 1/3, 1/3$) performed equivalently to dynamic gating. |
| **Zero-Shot External Generalization (UDIAT)** | **B (Partially Supported)** | Strong performance for Selected (78.69%, 0 empty masks), but baseline comparisons are incomplete (Folds 1–4 missing). |
| **Claiming Superiority over All Baselines on BUSI** | **D (Unsupported / Must NOT Claim)** | Factually incorrect: PVTv2-Plain achieved 80.62% Pooled Dice. Must never be claimed. |
| **Claiming Patient-Level Leakage Verification** | **D (Unsupported / Must NOT Claim)** | BUSI lacks patient IDs; must be stated strictly as near-duplicate image leakage. |
