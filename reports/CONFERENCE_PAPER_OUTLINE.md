# Conference Paper Blueprint & Section-by-Section Writing Guide: SCALE-Former

**Target Venues:** IEEE ISBI 2025/2026, IEEE EMBC, or Elsevier Computer Methods and Programs in Biomedicine (CMPB)  
**Standard:** Rigorous, publication-grade academic prose with exact evidence mapping.

---

## 1. Suggested Accurate Conference Paper Titles

1. **Title Option 1 (Recommended - Focus on Benchmark Integrity & Multi-Scale Attention):**  
   *"SCALE-Former: Leakage-Aware Evaluation and Multi-Scale Token Pooling Attention for Breast Ultrasound Tumor Segmentation"*
2. **Title Option 2 (Focus on Clinical Safety & Boundary Precision):**  
   *"Beyond Random Splits: Duplicate-Safe Benchmarking and Scale-Adaptive Transformers for Robust Breast Lesion Segmentation"*
3. **Title Option 3 (Focus on Endogenous Scale Conditioning):**  
   *"Size-Conditioned Feature Modulation and Token Pooling Attention for Automated Breast Ultrasound Lesion Delineation"*

---

## 2. Detailed 16-Section Conference Paper Blueprint

### 1. Title
- **Text:** Option 1 selected.
- **Evidence:** `paper_draft.md`, `item1_main_busi_table.csv`, `item3_leakage_experiment.csv`.

### 2. Abstract (200–250 words)
- **What to write:** State clinical importance of breast ultrasound; problem of extreme scale variation and speckle; limitation of static CNNs (CMUNeXt); major flaw of train-test leakage in BUSI benchmark literature; propose SCALE-Former with SATPA and Size Head; report leak-free grouped 5-fold CV results (79.85% Dice vs 76.72% CMUNeXt, $p < 10^{-11}$, 43% HD95 reduction, 0 empty masks); report 10.93 GFLOPs at 14.15 ms latency.
- **Evidence:** `results/paper_numbers/item1_main_busi_table.csv`, `item2_paired_tests.csv`, `item6_efficiency.csv`.
- **Figures/Tables:** Summary numbers embedded in abstract text.

### 3. Keywords
- **Keywords:** Breast Ultrasound Segmentation, Vision Transformers, Multi-Scale Attention, Data Leakage, Perceptual Hashing, Deep Learning in Healthcare.

### 4. Introduction
- **What to write:** Epidemiology of breast cancer; diagnostic triaging via ultrasound; physical challenges (acoustic shadowing, speckle, scale span $<1.5\%$ to $>30\%$); failure modes of CNNs; the BUSI benchmark duplication problem; primary contributions bulleted.
- **Evidence:** `item3_leakage_experiment.md`, `paper_draft.md:24-42`.
- **Citations:** Al-Dhabyani et al. (Data in Brief 2020), Tang et al. (ISBI 2024), Aumente-Maestro et al. (CMPB 2025).

### 5. Related Work
- **What to write:** (1) CNNs and Lightweight Models (U-Net, UNeXt, CMUNeXt); (2) Vision Transformers in Medical Segmentation (TransUNet, PVTv2, Swin-Unet); (3) Boundary-guided methods (PBE-UNet, BFM-UNeXt); (4) Dataset Quality and Leakage Audits in Medical Imaging.
- **Evidence:** `VERIFIED_REFERENCES.md`, `PUBLISHED_PAPER_COMPARISON.md`.
- **Citations:** Ronneberger et al. (2015), Chen et al. (2021), Tang et al. (2024), Valanarasu et al. (2022).

### 6. Research Gap & Motivation
- **What to write:** Highlight that existing methods either use static convolutional kernels, computationally heavy quadratic attention, or heuristic boundary losses that fail under acoustic speckle, while being evaluated on contaminated random splits.
- **Evidence:** `RESEARCH_GAP_AND_NOVELTY.md`.

### 7. Proposed Methodology (SCALE-Former)
- **What to write:** Complete architectural formulation: PVTv2-B1 encoder, linear projections ($D=64$), SATPA attention module with multi-scale pooling ratios, bottleneck Size Head log area regressor, continuous FiLM feature modulation, and transposed convolution prediction head.
- **Figures:** `figure1_architecture.png` (End-to-end architecture schematic).
- **Equations:** Mathematical formulations of Queries, Keys, Values, SATPA attention routing, Size Head MLP, and FiLM affine equations.
- **Evidence:** `runner_models.py:9-170`, `models/satpa.py`.

### 8. Dataset Description & Preprocessing
- **What to write:** BUSI cohort details (647 valid scans across 437 benign, 210 malignant; normal cases excluded); normalization parameters ($256\times 256$, ImageNet stats); external UDIAT Dataset B (163 scans) description.
- **Evidence:** `item9_reproduction_details.csv`, `test_dataset.py`.

### 9. Leakage Audit & Duplicate-Safe Splitting
- **What to write:** Detailed description of 64-bit dHash perceptual hashing algorithm ($8\times 8$ difference grid); Hamming distance threshold $\le 3$; graph clustering into 535 lesion clusters; quantification of 166 leaked scans (25.7%) under naive random splits; formulation of StratifiedGroupKFold.
- **Figures/Tables:** Table of leakage contamination counts per fold (`item3_leakage_fold_counts.csv`).
- **Evidence:** `results/paper_numbers/item3_leakage_experiment.csv`.

### 10. Experimental Setup & Implementation Details
- **What to write:** Hardware platform (NVIDIA Tesla T4 16GB); PyTorch 2.1.2, CUDA 12.1; AdamW optimizer (encoder lr $1\times 10^{-4}$, decoder lr $1\times 10^{-3}$), cosine annealing over 100 epochs, AMP FP16, batch size 8; seed 0 weight initialization, seed 42 split.
- **Evidence:** `results/paper_numbers/item9_reproduction_details.csv`.

### 11. Quantitative Results on BUSI
- **What to write:** Table 1 presenting pooled 5-fold CV results for Selected, Full, Plain, and CMUNeXt across Dice, IoU, Precision, Recall, Accuracy, HD95, and Empty Masks. Detailed narrative analyzing CMUNeXt performance drop under leak-free splits.
- **Tables:** Table 1 (`item1_main_busi_table.csv`) and Table 8 (`item8_fold_by_fold_dice.csv`).

### 12. Statistical Significance & Paired Tests
- **What to write:** Paired Wilcoxon signed-rank tests paired across all 647 pooled scans; Holm step-down correction; cluster-bootstrap 95% confidence intervals ($B=10,000$ resamples over 535 clusters). Clear discussion of the PVTv2-Plain null result ($p = 0.1451$).
- **Tables:** Table 2 (`item2_paired_tests.csv`).

### 13. External Zero-Shot Generalization (UDIAT)
- **What to write:** Clinical domain transfer on independent hospital dataset (163 scans, Siemens ACUSON scanner); Selected maintains $78.69 \pm 1.60\%$ Dice with 0 empty masks. Transparently note baseline evaluation status.
- **Tables:** Table 4 (`item4_external_udiat.csv`).

### 14. Component Ablation Study & Lesion Size Analysis
- **What to write:** Ablation of SATPA gating (Fixed vs Dynamic), FiLM modulation, and Size-Aware loss. Analysis of performance stratified by lesion size terciles (Small, Medium, Large), highlighting the $+5.59\%$ gain on medium lesions.
- **Figures/Tables:** Table 5 (`item5_size_terciles.csv`), `figure3_satpa_gates_all_stages.png`, `figure4_size_head_calibration.png`.

### 15. Hardware Efficiency & Clinical Feasibility
- **What to write:** Standardized Tesla T4 profiling; parameters (14.08M), GFLOPs (10.93), latency (14.15 ms / ~70 FPS), peak GPU VRAM (72.8 MB). Detailed technical explanation of CMUNeXt 3.15M vs 5.52M parameters and 5.95 GMACs vs 10.93 GFLOPs convention.
- **Tables:** Table 3 (`item6_efficiency.csv`).

### 16. Limitations & Conclusion
- **What to write:** Limitations (lack of ground-truth patient IDs in BUSI, incomplete 5-fold baseline evaluation on UDIAT, fixed ratios performing equivalently to learned gating); summary of contributions; future clinical integration pathways.
- **Evidence:** `CONFERENCE_READINESS_REPORT.md:Section 4`, `MISSING_EXPERIMENTS_PRIORITY.md`.
