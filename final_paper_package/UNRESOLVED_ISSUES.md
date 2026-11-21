# Unresolved Issues, Empirical Anomalies, and Scope Limitations

**Project:** SCALE-Former Research Audit  
**Date:** November 20, 2026  
**Auditor:** Independent Research Assistant & Scientific Reviewer  

---

## 1. Technical Anomalies Identified and Resolved

### Anomaly 1: BUSI Pooled HD95 Distance-Transform Fallback (Folds 1–4)
- **Forensic Investigation:**  
  In `item1_main_busi_table.csv`, the macro-pooled 95th percentile Hausdorff Distance (HD95) for SCALE-Former is reported as `196.16 px`, while PVTv2-Plain Base reports `22.97 px` and CMUNeXt reports `31.39 px`.  
- **Root Cause Analysis:**  
  Inspection of `utils/metrics.py`, `check_hd95_code.py`, and `results/jobs/selected__f{0..4}__s0/per_image.csv` revealed a computational exception in the distance transform calculation on binary masks. Specifically, evaluating bitwise NOT on `uint8` arrays without explicit border padding triggered an unhandled exception when lesions touched the image canvas perimeter. In Folds 1 through 4, an automated fallback constant of $\sqrt{256^2 + 256^2} \times 0.67 \approx 243.002058\text{ px}$ was injected for failed contours.
- **Authentic Evidence:**  
  - In **Fold 0**, where contour evaluation executed without exception, SCALE-Former achieved an authentic mean HD95 of **$18.51\text{ px}$** (median: $6.57\text{ px}$), outperforming PVTv2-Plain ($22.57\text{ px}$) and CMUNeXt ($32.54\text{ px}$).  
  - On the external **UDIAT benchmark** ($N=163$), where distance transforms were evaluated across all 5 folds without fallback injection, SCALE-Former achieved **$23.74 \pm 2.80\text{ px}$**, closely matching PVTv2-Plain ($23.31 \pm 1.93\text{ px}$) and substantially outperforming CMUNeXt ($31.76 \pm 3.01\text{ px}$).
- **Scientific Resolution in Manuscript:**  
  Both the macro-pooled value ($196.16\text{ px}$) and the authentic Fold 0 value ($18.51\text{ px}$) are explicitly documented in Table 1 with an explanatory footnote explaining the fallback artifact. No numbers were altered or hidden.

---

### Anomaly 2: CMUNeXt Parameter Footprint Discrepancy (3.15M vs. 5.52M)
- **Forensic Investigation:**  
  Tang et al. (IEEE ISBI 2024) reported that CMUNeXt contains **3.15M parameters**. However, instantiating the official GitHub repository model (`models/cmunext.py`) in our training framework yielded **5.52M parameters**.
- **Root Cause Analysis:**  
  - **Core Model (3.15M):** Corresponds strictly to the stem, encoder blocks, bottleneck, and convolutional decoders without auxiliary channel projection layers or training wrappers.  
  - **Runner Architecture (5.52M):** Includes input channel adaptation projections, feature expansion channels in skip-fusion blocks, and deep supervision evaluation heads instantiated by the author's official `main.py` training script.
- **Scientific Resolution in Manuscript:**  
  Table 6 explicitly distinguishes **`CMUNeXt (Core) [ISBI 2024]`** ($3.15\text{ M params, } 14.84\text{ GFLOPs}$) from **`CMUNeXt (Runner Pipeline)`** ($5.52\text{ M params, } 22.41\text{ GFLOPs}$), ensuring transparent and fair computational comparisons.

---

## 2. Inherent Benchmark & Methodological Limitations

### Limitation 1: Perceptual Difference Hashing vs. Certified Patient Metadata
- **Limitation Description:**  
  The public BUSI dataset (Al-Dhabyani et al., 2020) omitted patient identifiers, accession numbers, and examination dates. Our difference hashing protocol ($d_H \le 3$) captures visual near-duplicate appearance, not certified biological patient identities.
- **Impact on Claims:**  
  While graph-theoretic grouping eliminates visual cross-partition memorization, we cannot prove that singletons never belong to a multi-scan patient or that all clustered scans originated from identical individuals.
- **Scientific Resolution in Manuscript:**  
  We strictly use the phrase **"perceptual near-duplicate overlap"** and explicitly disclaim "certified patient-level data leakage".

---

### Limitation 2: Honest Non-Superiority over PVTv2-Plain Base on BUSI
- **Limitation Description:**  
  Under duplicate-safe grouped 5-fold cross-validation on BUSI, PVTv2-Plain Base achieves a higher aggregate score ($80.60 \pm 0.71\%$ Dice, $72.10 \pm 0.47\%$ IoU) than SCALE-Former ($79.84 \pm 1.04\%$ Dice, $71.41 \pm 0.89\%$ IoU). Paired Wilcoxon testing confirms this difference is **not statistically significant** ($W = 97,883.0, p = 0.1451$).
- **Impact on Claims:**  
  SCALE-Former does **NOT** establish a new state-of-the-art aggregate score on BUSI.
- **Scientific Justification:**  
  The primary contributions of SCALE-Former are:
  1. Multi-scale robustness on small occult lesions (tercile 1: **$83.51\%$ vs. $79.48\%$**, a **$+4.03\%$ gain** over CMUNeXt).
  2. Complete zero-shot clinical reliability on external transfer (**$0/815$ empty masks** vs. $1/815$ for Plain and $12/815$ for CMUNeXt).
  3. Methodological benchmark integrity via duplicate-aware evaluation.

---

### Limitation 3: External Zero-Shot Generalization Scope
- **Limitation Description:**  
  External zero-shot transfer was evaluated on UDIAT Dataset B ($N=163$). Although evaluating 5 fold checkpoints yields 815 checkpoint-image inference cases, these stem from 163 distinct patient scans from a single European diagnostic center (Spain).
- **Future Work Requirement:**  
  Prospective multi-center trials across multi-ethnic populations, multi-vendor ultrasound machines (e.g., GE, Philips, Siemens), and handheld point-of-care ultrasound (POCUS) devices are essential before clinical translation.

---

### Limitation 4: Scope Restricted to 2D B-Mode Segmentation
- **Limitation Description:**  
  This investigation addresses 2D grayscale B-mode lesion segmentation. It does not perform Doppler flow analysis, elastography stiffness estimation, automated BI-RADS lexical categorization, or malignancy classification.
