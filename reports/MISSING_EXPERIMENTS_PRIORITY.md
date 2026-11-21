# Missing Experiments & Priority Roadmap: SCALE-Former

**Auditor:** Senior Medical Image Segmentation Researcher & Reviewer  
**Guideline:** Prioritize rigorous, publication-grade completeness. Do not start expensive training jobs blindly; evaluate necessity, computational budget, and scientific return.

---

## 1. Prioritized Classification of Missing Work

### Priority 1: Essential Before Submission (Critical Flaws Reviewers Will Attack)

| Item | Missing Component | Estimated Computational Cost | Scientific Necessity & Reviewer Risk | Recommended Action |
| :--- | :--- | :---: | :--- | :--- |
| **1.1** | **Complete 5-Fold External UDIAT Baseline Suite** | **~10–15 minutes** (Inference only, no retraining) | **CRITICAL RISK:** Table 4 currently compares SCALE-Former Selected (evaluated across all 5 fold checkpoints: $78.69 \pm 1.60\%$) against single Fold 0 checkpoints for Plain ($80.19\%$), Full ($76.11\%$), and CMUNeXt ($70.07\%$). Any competent reviewer will flag this asymmetry. | Run inference for Folds 1–4 of Plain, Full, and CMUNeXt on UDIAT using existing checkpoints (`run_s3_selected_udiat_5folds.py` framework). |
| **1.2** | **Standardize GFLOPs Notation in Manuscript Text** | **0 minutes** (Editorial verification) | **HIGH RISK:** Preliminary text mentions 5.95 GFLOPs (which was GMACs), while standardized IEEE profiling (`thop`, $1\text{ MAC} = 2\text{ FLOPs}$) reports **10.93 GFLOPs**. Inconsistency across tables and prose damages technical credibility. | Update all draft prose to state: *"10.93 GFLOPs (5.46 GMACs)"*. |
| **1.3** | **Enforce Strict Leakage Terminology** | **0 minutes** (Editorial audit) | **HIGH RISK:** Claiming "patient-level leakage" without ground-truth patient IDs will be challenged by dataset authors (Al-Dhabyani et al.) or reviewers. | Replace all occurrences with: *"near-duplicate image leakage identified via perceptual difference hashing (dHash $\le 3$)"*. |

---

### Priority 2: Strongly Recommended (Substantially Elevates Reviewer Scores)

| Item | Missing Component | Estimated Computational Cost | Scientific Benefit | Recommended Action |
| :--- | :--- | :---: | :--- | :--- |
| **2.1** | **Multi-Seed Robustness on Folds 1–4** | **~3 hours GPU** (Tesla T4) | Currently, multi-seed evaluation (seeds 0, 1, 2) is only completed on Fold 0. Running seeds 1 and 2 across all 5 folds demonstrates architectural stability against random weight initialization. | Recommend scheduling if GPU quota allows; otherwise, retain single-seed 5-fold CV as standard practice. |
| **2.2** | **Qualitative Failure Analysis Grid** | **~5 minutes CPU** | Reviewers appreciate clinical interpretability showing exactly *why* models fail (e.g., deep acoustic shadowing vs. diffuse infiltrative margins). | Already generated in `results3/figures/figure5_failure_cases.png`; integrate into Section 5 of manuscript. |
| **2.3** | **Confidence Intervals on UDIAT** | **~2 minutes CPU** | Adding bootstrap 95% CIs on external UDIAT predictions solidifies cross-hospital domain transfer claims. | Compute via cluster bootstrap over UDIAT images. |

---

### Priority 3: Optional (Post-Submission / Journal Extension Scope)

| Item | Missing Component | Estimated Computational Cost | Feasibility & Recommendation |
| :--- | :--- | :---: | :--- |
| **3.1** | **Training From Scratch (No ImageNet Weights)** | **~5 hours GPU** | To isolate the benefit of ImageNet pretraining on PVTv2-B1 vs. training from scratch. Valuable for journal extension (e.g., IEEE TMI), but unnecessary for conference submission. |
| **3.2** | **Third External Dataset (BUS-BRA)** | **~1 hour inference + setup** | Testing on BUS-BRA (1,000+ scans from Brazil) provides additional multi-center evidence, but UDIAT ($N=163$) is already widely accepted in ISBI literature. |
| **3.3** | **Hyperparameter Grid Tuning** | **>10 hours GPU** | Unnecessary and risks data fishing. Our pre-specified hyperparameters (AdamW, lr 1e-4 / 1e-3, cosine schedule, batch 8) match established literature. |

---

## 2. Immediate Recommended Plan of Action

1. **Keep training locked:** Do not retrain models on BUSI; all 34 jobs and checkpoints are verified and complete.
2. **Execute inference-only completion:** Run the 15-minute inference pass for Folds 1–4 on UDIAT for PVTv2-Plain and CMUNeXt so that Table 4 has 100% complete 5-fold coverage across all models.
3. **Draft the manuscript:** Proceed with writing the conference paper using the verified numbers.
