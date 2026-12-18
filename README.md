# SCALE-Former: Size-Conditioned Adaptive Lesion Extraction Transformer
## Master Research & Submission Directory

**Live Deployed Link (Vercel):** https://scale-former.vercel.app  
**GitHub Pages Mirror:** https://vyshnavichava.github.io/SCALE-Former/  
**GitHub Repository:** https://github.com/vyshnavichava/SCALE-Former  
**Kaggle Live Notebook:** https://www.kaggle.com/code/vyshnavichava/vyshu-link-with-anti (Status: COMPLETE)  
**Prepared for:** Professor / Supervisor Review & Conference Submission

---

### Folder Guide:

1. **`scale_former_master_submission.ipynb` (Main Executable Notebook)**
   - Located directly in this root directory and in `notebooks/`.
   - Contains all 25 cells pre-executed with interactive HTML tables, plots, and figures.
   - Completely self-contained: runs anywhere (Kaggle, Colab, local Jupyter) with zero setup.

2. **`SCALE_Former_All_Results_Comprehensive_Report.pdf` (Final Research Report)**
   - Comprehensive multi-page PDF document with all comparative benchmarks, figures, and methodology.

3. **`SCALE_Former_Complete_Code_and_Results_Submission.zip` (Submission Archive)**
   - Single 67.8 MB zip archive containing code, results, models, and weights, ready to upload to conference portals.

4. **`paper_numbers/` (Official Paper Data Suite)**
   - All 9 pre-specified paper items in both CSV and Markdown formats:
     - `item1_main_busi_table`: Grouped 5-fold CV pooled over 647 BUSI scans.
     - `item2_paired_tests`: Wilcoxon signed-rank tests & cluster bootstrap 95% CIs.
     - `item3_leakage_experiment`: 166/647 leaked scans in naive splits (+1.84% inflation).
     - `item4_external_udiat`: External zero-shot on UDIAT (163 scans, 78.69% Dice).
     - `item5_size_terciles`: Small, Medium, Large tumor scale stratification.
     - `item6_efficiency`: Standardized Tesla T4 GPU benchmarks (14.08M params, 10.93 GFLOPs).
     - `item7_pretraining`: ImageNet pretraining and architectural attribution.
     - `item8_fold_by_fold_dice`: Complete fold-by-fold validation results.
     - `item9_reproduction_details`: Complete hyperparameter specifications.
     - `MANIFEST.md`: Complete data catalog and missing evaluations log.

5. **`figures/` (Publication Figures)**
   - 300 DPI high-resolution figures in PNG and vector PDF (Architecture, Qualitative comparisons, Size calibration, Training curves).

6. **`tables/` (All Comparative Tables)**
   - Formatted in CSV, Markdown, and publication LaTeX (`.tex`).

7. **`src/` (Modular Source Code)**
   - `models/`: PyTorch models (`scale_former.py`, `satpa.py`, `film.py`, `pvtv2_plain.py`, `cmunext.py`).
   - `losses/`: `size_aware_loss.py` and combined BCE+Dice losses.
   - `utils/`: Clinical segmentation metrics and profiling tools.
   - `runner_models.py`, `train.py`, `evaluate.py`.

8. **`checkpoints/` (Trained Model Weights)**
   - `scale_former_best.pth`: Best trained checkpoint for SCALE-Former.
   - `cmunext_best.pth`: Best trained checkpoint for Official CMUNeXt.

9. **`datasets/` (Medical Image Datasets)**
   - `Dataset_BUSI_with_GT`: 647 breast ultrasound scans (benign, malignant) with ground truth.
   - `Dataset_UDIAT`: 163 external breast ultrasound scans for zero-shot testing.

10. **`reproducibility/` & `udiat_eval/`**
    - Duplicate detection logs and per-image evaluation results on external UDIAT scans.

---

### Verification:
To verify that all headline numbers match the raw logs with zero discrepancy, run:
```bash
python audit_numbers.py
python audit_paper_numbers_directory.py
```
Expected output: `>>> ALL 10 SCIENTIFIC INTEGRITY ASSERTIONS PASSED WITH ZERO DISCREPANCY! <<<`.
