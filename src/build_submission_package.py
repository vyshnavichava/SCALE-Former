"""
build_submission_package.py
---------------------------
Packages the full SCALE-Former project for code submission and downloads.
Creates:
1. A clean, self-contained zip: SCALE_Former_Complete_Code_and_Results_Submission.zip
   placed in C:\\Users\\vyshn\\Documents\\ and in the local project workspace.
2. An unzipped directory: C:\\Users\\vyshn\\Documents\\SCALE_Former_Submission\\
3. Copies scale_former_master_submission.ipynb directly to C:\\Users\\vyshn\\Documents\\
"""

import os
import zipfile
import shutil

WORKSPACE = r"C:\Users\vyshn\.gemini\antigravity\scratch\scale_former"
DOCS_DIR = r"C:\Users\vyshn\Documents"
SUBMISSION_DIR = os.path.join(DOCS_DIR, "SCALE_Former_Submission")
ZIP_NAME = "SCALE_Former_Complete_Code_and_Results_Submission.zip"
ZIP_WORKSPACE = os.path.join(WORKSPACE, ZIP_NAME)
ZIP_DOCS = os.path.join(DOCS_DIR, ZIP_NAME)

os.makedirs(SUBMISSION_DIR, exist_ok=True)

# 1. Generate clean submission README.md
readme_submission = """# SCALE-Former: Size-Conditioned Adaptive Lesion Extraction Transformer
## Complete Research Code, Submission Package & Reproducibility Suite

### Overview
This directory contains the complete source code, neural network models, loss engines, dataset loaders, publication tables, figures, external evaluation logs, and automated audit scripts for the **SCALE-Former** research project.

### Target Publication
Targeted for Medical Image Analysis / Conference Submission (IEEE ISBI / MICCAI).

---

### Key Innovations & Empirical Highlights:
1. **Pretrained Hierarchical Encoder:** ImageNet-pretrained PVTv2-B1 producing feature maps at strides 4, 8, 16, and 32.
2. **SATPA (Scale-Aware Tri-Pooling Attention):** Multi-head cross-scale token attention featuring 3 spatial pooling ratios ($1/1, 1/2, 1/3$).
3. **Selected Model:** Fixed SATPA ($1/3, 1/3, 1/3$ uniform gating) achieving **79.85%** pooled 5-fold CV Dice and **78.69 $\pm$ 1.60%** external zero-shot Dice on UDIAT ($N=163$) with **0 empty mask failures**.
4. **Control Baseline Parity:** Systematically compared against **PVTv2-Plain Base (Control)** (80.62% pooled Dice), proving that the strong PVTv2 backbone accounts for the primary performance over scratch-trained baselines like CMUNeXt (76.72%).
5. **Data Leakage Discovery:** 64-bit dHash ($\le 3$ Hamming distance) reveals that naive random splits contain **166/647 (25.66%)** leaked test scans, artificially inflating Dice by $+1.84\%$ on CMUNeXt.
6. **Efficiency on Tesla T4 GPU:** SCALE-Former has 14.08M parameters, 10.93 GFLOPs ($2 \times 5.46$ GMACs), 72.8 MB peak GPU memory, and 14.15 ms inference latency.

---

### Directory Organization:
- `notebooks/`:
  - `scale_former_master_submission.ipynb`: Complete self-contained master Jupyter Notebook from data ingestion to evaluation and audit assertions.
- `paper_numbers/`:
  - `item1_main_busi_table.csv` & `.md`: Main pooled 5-fold CV benchmark table ($N=647$).
  - `item2_paired_tests.csv` & `.md`: Wilcoxon signed-rank and cluster-bootstrap 95% CIs.
  - `item3_leakage_experiment.csv` & `.md`: Data leakage evaluation and fold counts (166/647 leaked scans).
  - `item4_external_udiat.csv` & `.md`: External zero-shot generalization on UDIAT Dataset B ($N=163$).
  - `item5_size_terciles.csv` & `.md`: Lesion size tercile breakdown (Small, Medium, Large).
  - `item6_efficiency.csv` & `.md`: Standardized GPU efficiency benchmarks on Tesla T4.
  - `item7_pretraining.csv` & `.md`: ImageNet pretraining and architectural attribution.
  - `item8_fold_by_fold_dice.csv` & `.md`: Complete fold-by-fold cross-validation metrics.
  - `item9_reproduction_details.csv` & `.md`: Complete reproducibility hyperparameter specifications.
  - `MANIFEST.md`: Complete data catalog and MISSING evaluations log.
- `tables/`: Complete publication tables in CSV, Markdown, and LaTeX formats.
- `figures/`: 300 DPI publication figures (PNG and PDF formats).
- `src/`:
  - `models/`: Modular PyTorch implementations (`scale_former.py`, `satpa.py`, `film.py`, `pvtv2_plain.py`, `cmunext.py`, etc.).
  - `losses/`: `size_aware_loss.py` and combined BCE+Dice losses.
  - `utils/`: Clinical metrics, FLOP profiling, and size analysis.
  - `runner_models.py`: Unified model factory.
- `udiat_eval/`: Per-image zero-shot evaluation logs for all models on UDIAT ($N=163$).
- `reproducibility/`: Duplicate detection pairs and exact 5-fold cluster splits.
- `audit_numbers.py`: Automated audit verification runner.
- `audit_paper_numbers_directory.py`: Audit verification for all paper numbers files.
- `requirements.txt`: Python dependencies.
- `SCALE_Former_All_Results_Comprehensive_Report.pdf`: Comprehensive PDF research report.

---

### Reproducibility: How to Run
1. **Interactive Master Notebook:**
   Launch Jupyter Notebook or Jupyter Lab and open `notebooks/scale_former_master_submission.ipynb`. Run all cells to execute the pipeline.
2. **Automated Verification:**
   Run the automated audit script to verify that all headline numbers match the raw logs with zero discrepancy:
   ```bash
   python audit_numbers.py
   python audit_paper_numbers_directory.py
   ```
"""

with open(os.path.join(WORKSPACE, "README_SUBMISSION.md"), 'w', encoding='utf-8') as f:
    f.write(readme_submission)

# 2. Write requirements.txt
requirements_txt = """torch>=2.1.0
torchvision>=0.16.0
timm>=0.9.12
albumentations>=1.3.1
scikit-learn>=1.3.0
scipy>=1.11.0
numpy>=1.24.0
pandas>=2.0.0
Pillow>=9.5.0
matplotlib>=3.7.0
thop>=0.1.1.post2209072238
"""
with open(os.path.join(WORKSPACE, "requirements.txt"), 'w', encoding='utf-8') as f:
    f.write(requirements_txt)

print("Building unzipped submission folder at:", SUBMISSION_DIR)

# Subdirectories in submission folder
sub_dirs = {
    'notebooks': os.path.join(SUBMISSION_DIR, "notebooks"),
    'paper_numbers': os.path.join(SUBMISSION_DIR, "paper_numbers"),
    'tables': os.path.join(SUBMISSION_DIR, "tables"),
    'figures': os.path.join(SUBMISSION_DIR, "figures"),
    'src': os.path.join(SUBMISSION_DIR, "src"),
    'udiat_eval': os.path.join(SUBMISSION_DIR, "udiat_eval"),
    'reproducibility': os.path.join(SUBMISSION_DIR, "reproducibility"),
    'checkpoints': os.path.join(SUBMISSION_DIR, "checkpoints")
}
for d in sub_dirs.values():
    os.makedirs(d, exist_ok=True)

# Copy notebook
shutil.copy2(os.path.join(WORKSPACE, "scale_former_master_submission.ipynb"), os.path.join(sub_dirs['notebooks'], "scale_former_master_submission.ipynb"))
shutil.copy2(os.path.join(WORKSPACE, "scale_former_master_submission.ipynb"), os.path.join(DOCS_DIR, "scale_former_master_submission.ipynb"))

# Copy paper numbers
for f in os.listdir(os.path.join(WORKSPACE, "results", "paper_numbers")):
    shutil.copy2(os.path.join(WORKSPACE, "results", "paper_numbers", f), os.path.join(sub_dirs['paper_numbers'], f))

# Copy tables
for f in os.listdir(os.path.join(WORKSPACE, "results", "tables")):
    shutil.copy2(os.path.join(WORKSPACE, "results", "tables", f), os.path.join(sub_dirs['tables'], f))

# Copy figures
for f in os.listdir(os.path.join(WORKSPACE, "results", "figures")):
    shutil.copy2(os.path.join(WORKSPACE, "results", "figures", f), os.path.join(sub_dirs['figures'], f))

# Copy udiat_eval
if os.path.exists(os.path.join(WORKSPACE, "results", "udiat_eval")):
    for f in os.listdir(os.path.join(WORKSPACE, "results", "udiat_eval")):
        shutil.copy2(os.path.join(WORKSPACE, "results", "udiat_eval", f), os.path.join(sub_dirs['udiat_eval'], f))

# Copy reproducibility
repro_src = os.path.join(WORKSPACE, "results3", "reproducibility")
if os.path.exists(repro_src):
    for f in os.listdir(repro_src):
        shutil.copy2(os.path.join(repro_src, f), os.path.join(sub_dirs['reproducibility'], f))

# Copy checkpoints (best models)
for ckpt in ['scale_former_best.pth', 'cmunext_best.pth']:
    p = os.path.join(WORKSPACE, "results", "checkpoints", ckpt)
    if os.path.exists(p):
        shutil.copy2(p, os.path.join(sub_dirs['checkpoints'], ckpt))

# Copy src folders
for src_mod in ['models', 'losses', 'utils', 'configs']:
    p_src = os.path.join(WORKSPACE, src_mod)
    p_dst = os.path.join(sub_dirs['src'], src_mod)
    if os.path.exists(p_src):
        shutil.copytree(p_src, p_dst, dirs_exist_ok=True)

# Copy python scripts into src
for sc in ['runner_models.py', 'train.py', 'evaluate.py', 'cross_validate.py', 'audit_numbers.py', 'audit_paper_numbers_directory.py', 'generate_paper_numbers_suite.py']:
    p_sc = os.path.join(WORKSPACE, sc)
    if os.path.exists(p_sc):
        shutil.copy2(p_sc, os.path.join(sub_dirs['src'], sc))
        shutil.copy2(p_sc, os.path.join(SUBMISSION_DIR, sc))

# Copy README, requirements, and PDF report
shutil.copy2(os.path.join(WORKSPACE, "README_SUBMISSION.md"), os.path.join(SUBMISSION_DIR, "README.md"))
shutil.copy2(os.path.join(WORKSPACE, "requirements.txt"), os.path.join(SUBMISSION_DIR, "requirements.txt"))

pdf_src = os.path.join(DOCS_DIR, "SCALE_Former_All_Results_Comprehensive_Report.pdf")
if os.path.exists(pdf_src):
    shutil.copy2(pdf_src, os.path.join(SUBMISSION_DIR, "SCALE_Former_All_Results_Comprehensive_Report.pdf"))

print("Unzipped folder populated successfully.")

# 3. Create ZIP package
print(f"Creating ZIP archive: {ZIP_NAME} ...")
with zipfile.ZipFile(ZIP_WORKSPACE, 'w', zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk(SUBMISSION_DIR):
        for file in files:
            full_path = os.path.join(root, file)
            rel_path = os.path.relpath(full_path, SUBMISSION_DIR)
            zf.write(full_path, rel_path)

shutil.copy2(ZIP_WORKSPACE, ZIP_DOCS)
zip_size = os.path.getsize(ZIP_DOCS)
print(f"ZIP package created successfully!")
print(f"Location 1: {ZIP_WORKSPACE} ({zip_size:,} bytes, {zip_size/(1024*1024):.2f} MB)")
print(f"Location 2: {ZIP_DOCS} ({zip_size:,} bytes, {zip_size/(1024*1024):.2f} MB)")
