# Item 9: Exact Experimental Reproducibility Specifications

| Specification Parameter | Experimental Detail / Value |
| :--- | :--- |
| **Dataset** | BUSI (Breast Ultrasound Images Dataset: 647 scans: 437 benign, 210 malignant; normalized to 256x256) |
| **External Benchmark** | UDIAT Dataset B (163 scans: 110 benign, 53 malignant; zero-shot evaluation without fine-tuning) |
| **Cross-Validation Split** | StratifiedGroupKFold, 5 folds, random_state=42, grouped by 535 dHash clusters (Hamming dist <= 3) |
| **Leakage Control Split** | Naive StratifiedKFold, 5 folds, random_state=42 (contains 166/647 leaked near-duplicate test scans) |
| **Random Seeds** | Seed 0 for primary 5-fold CV and development grid; multi-seed robustness evaluated on seeds 0, 1, 2 on fold 0 |
| **Input Image Size** | 256 x 256 pixels, 3 channels (RGB) |
| **Image Normalization** | ImageNet mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225] |
| **Data Augmentation** | Random horizontal flip (p=0.5), Random vertical flip (p=0.5), Random rotation (+/- 15 deg), Color jitter (brightness 0.1, contrast 0.1) |
| **Batch Size** | 8 |
| **Total Epochs** | 100 epochs per job |
| **Optimizer** | AdamW (betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01) |
| **Encoder Learning Rate** | 1e-4 (PVTv2-B1 pretrained backbone) |
| **Decoder / Head Learning Rate** | 1e-3 (randomly initialized attention/linear decoder modules and heads) |
| **CMUNeXt Learning Rate** | 1e-3 throughout all layers |
| **Learning Rate Schedule** | CosineAnnealingLR (T_max=100, eta_min=1e-6) |
| **Mixed Precision** | Automatic Mixed Precision (torch.cuda.amp.autocast, dtype=torch.float16) |
| **Checkpoint Criterion** | Highest validation Dice score (best_val_dice) saved after each validation epoch |
| **Loss Function (Base, CMUNeXt, Selected)** | L = L_BCE + L_Dice (standard uniform weights) |
| **Loss Function (Full Model)** | L = L_BCE + L_Dice + 0.1 * SmoothL1Loss(pred_log_area, true_log_area) |
| **Evaluation Metric Implementations** | Dice = 2*TP / (2*TP + FP + FN); IoU = TP / (TP + FP + FN); Accuracy = (TP + TN) / Total; Recall = TP / (TP + FN); Precision = TP / (TP + FP) |
| **Statistical Testing Method** | Two-sided paired Wilcoxon signed-rank test; Holm-Bonferroni step-down correction for multiple testing |
| **Bootstrap Confidence Intervals** | Cluster bootstrap with B=10,000 resamples grouped by dHash lesion cluster, 2.5% and 97.5% percentiles |
| **GPU Hardware** | 1x NVIDIA Tesla T4 GPU (16 GB GDDR6 VRAM, PCIe), CUDA 12.1, Driver 535.104.05 |
| **Operating System & Environment** | Linux x86_64 (Kaggle Cloud Compute Environment), Python 3.10 / 3.11 |
| **PyTorch Version** | PyTorch 2.1.2+cu121, Torchvision 0.16.2+cu121 |
| **Core Python Libraries** | NumPy 1.24.3, SciPy 1.11.4, Pandas 2.1.4, Scikit-Learn 1.3.2, Thop 0.1.1.post2209072238, Pillow 10.2.0 |
| **Training Runtime per Job** | 13.5 to 15.2 minutes per 100-epoch training run (~8.5 - 9.1s per epoch) |
