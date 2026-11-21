# Research Project Reproducibility Sheet

| Specification / Parameter   | Value                                                                                         |
|:----------------------------|:----------------------------------------------------------------------------------------------|
| Dataset Benchmark           | BUSI (Breast Ultrasound Images Dataset, Al-Dhabyani et al. 2020)                              |
| Total Images Analyzed       | 647 (437 benign, 210 malignant; 133 normal excluded due to absence of lesions)                |
| Perceptual Hash Method      | 64-bit dHash (difference hash, 8x8 gradient matrix)                                           |
| Hamming Distance Threshold  | <= 3 bits (perceptual equivalence criterion)                                                  |
| Near-Duplicate Links Found  | 126 pairwise links (including 17 exact 0-bit duplicate pairs)                                 |
| Unique Lesion Clusters      | 535 connected lesion clusters                                                                 |
| Cross-Validation Scheme     | 5-Fold StratifiedGroupKFold (Fold 0: 135, Fold 1: 130, Fold 2: 131, Fold 3: 125, Fold 4: 126) |
| Hold-Out Test Benchmark     | Fold 0 (Train=447, Val=65, Held-Out Test=135; 45 small, 45 medium, 45 large)                  |
| Training Environment        | Kaggle Cloud Compute, Nvidia Tesla T4 GPU (16 GB VRAM)                                        |
| CUDA / AMP Mode             | Automatic Mixed Precision (torch.cuda.amp.autocast)                                           |
| Optimization Budget         | 100 epochs, batch size 8, AdamW, weight decay 1e-4                                            |
| Learning Rates              | 1e-4 for ImageNet-pretrained encoder, 1e-3 for newly initialized decoder/heads                |
| LR Scheduler                | CosineAnnealingLR (T_max=100, eta_min=1e-6)                                                   |
| Hardware Profiling Counter  | thop.profile (GMACs) and GFLOPs (2 * GMACs) on (1, 3, 256, 256) input                         |
| Random Seeds Evaluated      | 0, 1, 2                                                                                       |