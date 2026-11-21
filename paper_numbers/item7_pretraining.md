# Item 7: Pretraining and Architectural Specifications

| Model Architecture | ImageNet Pretrained? | Pretrained Weights Source | Encoder Architecture | Decoder Architecture | Parameters (M) |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **SCALE-Former (Selected)** | Yes (ImageNet-1k) | Official PVTv2 release (`pvt_v2_b1.pth`), Timm library | PVTv2-B1 (Overlapping Patch Embedding, Linear SRA, depths [2, 2, 2, 2], dims [64, 128, 320, 512]) | Fixed 3-ratio SATPA (pooling 1/1, 1/2, 1/3 with uniform 1/3 gate weights), linear projection, standard BCE+Dice loss | 14.08 |
| **SCALE-Former (Full)** | Yes (ImageNet-1k) | Official PVTv2 release (`pvt_v2_b1.pth`), Timm library | PVTv2-B1 (depths [2, 2, 2, 2], dims [64, 128, 320, 512]) | Learned SATPA (softmax gating), auxiliary size prediction head (FiLM feature modulation), size-aware weighted loss | 14.09 |
| **PVTv2-Plain Base (Control)** | Yes (ImageNet-1k) | Official PVTv2 release (`pvt_v2_b1.pth`), Timm library | PVTv2-B1 (depths [2, 2, 2, 2], dims [64, 128, 320, 512]) | Plain Multi-Scale Feature Aggregation (Linear channel projection to 128, bilinear upsampling, concatenation, 1x1 conv segmentation head; no SATPA, no size head, standard BCE+Dice loss) | 13.99 |
| **Official CMUNeXt** | No (Trained from scratch / Random Init) | Random initialization (Kaiming normal / Xavier) as published by authors (Chen et al., IEEE TMI 2024) | Inverted Residual ConvBlock (depthwise separable convolution + shift operations, channels [32, 64, 128, 256]) | Mirror inverted residual convolutional decoder with skip connections | 5.52 (instantiated) / 3.15 (core) |

### Critical Scientific Attribution:
- All three transformer models (**SCALE-Former Selected**, **SCALE-Former Full**, and **PVTv2-Plain Base**) share the exact identical ImageNet-1k pretrained PVTv2-B1 encoder weights (`pvt_v2_b1.pth`, 13.1M parameters).
- **Official CMUNeXt** does not use ImageNet pretraining, following the official publication protocol of Chen et al. (IEEE TMI 2024) where medical segmentation CNNs are trained from scratch.
- The strong baseline performance of **PVTv2-Plain Base (Control)** (80.60% 5-fold CV Dice) proves that the pretraining advantage of PVTv2 accounts for the major portion of segmentation accuracy over scratch-trained baselines.
