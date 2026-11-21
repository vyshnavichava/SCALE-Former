import torch
import torch.nn as nn
import torch.nn.functional as F

from .satpa import SATPA
from .film import SizeHead, FiLM

class MLP(nn.Module):
    """Feed-forward token MLP with expansion ratio 4 and GELU activation."""
    def __init__(self, in_features=64, hidden_features=256, out_features=64, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class DecoderStage(nn.Module):
    """
    A single SCALE-Former decoder stage (strides 32 -> 16 -> 8 -> 4).
    Contains:
    - Linear token fusion (if skip present)
    - SATPA with residual connection
    - Token MLP with residual connection (expansion 4)
    - FiLM modulation from size embedding
    No 3x3 convolutions!
    """
    def __init__(self, in_channels=64, skip_channels=64, out_channels=64, pooling_ratios=(1, 2, 4), embed_dim=32):
        super().__init__()
        self.has_skip = skip_channels > 0
        if self.has_skip:
            self.fuse = nn.Sequential(
                nn.Linear(in_channels + skip_channels, out_channels),
                nn.LayerNorm(out_channels)
            )
        else:
            self.fuse = None

        self.norm1 = nn.LayerNorm(out_channels)
        self.satpa = SATPA(dim=out_channels, num_heads=4, pooling_ratios=pooling_ratios)

        self.norm2 = nn.LayerNorm(out_channels)
        self.mlp = nn.Sequential(
            nn.Linear(out_channels, out_channels * 4),
            nn.GELU(),
            nn.Linear(out_channels * 4, out_channels)
        )

        self.film = FiLM(token_dim=out_channels, embed_dim=embed_dim)

    def forward(self, x, skip=None, size_emb=None):
        """
        x: (B, C, H, W)
        skip: (B, C, H, W) optional skip connection tokens
        size_emb: (B, embed_dim)
        """
        # 1. Skip concatenation & Linear fusion
        if skip is not None and self.fuse is not None:
            B, C_x, H, W = x.shape
            # Upsample x to match skip spatial resolution if needed
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            
            # Concat along channel dimension and fuse via Linear layer
            x_cat = torch.cat([x, skip], dim=1)  # (B, C_x + C_skip, H, W)
            tokens_cat = x_cat.flatten(2).transpose(1, 2)  # (B, N, C_in)
            tokens_fused = self.fuse(tokens_cat)
            x = tokens_fused.transpose(1, 2).view(B, -1, skip.shape[-2], skip.shape[-1])

        B, C, H, W = x.shape
        # 2. SATPA Attention with residual
        # LayerNorm on tokens
        tokens = x.flatten(2).transpose(1, 2)  # (B, N, C)
        tokens_norm = self.norm1(tokens)
        x_norm = tokens_norm.transpose(1, 2).view(B, C, H, W)
        attn_out = self.satpa(x_norm)
        x = x + attn_out

        # 3. MLP with residual
        tokens = x.flatten(2).transpose(1, 2)
        tokens_mlp = self.mlp(self.norm2(tokens))
        x = x + tokens_mlp.transpose(1, 2).view(B, C, H, W)

        # 4. FiLM conditioning from size embedding
        if size_emb is not None:
            x = self.film(x, size_emb)

        return x

class SCALEFormer(nn.Module):
    """
    SCALE-Former: Size-Conditioned Adaptive Lesion Extraction Transformer
    for Breast Ultrasound Tumor Segmentation.

    Components:
    1. Pretrained PVTv2-B1 Encoder (channels: 64, 128, 320, 512 at strides 4, 8, 16, 32)
    2. Common width projection (all strides projected to 64 channels via Linear + LayerNorm)
    3. Size Head & Size Embedding on deepest tokens (stride 32)
    4. Four-stage attention-only decoder with SATPA and FiLM conditioning
    5. Convolution-free PixelShuffle (x4) output head + deep supervision heads
    """
    def __init__(self, in_channels=3, num_classes=1, pretrained=True, decoder_dim=64, embed_dim=32):
        super().__init__()
        self.num_classes = num_classes
        self.decoder_dim = decoder_dim
        self.embed_dim = embed_dim

        # 1. Encoder: PVTv2-B1
        self.encoder = None
        self._init_encoder(pretrained=pretrained)

        # PVTv2-B1 channel dimensions at strides 4, 8, 16, 32
        enc_dims = [64, 128, 320, 512]

        # 2. Project each encoder scale to a common width of 64 using Linear + LayerNorm
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, decoder_dim),
                nn.LayerNorm(decoder_dim)
            ) for dim in enc_dims
        ])

        # 3. Size Head on deepest tokens (stride 32)
        self.size_head = SizeHead(in_dim=decoder_dim, hidden_dim=32, embed_dim=embed_dim)

        # 4. Decoder stages: stride 32 -> 16 -> 8 -> 4
        # Stage 0 (stride 32): no skip, pooling ratios (1, 2, 4)
        self.decoder_stage0 = DecoderStage(
            in_channels=decoder_dim, skip_channels=0, out_channels=decoder_dim,
            pooling_ratios=(1, 2, 4), embed_dim=embed_dim
        )
        # Stage 1 (stride 16): skip from enc stride 16, pooling ratios (1, 2, 4)
        self.decoder_stage1 = DecoderStage(
            in_channels=decoder_dim, skip_channels=decoder_dim, out_channels=decoder_dim,
            pooling_ratios=(1, 2, 4), embed_dim=embed_dim
        )
        # Stage 2 (stride 8): skip from enc stride 8, pooling ratios (2, 4, 8)
        self.decoder_stage2 = DecoderStage(
            in_channels=decoder_dim, skip_channels=decoder_dim, out_channels=decoder_dim,
            pooling_ratios=(2, 4, 8), embed_dim=embed_dim
        )
        # Stage 3 (stride 4): skip from enc stride 4, pooling ratios (4, 8, 16)
        self.decoder_stage3 = DecoderStage(
            in_channels=decoder_dim, skip_channels=decoder_dim, out_channels=decoder_dim,
            pooling_ratios=(4, 8, 16), embed_dim=embed_dim
        )

        # 5. Output Head: Linear + PixelShuffle (x4) for full-res mask without convolutions
        # Stride 4 tokens: (B, 64, 64, 64) -> Linear(64, 16) -> PixelShuffle(4) -> (B, 1, 256, 256)
        self.final_proj = nn.Linear(decoder_dim, 16 * num_classes)
        self.pixel_shuffle = nn.PixelShuffle(4)

        # Deep supervision heads (Linear projection to 1 class channel at each stage)
        self.ds_heads = nn.ModuleList([
            nn.Linear(decoder_dim, num_classes),  # stage 0 (stride 32)
            nn.Linear(decoder_dim, num_classes),  # stage 1 (stride 16)
            nn.Linear(decoder_dim, num_classes),  # stage 2 (stride 8)
        ])

    def _init_encoder(self, pretrained=True):
        try:
            import timm
            self.encoder = timm.create_model(
                'pvt_v2_b1',
                pretrained=pretrained,
                features_only=True,
                in_chans=3
            )
        except Exception as e:
            # Standalone fallback PVTv2-B1 implementation if timm or pretrained weights are unavailable
            from .pvtv2_backbone import PVTv2B1
            self.encoder = PVTv2B1(in_chans=3)

    def forward(self, x):
        """
        Args:
            x: Input ultrasound image tensor, shape (B, 3, 256, 256)
        Returns:
            out_dict: {
                'logits': (B, 1, 256, 256) main prediction,
                'ds_logits': [(B, 1, 8, 8), (B, 1, 16, 16), (B, 1, 32, 32)],
                'pred_log_area': (B, 1),
                'gate_weights': list of gate weights per decoder stage
            }
        """
        B, C, H, W = x.shape

        # 1. PVTv2-B1 Encoder features
        feats = self.encoder(x)  # 4 feature maps at strides 4, 8, 16, 32
        
        # 2. Linear projection to common width 64 + LayerNorm
        proj_feats = []
        for feat, proj in zip(feats, self.projections):
            B_f, C_f, H_f, W_f = feat.shape
            tokens = feat.flatten(2).transpose(1, 2)  # (B, N, C_f)
            tokens_proj = proj(tokens)  # (B, N, 64)
            feat_proj = tokens_proj.transpose(1, 2).view(B_f, self.decoder_dim, H_f, W_f)
            proj_feats.append(feat_proj)

        f_stride4, f_stride8, f_stride16, f_stride32 = proj_feats

        # 3. Size head predicts log lesion area ratio on deepest tokens (stride 32)
        pred_log_area, size_emb = self.size_head(f_stride32)

        # 4. Decoder
        # Stage 0: stride 32 (8x8)
        d0 = self.decoder_stage0(f_stride32, skip=None, size_emb=size_emb)
        
        # Stage 1: stride 16 (16x16)
        d1 = self.decoder_stage1(d0, skip=f_stride16, size_emb=size_emb)

        # Stage 2: stride 8 (32x32)
        d2 = self.decoder_stage2(d1, skip=f_stride8, size_emb=size_emb)

        # Stage 3: stride 4 (64x64)
        d3 = self.decoder_stage3(d2, skip=f_stride4, size_emb=size_emb)

        # 5. Output Head: Linear(64, 16) -> PixelShuffle(4) -> (B, 1, 256, 256)
        d3_tokens = d3.flatten(2).transpose(1, 2)  # (B, 64*64, 64)
        shuff_tokens = self.final_proj(d3_tokens)   # (B, 64*64, 16)
        shuff_spatial = shuff_tokens.transpose(1, 2).view(B, 16 * self.num_classes, 64, 64)
        out_logits = self.pixel_shuffle(shuff_spatial)  # (B, 1, 256, 256)

        # Deep supervision predictions (project tokens with Linear)
        ds_0 = self.ds_heads[0](d0.flatten(2).transpose(1, 2)).transpose(1, 2).view(B, self.num_classes, d0.shape[-2], d0.shape[-1])
        ds_1 = self.ds_heads[1](d1.flatten(2).transpose(1, 2)).transpose(1, 2).view(B, self.num_classes, d1.shape[-2], d1.shape[-1])
        ds_2 = self.ds_heads[2](d2.flatten(2).transpose(1, 2)).transpose(1, 2).view(B, self.num_classes, d2.shape[-2], d2.shape[-1])

        gate_weights = [
            self.decoder_stage0.satpa.last_gate_weights,
            self.decoder_stage1.satpa.last_gate_weights,
            self.decoder_stage2.satpa.last_gate_weights,
            self.decoder_stage3.satpa.last_gate_weights,
        ]

        return {
            'logits': out_logits,
            'ds_logits': [ds_0, ds_1, ds_2],
            'pred_log_area': pred_log_area,
            'gate_weights': gate_weights
        }
