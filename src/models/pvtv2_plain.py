import torch
import torch.nn as nn
import torch.nn.functional as F

class PlainDecoderStage(nn.Module):
    """
    Plain decoder stage for PVTv2 ablation:
    Bilinear upsample + Concat skip + Linear/Conv fusion + standard 3x3 Conv block.
    No SATPA, no FiLM, no size head conditioning.
    """
    def __init__(self, in_channels=64, skip_channels=64, out_channels=64):
        super().__init__()
        self.has_skip = skip_channels > 0
        total_in = in_channels + skip_channels if self.has_skip else in_channels
        self.block = nn.Sequential(
            nn.Conv2d(total_in, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip=None):
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.block(x)

class PVTv2Plain(nn.Module):
    """
    Ablation baseline: Pretrained PVTv2-B1 Encoder + Plain simple decoder.
    Isolates the effect of SCALE-Former's novel modules (SATPA, FiLM, size-aware loss)
    from the effect of PVTv2 pretraining alone.
    """
    def __init__(self, in_channels=3, num_classes=1, pretrained=True, decoder_dim=64):
        super().__init__()
        self.num_classes = num_classes
        self.decoder_dim = decoder_dim

        # Encoder
        self.encoder = None
        self._init_encoder(pretrained=pretrained)

        enc_dims = [64, 128, 320, 512]
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, decoder_dim, kernel_size=1),
                nn.BatchNorm2d(decoder_dim),
                nn.ReLU(inplace=True)
            ) for dim in enc_dims
        ])

        # Plain decoder stages
        self.dec0 = PlainDecoderStage(in_channels=decoder_dim, skip_channels=0, out_channels=decoder_dim)
        self.dec1 = PlainDecoderStage(in_channels=decoder_dim, skip_channels=decoder_dim, out_channels=decoder_dim)
        self.dec2 = PlainDecoderStage(in_channels=decoder_dim, skip_channels=decoder_dim, out_channels=decoder_dim)
        self.dec3 = PlainDecoderStage(in_channels=decoder_dim, skip_channels=decoder_dim, out_channels=decoder_dim)

        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(decoder_dim, decoder_dim // 2, kernel_size=4, stride=4),
            nn.BatchNorm2d(decoder_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_dim // 2, num_classes, kernel_size=1)
        )

    def _init_encoder(self, pretrained=True):
        try:
            import timm
            self.encoder = timm.create_model(
                'pvt_v2_b1',
                pretrained=pretrained,
                features_only=True,
                in_chans=3
            )
        except Exception:
            from .pvtv2_backbone import PVTv2B1
            self.encoder = PVTv2B1(in_chans=3)

    def forward(self, x):
        feats = self.encoder(x)
        proj_feats = [proj(f) for f, proj in zip(feats, self.projections)]
        f4, f8, f16, f32 = proj_feats

        d0 = self.dec0(f32)
        d1 = self.dec1(d0, f16)
        d2 = self.dec2(d1, f8)
        d3 = self.dec3(d2, f4)

        logits = self.final_up(d3)
        return {'logits': logits}
