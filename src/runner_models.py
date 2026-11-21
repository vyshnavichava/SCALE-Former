import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np

# Architecture Definitions: SATPA, FiLM, SizeHead, SCALEFormer, PVTv2Plain, CMUNeXt

class SATPA(nn.Module):
    def __init__(self, dim=64, num_heads=4, pooling_ratios=(1, 2, 4), qkv_bias=True, fixed_gate=False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.pooling_ratios = pooling_ratios
        self.fixed_gate = fixed_gate
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.out_proj = nn.Linear(dim, dim)
        if not fixed_gate and len(pooling_ratios) > 1:
            self.gate = nn.Sequential(
                nn.Linear(dim, dim // 2),
                nn.GELU(),
                nn.Linear(dim // 2, len(pooling_ratios)),
                nn.Softmax(dim=-1)
            )
        else:
            self.gate = None
        self.last_gate_weights = None

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        tokens = x.flatten(2).transpose(1, 2)
        q = self.q_proj(tokens).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        pooled_outputs = []
        for r in self.pooling_ratios:
            x_pool = x if r == 1 else F.avg_pool2d(x, kernel_size=r, stride=r)
            N_p = x_pool.shape[2] * x_pool.shape[3]
            tokens_p = x_pool.flatten(2).transpose(1, 2)
            k = self.k_proj(tokens_p).reshape(B, N_p, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            v = self.v_proj(tokens_p).reshape(B, N_p, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            out_r = (attn @ v).permute(0, 2, 1, 3).reshape(B, N, C)
            pooled_outputs.append(out_r)

        if len(self.pooling_ratios) == 1:
            out = pooled_outputs[0]
            self.last_gate_weights = torch.ones(B, 1, device=x.device)
        else:
            pooled_stacked = torch.stack(pooled_outputs, dim=-1)
            if self.gate is not None:
                global_context = tokens.mean(dim=1)
                gate_weights = self.gate(global_context)
            else:
                gate_weights = torch.full((B, len(self.pooling_ratios)), 1.0 / len(self.pooling_ratios), device=x.device)
            self.last_gate_weights = gate_weights.detach()
            g_expanded = gate_weights.unsqueeze(1).unsqueeze(2)
            out = (pooled_stacked * g_expanded).sum(dim=-1)

        return self.out_proj(out).transpose(1, 2).view(B, C, H, W)

class FiLM(nn.Module):
    def __init__(self, token_dim=64, embed_dim=32):
        super().__init__()
        self.generator = nn.Linear(embed_dim, token_dim * 2)
        nn.init.zeros_(self.generator.weight)
        nn.init.zeros_(self.generator.bias)

    def forward(self, x, embed):
        mod = self.generator(embed)
        gamma, beta = torch.chunk(mod, 2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return (1.0 + gamma) * x + beta

class IdentityFilm(nn.Module):
    def forward(self, x, embed=None):
        return x

class SizeHead(nn.Module):
    def __init__(self, in_features=64, embed_dim=32):
        super().__init__()
        self.regressor = nn.Sequential(nn.Linear(in_features, 64), nn.GELU(), nn.Linear(64, 1))
        self.embedding = nn.Sequential(nn.Linear(1, embed_dim), nn.GELU(), nn.Linear(embed_dim, embed_dim))

    def forward(self, tokens_s32):
        pooled = tokens_s32.mean(dim=1)
        pred_log_area = self.regressor(pooled)
        size_embed = self.embedding(pred_log_area)
        return pred_log_area, size_embed

class DecoderStage(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, pooling_ratios=(1, 2, 4), embed_dim=32, fixed_gate=False):
        super().__init__()
        self.satpa = SATPA(dim=in_channels, pooling_ratios=pooling_ratios, fixed_gate=fixed_gate)
        self.film = FiLM(token_dim=in_channels, embed_dim=embed_dim)
        total_in = in_channels + skip_channels
        self.fuse = nn.Sequential(
            nn.Conv2d(total_in, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip=None, embed=None):
        x = self.satpa(x)
        if embed is not None:
            x = self.film(x, embed)
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.fuse(x)

class SCALEFormer(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, pretrained=True, decoder_dim=64, embed_dim=32, fixed_satpa_ratio=None, fixed_gate=False):
        super().__init__()
        self.encoder = timm.create_model('pvt_v2_b1', pretrained=pretrained, features_only=True, in_chans=in_channels)
        enc_dims = [64, 128, 320, 512]
        self.projections = nn.ModuleList([nn.Sequential(nn.Conv2d(d, decoder_dim, 1), nn.BatchNorm2d(decoder_dim), nn.ReLU(inplace=True)) for d in enc_dims])
        self.size_head = SizeHead(in_features=decoder_dim, embed_dim=embed_dim)
        
        pr0 = (fixed_satpa_ratio,) if fixed_satpa_ratio else (1, 2, 4)
        pr1 = (fixed_satpa_ratio,) if fixed_satpa_ratio else (1, 2, 4)
        pr2 = (fixed_satpa_ratio,) if fixed_satpa_ratio else (2, 4, 8)
        pr3 = (fixed_satpa_ratio,) if fixed_satpa_ratio else (4, 8, 16)
        
        self.decoder_stage0 = DecoderStage(decoder_dim, 0, decoder_dim, pr0, embed_dim, fixed_gate)
        self.decoder_stage1 = DecoderStage(decoder_dim, decoder_dim, decoder_dim, pr1, embed_dim, fixed_gate)
        self.decoder_stage2 = DecoderStage(decoder_dim, decoder_dim, decoder_dim, pr2, embed_dim, fixed_gate)
        self.decoder_stage3 = DecoderStage(decoder_dim, decoder_dim, decoder_dim, pr3, embed_dim, fixed_gate)
        
        self.ds2 = nn.Conv2d(decoder_dim, num_classes, 1)
        self.ds1 = nn.Conv2d(decoder_dim, num_classes, 1)
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(decoder_dim, decoder_dim // 2, kernel_size=4, stride=4),
            nn.BatchNorm2d(decoder_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_dim // 2, num_classes, 1)
        )

    def forward(self, x):
        H, W = x.shape[-2:]
        feats = self.encoder(x)
        proj_feats = [p(f) for f, p in zip(feats, self.projections)]
        f4, f8, f16, f32 = proj_feats
        
        tokens_s32 = f32.flatten(2).transpose(1, 2)
        pred_log_area, size_embed = self.size_head(tokens_s32)
        
        d0 = self.decoder_stage0(f32, None, size_embed)
        d1 = self.decoder_stage1(d0, f16, size_embed)
        d2 = self.decoder_stage2(d1, f8, size_embed)
        d3 = self.decoder_stage3(d2, f4, size_embed)
        
        out_logits = self.final_up(d3)
        ds2_logits = F.interpolate(self.ds2(d2), size=(H, W), mode='bilinear', align_corners=False)
        ds1_logits = F.interpolate(self.ds1(d1), size=(H, W), mode='bilinear', align_corners=False)
        
        return {
            'logits': out_logits,
            'ds_logits': [ds2_logits, ds1_logits],
            'pred_log_area': pred_log_area
        }

class PlainDecoderStage(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        total_in = in_channels + skip_channels
        self.fuse = nn.Sequential(
            nn.Conv2d(total_in, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x, skip=None):
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.fuse(x)

class PVTv2Plain(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, pretrained=True, decoder_dim=64):
        super().__init__()
        self.encoder = timm.create_model('pvt_v2_b1', pretrained=pretrained, features_only=True, in_chans=in_channels)
        enc_dims = [64, 128, 320, 512]
        self.projections = nn.ModuleList([nn.Sequential(nn.Conv2d(d, decoder_dim, 1), nn.BatchNorm2d(decoder_dim), nn.ReLU(inplace=True)) for d in enc_dims])
        self.dec0 = PlainDecoderStage(decoder_dim, 0, decoder_dim)
        self.dec1 = PlainDecoderStage(decoder_dim, decoder_dim, decoder_dim)
        self.dec2 = PlainDecoderStage(decoder_dim, decoder_dim, decoder_dim)
        self.dec3 = PlainDecoderStage(decoder_dim, decoder_dim, decoder_dim)
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(decoder_dim, decoder_dim // 2, kernel_size=4, stride=4),
            nn.BatchNorm2d(decoder_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_dim // 2, num_classes, 1)
        )
    def forward(self, x):
        feats = self.encoder(x)
        proj_feats = [p(f) for f, p in zip(feats, self.projections)]
        f4, f8, f16, f32 = proj_feats
        d0 = self.dec0(f32)
        d1 = self.dec1(d0, f16)
        d2 = self.dec2(d1, f8)
        d3 = self.dec3(d2, f4)
        return self.final_up(d3)

# Official CMUNeXt implementation
class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
    def forward(self, x): return self.fn(x) + x

class CMUNeXtBlock(nn.Module):
    def __init__(self, ch_in, ch_out, depth=1, k=3):
        super().__init__()
        self.block = nn.Sequential(*[
            nn.Sequential(
                Residual(nn.Sequential(
                    nn.Conv2d(ch_in, ch_in, kernel_size=(k, k), groups=ch_in, padding=(k // 2, k // 2)),
                    nn.GELU(),
                    nn.BatchNorm2d(ch_in)
                )),
                nn.Conv2d(ch_in, ch_in * 4, kernel_size=1),
                nn.GELU(),
                nn.BatchNorm2d(ch_in * 4),
                nn.Conv2d(ch_in * 4, ch_in, kernel_size=1),
                nn.GELU(),
                nn.BatchNorm2d(ch_in)
            ) for _ in range(depth)
        ])
        self.up = nn.Sequential(nn.Conv2d(ch_in, ch_out, kernel_size=3, padding=1), nn.BatchNorm2d(ch_out), nn.ReLU(inplace=True))
    def forward(self, x): return self.up(self.block(x))

class CMUNeXt(nn.Module):
    def __init__(self, input_channel=3, num_classes=1, dims=[16, 32, 128, 160, 256], depths=[1, 1, 1, 3, 1], kernels=[3, 3, 7, 7, 7]):
        super().__init__()
        self.Maxpool = nn.MaxPool2d(2, 2)
        self.stem = nn.Sequential(nn.Conv2d(input_channel, dims[0], 3, padding=1), nn.BatchNorm2d(dims[0]), nn.GELU())
        self.stage1 = nn.Sequential(*[CMUNeXtBlock(dims[0], dims[0], k=kernels[0]) for _ in range(depths[0])])
        self.down1 = nn.Sequential(nn.Conv2d(dims[0], dims[1], 2, stride=2), nn.BatchNorm2d(dims[1]))
        self.stage2 = nn.Sequential(*[CMUNeXtBlock(dims[1], dims[1], k=kernels[1]) for _ in range(depths[1])])
        self.down2 = nn.Sequential(nn.Conv2d(dims[1], dims[2], 2, stride=2), nn.BatchNorm2d(dims[2]))
        self.stage3 = nn.Sequential(*[CMUNeXtBlock(dims[2], dims[2], k=kernels[2]) for _ in range(depths[2])])
        self.down3 = nn.Sequential(nn.Conv2d(dims[2], dims[3], 2, stride=2), nn.BatchNorm2d(dims[3]))
        self.stage4 = nn.Sequential(*[CMUNeXtBlock(dims[3], dims[3], k=kernels[3]) for _ in range(depths[3])])
        self.down4 = nn.Sequential(nn.Conv2d(dims[3], dims[4], 2, stride=2), nn.BatchNorm2d(dims[4]))
        self.stage5 = nn.Sequential(*[CMUNeXtBlock(dims[4], dims[4], k=kernels[4]) for _ in range(depths[4])])

        self.up4 = nn.ConvTranspose2d(dims[4], dims[3], 2, stride=2)
        self.dec_stage4 = CMUNeXtBlock(dims[3] * 2, dims[3], k=kernels[3])
        self.up3 = nn.ConvTranspose2d(dims[3], dims[2], 2, stride=2)
        self.dec_stage3 = CMUNeXtBlock(dims[2] * 2, dims[2], k=kernels[2])
        self.up2 = nn.ConvTranspose2d(dims[2], dims[1], 2, stride=2)
        self.dec_stage2 = CMUNeXtBlock(dims[1] * 2, dims[1], k=kernels[1])
        self.up1 = nn.ConvTranspose2d(dims[1], dims[0], 2, stride=2)
        self.dec_stage1 = CMUNeXtBlock(dims[0] * 2, dims[0], k=kernels[0])
        self.out_conv = nn.Conv2d(dims[0], num_classes, 1)

    def forward(self, x):
        x0 = self.stem(x)
        x1 = self.stage1(x0)
        x2 = self.stage2(self.down1(x1))
        x3 = self.stage3(self.down2(x2))
        x4 = self.stage4(self.down3(x3))
        x5 = self.stage5(self.down4(x4))

        d4 = self.dec_stage4(torch.cat([self.up4(x5), x4], dim=1))
        d3 = self.dec_stage3(torch.cat([self.up3(d4), x3], dim=1))
        d2 = self.dec_stage2(torch.cat([self.up2(d3), x2], dim=1))
        d1 = self.dec_stage1(torch.cat([self.up1(d2), x1], dim=1))
        return self.out_conv(d1)

def create_model(model_name):
    if model_name in ['selected', 'ablation_S']:
        return SCALEFormer(pretrained=True, fixed_satpa_ratio=2)
    elif model_name == 'full':
        return SCALEFormer(pretrained=True)
    elif model_name in ['base', 'plain', 'base_naive']:
        return PVTv2Plain(pretrained=True)
    elif model_name in ['cmunext', 'cmunext_naive']:
        return CMUNeXt()
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

print('Model factory ready.', flush=True)
