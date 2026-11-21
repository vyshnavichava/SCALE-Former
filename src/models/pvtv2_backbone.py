import torch
import torch.nn as nn
import torch.nn.functional as F

class OverlapPatchEmbed(nn.Module):
    """Image to Patch Embedding with overlapping convolutions."""
    def __init__(self, patch_size=7, stride=4, in_chans=3, embed_dim=64):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=patch_size // 2)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, 3, 1, 1, bias=True, groups=hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = self.fc1(x)
        x = x.transpose(1, 2).view(B, -1, H, W)
        x = self.dwconv(x)
        x = self.act(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, sr_ratio=1, qkv_bias=True, qk_scale=None):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.norm(x_)
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., sr_ratio=1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, sr_ratio=sr_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio))

    def forward(self, x, H, W):
        x = x + self.attn(self.norm1(x), H, W)
        x = x + self.mlp(self.norm2(x), H, W)
        return x

class PVTv2B1(nn.Module):
    """
    PVTv2-B1 architecture:
    Produces 4 multi-scale feature maps at strides 4, 8, 16, 32
    with channels [64, 128, 320, 512].
    """
    def __init__(self, in_chans=3):
        super().__init__()
        self.patch_embed1 = OverlapPatchEmbed(patch_size=7, stride=4, in_chans=in_chans, embed_dim=64)
        self.patch_embed2 = OverlapPatchEmbed(patch_size=3, stride=2, in_chans=64, embed_dim=128)
        self.patch_embed3 = OverlapPatchEmbed(patch_size=3, stride=2, in_chans=128, embed_dim=320)
        self.patch_embed4 = OverlapPatchEmbed(patch_size=3, stride=2, in_chans=320, embed_dim=512)

        # Depths: [2, 2, 2, 2] for B1
        self.block1 = nn.ModuleList([Block(dim=64, num_heads=1, mlp_ratio=8, sr_ratio=8) for _ in range(2)])
        self.norm1 = nn.LayerNorm(64)

        self.block2 = nn.ModuleList([Block(dim=128, num_heads=2, mlp_ratio=8, sr_ratio=4) for _ in range(2)])
        self.norm2 = nn.LayerNorm(128)

        self.block3 = nn.ModuleList([Block(dim=320, num_heads=5, mlp_ratio=4, sr_ratio=2) for _ in range(2)])
        self.norm3 = nn.LayerNorm(320)

        self.block4 = nn.ModuleList([Block(dim=512, num_heads=8, mlp_ratio=4, sr_ratio=1) for _ in range(2)])
        self.norm4 = nn.LayerNorm(512)

    def forward(self, x):
        B = x.shape[0]
        outs = []

        # Stage 1: stride 4
        x, H, W = self.patch_embed1(x)
        for blk in self.block1:
            x = blk(x, H, W)
        x = self.norm1(x)
        out1 = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(out1)

        # Stage 2: stride 8
        x, H, W = self.patch_embed2(out1)
        for blk in self.block2:
            x = blk(x, H, W)
        x = self.norm2(x)
        out2 = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(out2)

        # Stage 3: stride 16
        x, H, W = self.patch_embed3(out2)
        for blk in self.block3:
            x = blk(x, H, W)
        x = self.norm3(x)
        out3 = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(out3)

        # Stage 4: stride 32
        x, H, W = self.patch_embed4(out3)
        for blk in self.block4:
            x = blk(x, H, W)
        x = self.norm4(x)
        out4 = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(out4)

        return outs
