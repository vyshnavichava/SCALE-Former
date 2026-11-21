import torch
import torch.nn as nn
import torch.nn.functional as F

class SATPA(nn.Module):
    """
    Size-Adaptive Token Pooling Attention (SATPA).
    Multi-head attention (4 heads) where queries come from all tokens,
    and keys & values are built at three pooling ratios via average pooling.
    A gating network computes dynamic routing weights per image.
    """
    def __init__(self, dim=64, num_heads=4, pooling_ratios=(1, 2, 4), qkv_bias=True):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} must be divisible by num_heads {num_heads}"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.pooling_ratios = pooling_ratios

        # Query projection from full-resolution tokens
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        # Shared Key and Value projections for multi-scale pooled tokens
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.out_proj = nn.Linear(dim, dim)

        # Gate network: Global Average Pooling -> 2 Linear layers -> Softmax
        self.gate = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, len(pooling_ratios)),
            nn.Softmax(dim=-1)
        )

        # Cache for visualization
        self.last_gate_weights = None

    def forward(self, x_spatial):
        """
        Args:
            x_spatial: Tensor of shape (B, C, H, W)
        Returns:
            out: Tensor of shape (B, C, H, W)
        """
        B, C, H, W = x_spatial.shape
        N = H * W

        # 1. Gating network
        # Global Average Pooling across spatial dimensions: (B, C)
        gap = x_spatial.mean(dim=(-2, -1))
        gate_weights = self.gate(gap)  # (B, 3)
        self.last_gate_weights = gate_weights.detach()

        # 2. Queries from all full-resolution tokens
        # Flatten spatial: (B, C, H, W) -> (B, N, C)
        tokens = x_spatial.flatten(2).transpose(1, 2)
        q = self.q_proj(tokens)  # (B, N, C)
        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # (B, num_heads, N, head_dim)

        # 3. Keys and Values at three pooling ratios
        attn_outputs = []
        for r in self.pooling_ratios:
            if r == 1:
                pooled = x_spatial
            else:
                pooled = F.avg_pool2d(x_spatial, kernel_size=r, stride=r)
            
            B_p, C_p, H_p, W_p = pooled.shape
            N_p = H_p * W_p
            pooled_tokens = pooled.flatten(2).transpose(1, 2)  # (B, N_p, C)

            k = self.k_proj(pooled_tokens).view(B, N_p, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(pooled_tokens).view(B, N_p, self.num_heads, self.head_dim).transpose(1, 2)

            # Scaled dot-product attention: (B, num_heads, N, N_p)
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn_probs = F.softmax(attn_scores, dim=-1)

            # (B, num_heads, N, head_dim) -> (B, N, C)
            attn_out = torch.matmul(attn_probs, v).transpose(1, 2).reshape(B, N, C)
            attn_outputs.append(attn_out)

        # 4. Gated mixture of the three attention outputs
        # gate_weights: (B, 3) -> reshape to (B, 1, 1) per ratio
        mixed_attn = torch.zeros_like(tokens)
        for i in range(len(self.pooling_ratios)):
            w = gate_weights[:, i].view(B, 1, 1)
            mixed_attn = mixed_attn + w * attn_outputs[i]

        out = self.out_proj(mixed_attn)  # (B, N, C)
        # Reshape back to spatial: (B, C, H, W)
        out = out.transpose(1, 2).view(B, C, H, W)
        return out
