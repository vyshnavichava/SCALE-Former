import torch
import torch.nn as nn

class SizeHead(nn.Module):
    """
    Predicts the log of lesion area ratio from the deepest encoder/bottleneck tokens.
    Target: log(lesion_pixels / image_pixels, clipped at 1e-4).
    """
    def __init__(self, in_dim=64, hidden_dim=32, embed_dim=32):
        super().__init__()
        # Size regression head
        self.regressor = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
        # Size embedding network projecting scalar log-area to embed_dim
        self.embedding = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim)
        )

    def forward(self, deepest_tokens):
        """
        Args:
            deepest_tokens: Tensor of shape (B, C, H, W) at stride 32
        Returns:
            log_area_pred: Tensor of shape (B, 1), predicted log lesion area ratio
            size_emb: Tensor of shape (B, embed_dim), 32-dim size conditioning vector
        """
        # Global average pooling across spatial tokens: (B, C)
        pooled = deepest_tokens.mean(dim=(-2, -1))
        log_area_pred = self.regressor(pooled)  # (B, 1)
        size_emb = self.embedding(log_area_pred)  # (B, embed_dim)
        return log_area_pred, size_emb


class FiLM(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM) layer.
    Modulates token features with scale (gamma) and shift (beta) derived from size embedding.
    Initialized as identity (gamma=0, beta=0) so training starts completely stable:
    out = (1 + gamma) * x + beta.
    """
    def __init__(self, token_dim=64, embed_dim=32):
        super().__init__()
        self.generator = nn.Linear(embed_dim, 2 * token_dim)
        # Initialize weights and biases to zero for exact identity initialization
        nn.init.zeros_(self.generator.weight)
        nn.init.zeros_(self.generator.bias)

    def forward(self, x, size_emb):
        """
        Args:
            x: Tensor of shape (B, C, H, W)
            size_emb: Tensor of shape (B, embed_dim)
        Returns:
            out: Modulated tensor of shape (B, C, H, W)
        """
        film_params = self.generator(size_emb)  # (B, 2 * C)
        gamma, beta = torch.chunk(film_params, 2, dim=-1)  # each (B, C)
        
        # Reshape to (B, C, 1, 1) for spatial broadcasting
        gamma = gamma.view(-1, gamma.shape[-1], 1, 1)
        beta = beta.view(-1, beta.shape[-1], 1, 1)

        return (1.0 + gamma) * x + beta
