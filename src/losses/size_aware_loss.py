import torch
import torch.nn as nn
import torch.nn.functional as F

def compute_per_image_dice(pred, target, eps=1e-6):
    """
    Computes per-image soft Dice loss.
    pred: (B, 1, H, W) in [0, 1] (after sigmoid)
    target: (B, 1, H, W) binary {0, 1}
    Returns: (B,) tensor of Dice loss values per sample
    """
    B = pred.shape[0]
    p_flat = pred.view(B, -1)
    t_flat = target.view(B, -1)
    
    intersection = (p_flat * t_flat).sum(dim=1)
    union = p_flat.sum(dim=1) + t_flat.sum(dim=1)
    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice

def compute_per_image_bce(logits, target):
    """
    Computes per-image BCE loss.
    logits: (B, 1, H, W) raw logits
    target: (B, 1, H, W) binary {0, 1}
    Returns: (B,) tensor of BCE loss values per sample
    """
    B = logits.shape[0]
    l_flat = logits.view(B, -1)
    t_flat = target.view(B, -1)
    bce = F.binary_cross_entropy_with_logits(l_flat, t_flat, reduction='none')
    return bce.mean(dim=1)

class SizeAwareLoss(nn.Module):
    """
    Size-aware loss for breast ultrasound tumor segmentation:
    - Calculates ground-truth lesion area ratio (pixels / image pixels, clipped at 1e-4).
    - Reweights each image's segmentation loss by 1 / sqrt(area ratio), normalized to batch mean 1 and clamped to [0.5, 3.0].
    - Combines Dice + 0.5 * BCE.
    - Integrates deep supervision from intermediate decoder stages (weights 0.4, 0.3, 0.2).
    - Adds L1 loss for the log-area size prediction head (weight 0.1).
    """
    def __init__(self, ds_weights=(0.4, 0.3, 0.2), size_weight=0.1, min_ratio=1e-4):
        super().__init__()
        self.ds_weights = ds_weights
        self.size_weight = size_weight
        self.min_ratio = min_ratio

    def compute_size_weights(self, targets):
        """
        targets: (B, 1, H, W)
        Returns:
            weights: (B,) normalized and clamped sample weights
            log_area_true: (B, 1) target log lesion area ratio
        """
        B, _, H, W = targets.shape
        total_pixels = float(H * W)
        lesion_pixels = targets.view(B, -1).sum(dim=1)
        area_ratios = lesion_pixels / total_pixels
        area_ratios_clipped = torch.clamp(area_ratios, min=self.min_ratio, max=1.0)

        # Ground truth target for size head
        log_area_true = torch.log(area_ratios_clipped).unsqueeze(1)  # (B, 1)

        # Raw size weights: 1 / sqrt(area ratio)
        raw_weights = 1.0 / torch.sqrt(area_ratios_clipped)
        
        # Normalize to batch mean 1.0
        mean_weight = raw_weights.mean()
        norm_weights = raw_weights / (mean_weight + 1e-8)
        
        # Clamp to [0.5, 3.0]
        final_weights = torch.clamp(norm_weights, 0.5, 3.0)
        return final_weights, log_area_true

    def forward(self, pred_logits, targets, ds_logits=None, pred_log_area=None, use_size_weighting=True):
        """
        Args:
            pred_logits: Main output logits, shape (B, 1, H, W)
            targets: Ground-truth binary mask, shape (B, 1, H, W)
            ds_logits: Optional list of intermediate logits [stage0, stage1, stage2]
            pred_log_area: Optional predicted log area from size head, shape (B, 1)
            use_size_weighting: bool, whether to apply size-based reweighting (for ablations)
        Returns:
            total_loss: scalar tensor
            loss_dict: dict of loss components for logging
        """
        sample_weights, log_area_true = self.compute_size_weights(targets)
        
        if not use_size_weighting:
            sample_weights = torch.ones_like(sample_weights)

        # Main segmentation loss (Dice + 0.5 * BCE)
        main_probs = torch.sigmoid(pred_logits)
        dice_per_img = compute_per_image_dice(main_probs, targets)
        bce_per_img = compute_per_image_bce(pred_logits, targets)
        seg_loss_per_img = dice_per_img + 0.5 * bce_per_img
        
        main_loss = (sample_weights * seg_loss_per_img).mean()

        total_loss = main_loss
        loss_dict = {
            'loss_main': main_loss.item(),
            'dice_loss': dice_per_img.mean().item(),
            'bce_loss': bce_per_img.mean().item()
        }

        # Deep supervision losses
        if ds_logits is not None and len(ds_logits) > 0:
            ds_total = 0.0
            for i, (ds_out, w) in enumerate(zip(ds_logits, self.ds_weights)):
                # Bilinearly upsample intermediate logits to ground truth spatial resolution
                if ds_out.shape[-2:] != targets.shape[-2:]:
                    ds_out = F.interpolate(ds_out, size=targets.shape[-2:], mode='bilinear', align_corners=False)
                ds_probs = torch.sigmoid(ds_out)
                ds_dice = compute_per_image_dice(ds_probs, targets)
                ds_bce = compute_per_image_bce(ds_out, targets)
                ds_seg = ds_dice + 0.5 * ds_bce
                ds_loss = (sample_weights * ds_seg).mean()
                ds_total += w * ds_loss
                loss_dict[f'loss_ds_{i}'] = ds_loss.item()
            total_loss = total_loss + ds_total
            loss_dict['loss_ds_total'] = ds_total.item()

        # Size head L1 loss
        if pred_log_area is not None:
            size_loss = F.l1_loss(pred_log_area, log_area_true)
            total_loss = total_loss + self.size_weight * size_loss
            loss_dict['loss_size_head'] = size_loss.item()

        loss_dict['loss_total'] = total_loss.item()
        return total_loss, loss_dict
