import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import directed_hausdorff

def compute_binary_metrics(pred_mask, gt_mask, eps=1e-6):
    """
    Computes segmentation metrics for a single 2D binary pair.
    pred_mask: bool or uint8 2D numpy array {0, 1}
    gt_mask: bool or uint8 2D numpy array {0, 1}
    Returns:
        dict with dice, iou, recall, accuracy, hd95
    """
    p = (pred_mask > 0).astype(bool)
    g = (gt_mask > 0).astype(bool)

    empty_p = not np.any(p)
    empty_g = not np.any(g)

    tp = np.logical_and(p, g).sum()
    fp = np.logical_and(p, ~g).sum()
    fn = np.logical_and(~p, g).sum()
    tn = np.logical_and(~p, ~g).sum()

    total_pixels = p.size

    # Dice (F1)
    if empty_p and empty_g:
        dice = 1.0
        iou = 1.0
        recall = 1.0
    elif empty_p or empty_g:
        dice = 0.0
        iou = 0.0
        recall = 0.0
    else:
        dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
        iou = (tp + eps) / (tp + fp + fn + eps)
        recall = (tp + eps) / (tp + fn + eps)

    # Pixel Accuracy
    accuracy = (tp + tn) / total_pixels

    # HD95 in pixels
    hd95 = compute_hd95(p, g)

    return {
        'dice': float(dice),
        'iou': float(iou),
        'recall': float(recall),
        'accuracy': float(accuracy),
        'hd95': float(hd95),
        'empty_pred': bool(empty_p),
        'empty_gt': bool(empty_g)
    }

def compute_hd95(pred, gt):
    """
    Calculates 95th percentile Hausdorff Distance (HD95) in pixels between binary contours.
    Uses distance_transform_edt on surface boundary pixels for O(HW) speed and memory efficiency.
    If either mask is empty: returns maximum penalty (diagonal of 256x256 image = 362.04 pixels) or 0 if both empty.
    """
    if not np.any(gt) and not np.any(pred):
        return 0.0
    if not np.any(gt) or not np.any(pred):
        return 256.0 * np.sqrt(2.0)

    from scipy.ndimage import distance_transform_edt, binary_erosion
    pred_b = (pred > 0).astype(bool)
    gt_b = (gt > 0).astype(bool)

    pred_border = pred_b ^ binary_erosion(pred_b)
    gt_border = gt_b ^ binary_erosion(gt_b)

    # In case erosion eliminated single-pixel regions
    if not np.any(pred_border):
        pred_border = pred_b
    if not np.any(gt_border):
        gt_border = gt_b

    d_pred_to_gt = distance_transform_edt(~gt_b)[pred_border]
    d_gt_to_pred = distance_transform_edt(~pred_b)[gt_border]

    all_dists = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    hd95 = np.percentile(all_dists, 95)
    return float(hd95)

class MetricTracker:
    """Tracks sample-level metrics and aggregates summary statistics."""
    def __init__(self):
        self.records = []

    def update(self, sample_id, category, area_ratio, pred_mask, gt_mask):
        metrics = compute_binary_metrics(pred_mask, gt_mask)
        record = {
            'id': sample_id,
            'category': category,
            'area_ratio': float(area_ratio),
            **metrics
        }
        self.records.append(record)

    def summary(self):
        if len(self.records) == 0:
            return {}
        keys = ['dice', 'iou', 'hd95', 'recall', 'accuracy']
        res = {}
        for k in keys:
            vals = [r[k] for r in self.records]
            res[f'{k}_mean'] = float(np.mean(vals))
            res[f'{k}_std'] = float(np.std(vals))
        res['total_evaluated'] = len(self.records)
        res['empty_pred_count'] = sum(1 for r in self.records if r.get('empty_pred', False))
        res['empty_gt_count'] = sum(1 for r in self.records if r.get('empty_gt', False))
        return res
