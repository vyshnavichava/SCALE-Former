import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from models import (
    SCALEFormer, CMUNeXt, UNet, AttentionUNet,
    NestedUNet, TransUNet, PVTv2Plain, ResNet34UNet
)
from data.dataset import get_dataloaders
from utils.metrics import MetricTracker
from utils.size_analysis import analyze_size_performance, split_into_tertiles
from utils.flops import count_parameters, estimate_flops, measure_inference_time

def evaluate_model_on_test(model, test_loader, device, model_name='scale_former'):
    model.eval()
    tracker = MetricTracker()
    all_gate_weights = []
    all_pred_log_areas = []
    all_true_log_areas = []
    all_case_predictions = []

    is_scale = 'scale_former' in model_name.lower()

    with torch.no_grad():
        for batch in test_loader:
            images = batch['image'].to(device)
            masks = batch['mask'].numpy()  # (B, 1, H, W)
            sample_ids = batch['id']
            categories = batch['category']
            area_ratios = batch['area_ratio'].numpy()
            img_paths = batch['image_path']

            out = model(images)
            if isinstance(out, dict):
                logits = out['logits']
            else:
                logits = out
            probs = torch.sigmoid(logits).cpu().numpy()
            pred_binary = (probs > 0.5).astype(np.uint8)

            B = images.shape[0]
            for i in range(B):
                tracker.update(
                    sample_id=sample_ids[i],
                    category=categories[i],
                    area_ratio=area_ratios[i],
                    pred_mask=pred_binary[i, 0],
                    gt_mask=masks[i, 0]
                )

                # Store for qualitative and failure analysis
                all_case_predictions.append({
                    'id': sample_ids[i],
                    'category': categories[i],
                    'area_ratio': float(area_ratios[i]),
                    'dice': tracker.records[-1]['dice'],
                    'iou': tracker.records[-1]['iou'],
                    'hd95': tracker.records[-1]['hd95'],
                    'image_path': img_paths[i],
                    'pred_mask': pred_binary[i, 0],
                    'gt_mask': masks[i, 0]
                })

            if is_scale and 'gate_weights' in out:
                # out['gate_weights'] is list of tensors per stage, each (B, 3)
                # Take stage 3 (deepest) or mean across stages
                gw = out['gate_weights'][-1].cpu().numpy()  # (B, 3)
                for i in range(B):
                    all_gate_weights.append({
                        'id': sample_ids[i],
                        'area_ratio': float(area_ratios[i]),
                        'gate_w0': float(gw[i, 0]),
                        'gate_w1': float(gw[i, 1]),
                        'gate_w2': float(gw[i, 2])
                    })

            if is_scale and 'pred_log_area' in out:
                pred_la = out['pred_log_area'].cpu().squeeze(-1).numpy()
                for i in range(B):
                    true_la = np.log(max(float(area_ratios[i]), 1e-4))
                    all_pred_log_areas.append(float(pred_la[i]))
                    all_true_log_areas.append(float(true_la))

    summary_metrics = tracker.summary()
    return {
        'records': tracker.records,
        'summary': summary_metrics,
        'gate_weights': all_gate_weights,
        'pred_log_areas': all_pred_log_areas,
        'true_log_areas': all_true_log_areas,
        'case_predictions': all_case_predictions
    }

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"Evaluation on device: {device}")

    # Test DataLoader
    _, _, test_loader, (_, _, test_s) = get_dataloaders(
        args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed
    )
    print(f"Loaded test set with {len(test_s)} samples.")

    # Initialize model
    model = SCALEFormer(pretrained=False) if 'scale_former' in args.model.lower() else None
    if model is None:
        from train import build_model
        model = build_model(args.model, pretrained=False)

    if args.checkpoint and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
        print(f"Loaded checkpoint from: {args.checkpoint}")

    model.to(device)

    # Measure efficiency
    params = count_parameters(model)
    flops = estimate_flops(model)
    lat_mean, lat_std = measure_inference_time(model, device=device.type)
    print(f"Model: {args.model} | Params: {params:.2f}M | FLOPs: {flops:.2f} GFLOPs | Latency: {lat_mean:.2f}±{lat_std:.2f} ms")

    # Run evaluation
    results = evaluate_model_on_test(model, test_loader, device, model_name=args.model)
    sm = results['summary']
    print(f"\nTest Set Metrics ({len(results['records'])} images):")
    print(f"  Dice:     {sm['dice_mean']*100:.2f} ± {sm['dice_std']*100:.2f}%")
    print(f"  IoU:      {sm['iou_mean']*100:.2f} ± {sm['iou_std']*100:.2f}%")
    print(f"  HD95:     {sm['hd95_mean']:.2f} ± {sm['hd95_std']:.2f} px")
    print(f"  Recall:   {sm['recall_mean']*100:.2f} ± {sm['recall_std']*100:.2f}%")
    print(f"  Accuracy: {sm['accuracy_mean']*100:.2f} ± {sm['accuracy_std']*100:.2f}%")

    # Size analysis
    tertiles = split_into_tertiles(results['records'])
    t33, t66 = tertiles['thresholds']['t33'], tertiles['thresholds']['t66']
    print(f"\nSize Tertile Breakdown (Thresholds: {t33*100:.2f}%, {t66*100:.2f}% of image):")
    for group_name, grp in tertiles['groups'].items():
        g_dice = np.mean([r['dice'] for r in grp]) * 100
        g_iou = np.mean([r['iou'] for r in grp]) * 100
        print(f"  {group_name} (N={len(grp)}): Dice = {g_dice:.2f}%, IoU = {g_iou:.2f}%")

    # Save to CSV
    os.makedirs(args.output_dir, exist_ok=True)
    df_records = pd.DataFrame(results['records'])
    df_records.to_csv(os.path.join(args.output_dir, f"{args.model}_test_records.csv"), index=False)
    print(f"\nSaved detailed evaluation records to {args.output_dir}/{args.model}_test_records.csv")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='scale_former')
    parser.add_argument('--checkpoint', type=str, default='')
    parser.add_argument('--data_dir', type=str, default='Dataset_BUSI_with_GT')
    parser.add_argument('--output_dir', type=str, default='results/tables')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cpu', action='store_true', default=False)
    args = parser.parse_args()

    main(args)
