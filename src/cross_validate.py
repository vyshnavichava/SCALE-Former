import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from scipy.stats import wilcoxon

from data.dataset import get_busi_file_list, BUSIDataset
from torch.utils.data import DataLoader
from train import build_model, train_epoch, set_seed
from evaluate import evaluate_model_on_test
from losses.size_aware_loss import SizeAwareLoss
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler

def run_5fold_cv(data_dir, epochs=100, batch_size=8, seed=42, output_dir='results/tables', device_str='cuda'):
    set_seed(seed)
    device = torch.device(device_str if torch.cuda.is_available() and device_str == 'cuda' else 'cpu')
    os.makedirs(output_dir, exist_ok=True)

    samples = get_busi_file_list(data_dir)
    labels = [s['category'] for s in samples]

    import json
    cache_path = os.path.join(os.path.dirname(__file__), 'data', 'split_cache.json')
    if os.path.exists(cache_path):
        with open(cache_path, 'r') as f:
            cache = json.load(f)
        cv_splits = [(f['train_indices'], f['test_indices']) for f in cache['cv_folds']]
    else:
        from sklearn.model_selection import StratifiedGroupKFold
        from data.check_duplicates import compute_dhash, hamming_distance
        from PIL import Image
        hashes = [compute_dhash(Image.open(s['image_path'])) for s in samples]
        n = len(samples)
        parent = list(range(n))
        def find(i):
            if parent[i] == i: return i
            parent[i] = find(parent[i])
            return parent[i]
        def union(i, j):
            root_i = find(i)
            root_j = find(j)
            if root_i != root_j:
                parent[root_i] = root_j
        for i in range(n):
            for j in range(i + 1, n):
                if hamming_distance(hashes[i], hashes[j]) <= 3:
                    union(i, j)
        group_ids = np.array([find(i) for i in range(n)])
        y = np.array([1 if s['category'] == 'malignant' else 0 for s in samples])
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        cv_splits = list(sgkf.split(samples, y, group_ids))

    models_to_test = ['scale_former', 'cmunext', 'pvtv2_plain']
    fold_results = {m: [] for m in models_to_test}
    per_image_dice = {m: {} for m in models_to_test}

    print(f"Starting Duplicate-Safe 5-Fold Cross Validation on {len(samples)} images...")

    for fold, (train_idx, val_idx) in enumerate(cv_splits):
        print(f"\n================ FOLD {fold + 1} / 5 ================")
        train_s = [samples[i] for i in train_idx]
        val_s = [samples[i] for i in val_idx]

        train_ds = BUSIDataset(train_s, is_train=True)
        val_ds = BUSIDataset(val_s, is_train=False)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

        for model_name in models_to_test:
            print(f"\n--- Training {model_name} (Fold {fold + 1}) ---")
            is_scale = (model_name == 'scale_former')
            model = build_model(model_name, pretrained=True)
            model.to(device)

            if is_scale:
                encoder_params = list(model.encoder.parameters())
                decoder_params = [p for n, p in model.named_parameters() if not n.startswith('encoder')]
                param_groups = [
                    {'params': encoder_params, 'lr': 1e-4},
                    {'params': decoder_params, 'lr': 1e-3}
                ]
            else:
                param_groups = [{'params': model.parameters(), 'lr': 1e-3}]

            optimizer = AdamW(param_groups, weight_decay=1e-4)
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
            loss_fn = SizeAwareLoss()
            scaler = GradScaler() if device.type == 'cuda' else None

            best_val_dice = 0.0
            best_state = None

            for ep in range(1, epochs + 1):
                tr_loss, tr_dice = train_epoch(
                    model, train_loader, optimizer, loss_fn, scaler, device,
                    is_scale_former=is_scale, use_size_weighting=is_scale
                )
                scheduler.step()

                if ep % 20 == 0 or ep == epochs:
                    print(f"  Fold {fold+1} | {model_name} | Ep [{ep:03d}/{epochs:03d}] | Tr Loss: {tr_loss:.4f}, Dice: {tr_dice:.4f}")

            # Evaluate on val set of this fold
            eval_res = evaluate_model_on_test(model, val_loader, device, model_name=model_name)
            fold_dice = eval_res['summary']['dice_mean'] * 100
            fold_iou = eval_res['summary']['iou_mean'] * 100
            fold_results[model_name].append({'dice': fold_dice, 'iou': fold_iou})
            print(f"Fold {fold + 1} Result [{model_name}]: Dice = {fold_dice:.2f}%, IoU = {fold_iou:.2f}%")

            for rec in eval_res['records']:
                per_image_dice[model_name][rec['id']] = rec['dice']

    # Cross-validation summary
    rows = []
    for m in models_to_test:
        dices = [f['dice'] for f in fold_results[m]]
        ious = [f['iou'] for f in fold_results[m]]
        rows.append({
            'Model': m,
            'Fold1_Dice': dices[0],
            'Fold2_Dice': dices[1],
            'Fold3_Dice': dices[2],
            'Fold4_Dice': dices[3],
            'Fold5_Dice': dices[4],
            'Mean_Dice': np.mean(dices),
            'Std_Dice': np.std(dices),
            'Mean_IoU': np.mean(ious),
            'Std_IoU': np.std(ious)
        })

    df_cv = pd.DataFrame(rows)
    df_cv.to_csv(os.path.join(output_dir, 'cross_validation_results.csv'), index=False)
    print("\n================ 5-FOLD CV SUMMARY ================")
    print(df_cv.to_string(index=False))

    # Wilcoxon signed-rank test
    common_ids = sorted(list(set(per_image_dice['scale_former'].keys()) & set(per_image_dice['cmunext'].keys())))
    d_scale = [per_image_dice['scale_former'][i] for i in common_ids]
    d_cmu = [per_image_dice['cmunext'][i] for i in common_ids]

    stat, p_val = wilcoxon(d_scale, d_cmu, alternative='two-sided')
    print(f"\nWilcoxon Signed-Rank Test (N={len(common_ids)} pairs):")
    print(f"  Test Statistic: {stat:.4f}, p-value: {p_val:.6e}")
    signif = "Statistically Significant (p < 0.05)" if p_val < 0.05 else "Not Statistically Significant (p >= 0.05)"
    print(f"  Result: {signif}")

    with open(os.path.join(output_dir, 'wilcoxon_test.json'), 'w') as f:
        json.dump({'n_samples': len(common_ids), 'statistic': float(stat), 'p_value': float(p_val), 'significant': p_val < 0.05}, f, indent=2)

    return df_cv

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='Dataset_BUSI_with_GT')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output_dir', type=str, default='results/tables')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    run_5fold_cv(args.data_dir, args.epochs, args.batch_size, args.seed, args.output_dir, args.device)
