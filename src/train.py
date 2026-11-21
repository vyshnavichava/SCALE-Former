import os
import sys
import argparse
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast

# Local package imports
from models import (
    SCALEFormer, CMUNeXt, UNet, AttentionUNet,
    NestedUNet, TransUNet, PVTv2Plain, ResNet34UNet
)
from losses.size_aware_loss import SizeAwareLoss, compute_per_image_dice
from data.dataset import get_dataloaders
from utils.metrics import MetricTracker

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def build_model(model_name, pretrained=True, in_channels=3, num_classes=1, satpa_mode='adaptive'):
    model_name = model_name.lower()
    if model_name == 'scale_former':
        return SCALEFormer(in_channels=in_channels, num_classes=num_classes, pretrained=pretrained)
    elif model_name == 'scale_former_fixed_satpa':
        # Ablation: fixed single pooling ratio instead of adaptive gate
        model = SCALEFormer(in_channels=in_channels, num_classes=num_classes, pretrained=pretrained)
        for stage in [model.decoder_stage0, model.decoder_stage1, model.decoder_stage2, model.decoder_stage3]:
            # Overwrite pooling ratios to fixed single ratio (2,)
            stage.satpa.pooling_ratios = (2,)
            stage.satpa.gate = nn.Sequential(nn.Linear(64, 1), nn.Softmax(dim=-1))
        return model
    elif model_name == 'scale_former_no_film':
        # Ablation: size head without FiLM modulation
        model = SCALEFormer(in_channels=in_channels, num_classes=num_classes, pretrained=pretrained)
        for stage in [model.decoder_stage0, model.decoder_stage1, model.decoder_stage2, model.decoder_stage3]:
            stage.film = nn.Identity()
        return model
    elif model_name == 'cmunext':
        return CMUNeXt(input_channel=in_channels, num_classes=num_classes)
    elif model_name == 'unet':
        return UNet(in_channels=in_channels, num_classes=num_classes)
    elif model_name == 'att_unet':
        return AttentionUNet(in_channels=in_channels, num_classes=num_classes)
    elif model_name == 'unet_plusplus':
        return NestedUNet(in_channels=in_channels, num_classes=num_classes)
    elif model_name == 'transunet':
        return TransUNet(in_channels=in_channels, num_classes=num_classes)
    elif model_name == 'pvtv2_plain':
        return PVTv2Plain(in_channels=in_channels, num_classes=num_classes, pretrained=pretrained)
    elif model_name in ['resnet34_unet', 'resnet_unet']:
        return ResNet34UNet(in_channels=in_channels, num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

def train_epoch(model, loader, optimizer, loss_fn, scaler, device, is_scale_former=False, use_size_weighting=True):
    model.train()
    total_loss = 0.0
    total_dice = 0.0
    num_batches = len(loader)

    for batch in loader:
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)

        optimizer.zero_grad()

        with autocast(enabled=(device.type == 'cuda')):
            out = model(images)
            if isinstance(out, dict):
                logits = out['logits']
                ds_logits = out.get('ds_logits')
                pred_log_area = out.get('pred_log_area')
            else:
                logits = out
                ds_logits = None
                pred_log_area = None

            if is_scale_former:
                loss, _ = loss_fn(
                    pred_logits=logits,
                    targets=masks,
                    ds_logits=ds_logits,
                    pred_log_area=pred_log_area,
                    use_size_weighting=use_size_weighting
                )
            else:
                loss, _ = loss_fn(
                    pred_logits=logits,
                    targets=masks,
                    ds_logits=None,
                    pred_log_area=None,
                    use_size_weighting=False
                )
            pred_probs = torch.sigmoid(logits)

        if scaler is not None and device.type == 'cuda':
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # Compute batch dice
        dice = 1.0 - compute_per_image_dice(pred_probs, masks).mean().item()
        total_loss += loss.item()
        total_dice += dice

    return total_loss / num_batches, total_dice / num_batches

def evaluate_val(model, loader, loss_fn, device, is_scale_former=False):
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    num_samples = 0

    with torch.no_grad():
        for batch in loader:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            B = images.shape[0]

            with autocast(enabled=(device.type == 'cuda')):
                out = model(images)
                if isinstance(out, dict):
                    logits = out['logits']
                    ds_logits = out.get('ds_logits') if is_scale_former else None
                    pred_log_area = out.get('pred_log_area') if is_scale_former else None
                else:
                    logits = out
                    ds_logits = None
                    pred_log_area = None

                loss, _ = loss_fn(
                    pred_logits=logits,
                    targets=masks,
                    ds_logits=ds_logits,
                    pred_log_area=pred_log_area,
                    use_size_weighting=False  # Unweighted validation loss
                )

            pred_probs = torch.sigmoid(logits)
            p_bin = (pred_probs > 0.5).float()
            
            p_flat = p_bin.view(B, -1)
            t_flat = masks.view(B, -1)
            inter = (p_flat * t_flat).sum(dim=1)
            union = p_flat.sum(dim=1) + t_flat.sum(dim=1)
            iou_denom = union - inter
            
            dice = ((2.0 * inter + 1e-6) / (union + 1e-6)).sum().item()
            iou = ((inter + 1e-6) / (iou_denom + 1e-6)).sum().item()

            total_loss += loss.item() * B
            total_dice += dice
            total_iou += iou
            num_samples += B

    return total_loss / num_samples, total_dice / num_samples, total_iou / num_samples

def train_pipeline(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"Using device: {device}")

    # Output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Data loaders
    train_loader, val_loader, test_loader, (train_s, val_s, test_s) = get_dataloaders(
        args.data_dir, batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed
    )
    print(f"Dataset split: Train={len(train_s)}, Val={len(val_s)}, Test={len(test_s)}")

    # Model
    is_scale = 'scale_former' in args.model.lower()
    model = build_model(args.model, pretrained=not args.no_pretrained)
    model.to(device)

    # Differential learning rates for encoder vs decoder
    if hasattr(model, 'encoder') and model.encoder is not None and is_scale:
        encoder_params = list(model.encoder.parameters())
        decoder_params = [p for n, p in model.named_parameters() if not n.startswith('encoder')]
        param_groups = [
            {'params': encoder_params, 'lr': args.encoder_lr},
            {'params': decoder_params, 'lr': args.lr}
        ]
        print(f"Differential LR: encoder={args.encoder_lr}, decoder={args.lr}")
    else:
        param_groups = [{'params': model.parameters(), 'lr': args.lr}]

    optimizer = AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler() if (device.type == 'cuda' and args.amp) else None
    loss_fn = SizeAwareLoss()

    best_val_dice = 0.0
    history = {'train_loss': [], 'train_dice': [], 'val_loss': [], 'val_dice': [], 'val_iou': []}

    print(f"Starting training: {args.model} for {args.epochs} epochs...")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_dice = train_epoch(
            model, train_loader, optimizer, loss_fn, scaler, device,
            is_scale_former=is_scale,
            use_size_weighting=not args.no_size_weighting
        )
        val_loss, val_dice, val_iou = evaluate_val(model, val_loader, loss_fn, device, is_scale_former=is_scale)
        scheduler.step()

        history['train_loss'].append(tr_loss)
        history['train_dice'].append(tr_dice)
        history['val_loss'].append(val_loss)
        history['val_dice'].append(val_dice)
        history['val_iou'].append(val_iou)

        is_best = val_dice > best_val_dice
        if is_best:
            best_val_dice = val_dice
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_dice': val_dice,
                'val_iou': val_iou,
                'model_name': args.model
            }, os.path.join(args.output_dir, 'best_model.pth'))

        epoch_time = time.time() - t0
        if epoch % args.log_interval == 0 or epoch == 1 or epoch == args.epochs:
            star = " *" if is_best else ""
            print(f"Epoch [{epoch:03d}/{args.epochs:03d}] ({epoch_time:.1f}s) | "
                  f"Train Loss: {tr_loss:.4f}, Dice: {tr_dice:.4f} | "
                  f"Val Loss: {val_loss:.4f}, Dice: {val_dice:.4f}, IoU: {val_iou:.4f}{star}")

    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time/60:.2f} mins. Best Val Dice: {best_val_dice:.4f}")

    # Save training curves log
    with open(os.path.join(args.output_dir, 'train_log.json'), 'w') as f:
        json.dump(history, f, indent=2)

    return history

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='scale_former')
    parser.add_argument('--data_dir', type=str, default='Dataset_BUSI_with_GT')
    parser.add_argument('--output_dir', type=str, default='results/checkpoints/scale_former')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--encoder_lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log_interval', type=int, default=10)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--amp', action='store_true', default=True)
    parser.add_argument('--cpu', action='store_true', default=False)
    parser.add_argument('--no_pretrained', action='store_true', default=False)
    parser.add_argument('--no_size_weighting', action='store_true', default=False)
    args = parser.parse_args()

    train_pipeline(args)
