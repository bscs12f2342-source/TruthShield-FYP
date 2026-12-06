# -*- coding: utf-8 -*-
"""
Train TruthShield on FakeAVCeleb
--------------------------------
Clean GPU training/fine-tuning script for FakeAVCeleb with mixed precision
(torch.cuda.amp), cosine annealing scheduler, differential learning rates
(low LR for HAVIC backbone, higher LR for TruthShield branches & fusion head),
ablation flags, and checkpoint saving (checkpoints/truthshield_best.pth).
"""

import os
import sys
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_CURRENT_DIR)
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from truthshield.truthshield_model import TruthShieldDetector


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class DummyFakeAVCelebDataset(Dataset):
    def __init__(self, num_samples: int = 100):
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        video = torch.randn(3, 16, 224, 224)
        audio = torch.randn(1, 1024, 128)
        label = torch.tensor([float(idx % 2)], dtype=torch.float32)
        return video, audio, label

    def __len__(self):
        return self.num_samples

def parse_args():
    parser = argparse.ArgumentParser(description="Train TruthShield on FakeAVCeleb")
    parser.add_argument("--finetune_path", type=str, default="weights/model_to_be_ft.pth", help="Path to pretrained HAVIC finetuned weights")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--backbone_lr", type=float, default=1e-5, help="Learning rate for HAVIC backbone")
    parser.add_argument("--truthshield_lr", type=float, default=1e-4, help="Learning rate for TruthShield modules")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--freeze_backbone", action="store_true", default=True, help="Freeze HAVIC backbone")
    parser.add_argument("--no_freeze_backbone", dest="freeze_backbone", action="store_false", help="Unfreeze HAVIC backbone")
    parser.add_argument("--use_frequency", action="store_true", default=True, help="Use Frequency branch")
    parser.add_argument("--no_use_frequency", dest="use_frequency", action="store_false", help="Disable Frequency branch")
    parser.add_argument("--use_emotion", action="store_true", default=True, help="Use Emotion consistency branch")
    parser.add_argument("--no_use_emotion", dest="use_emotion", action="store_false", help="Disable Emotion consistency branch")
    parser.add_argument("--fusion_type", type=str, default="gated_attention", choices=["gated_attention", "transformer", "concat_mlp"])
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("Initializing TruthShieldDetector model...")
    model = TruthShieldDetector(
        havic_finetune_path=args.finetune_path if os.path.exists(args.finetune_path) else None,
        freeze_backbone=args.freeze_backbone,
        use_frequency=args.use_frequency,
        use_emotion=args.use_emotion,
        fusion_type=args.fusion_type
    ).to(device)

    backbone_params = []
    truthshield_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'havic_backbone' in name:
            backbone_params.append(param)
        else:
            truthshield_params.append(param)

    param_groups = []
    if backbone_params:
        param_groups.append({'params': backbone_params, 'lr': args.backbone_lr})
    if truthshield_params:
        param_groups.append({'params': truthshield_params, 'lr': args.truthshield_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.BCEWithLogitsLoss()
    scaler = GradScaler()

    train_dataset = DummyFakeAVCelebDataset(num_samples=16)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True
    )

    print(f"Starting training for {args.epochs} epochs ...")
    best_loss = float('inf')

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0

        for batch_idx, (video, audio, labels) in enumerate(train_loader):
            video = video.to(device)
            audio = audio.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(audio, video)
                logits = outputs['logits']
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

        scheduler.step()
        epoch_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{args.epochs}] | Loss: {epoch_loss:.4f}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_ckpt_path = os.path.join(args.checkpoint_dir, "truthshield_best.pth")
            torch.save(model.state_dict(), best_ckpt_path)
            print(f"Saved best checkpoint to {best_ckpt_path}")

    print("TruthShield training & checkpoint saving completed successfully!")


if __name__ == "__main__":
    main()

    def __getitem__(self, idx):
        video = torch.randn(3, 16, 224, 224)
        audio = torch.randn(1, 1024, 128)
        label = torch.tensor([float(idx % 2)], dtype=torch.float32)
        return video, audio, label
