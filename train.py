"""
train.py
--------
Full training loop for wildfire detection.

Usage:
    # Train ViT (main model)
    python train.py --model vit --data_dir ./data/raw --epochs 100

    # Train all baselines
    python train.py --model resnet50     --data_dir ./data/raw
    python train.py --model efficientnet --data_dir ./data/raw
    python train.py --model deit         --data_dir ./data/raw

    # Disable wandb logging
    python train.py --model vit --no_wandb
"""

import os
import argparse
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from tqdm import tqdm

from dataset import build_dataloaders
from model   import build_model


# ── Warmup + Cosine LR scheduler ─────────────────────────────────────────────

class WarmupCosineScheduler:
    """Linear warmup for `warmup_epochs`, then cosine annealing with restarts."""

    def __init__(self, optimizer, warmup_epochs: int, T_0: int,
                 base_lr: float, min_lr: float = 1e-7):
        self.optimizer     = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_lr       = base_lr
        self.min_lr        = min_lr
        self.cosine        = CosineAnnealingWarmRestarts(optimizer, T_0=T_0, T_mult=1,
                                                         eta_min=min_lr)
        self.epoch = 0

    def step(self):
        self.epoch += 1
        if self.epoch <= self.warmup_epochs:
            lr = self.base_lr * self.epoch / self.warmup_epochs
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr
        else:
            self.cosine.step()

    def get_lr(self):
        return self.optimizer.param_groups[0]["lr"]


# ── Training utilities ────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, scaler, device,
                    clip_norm: float = 1.0):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for imgs, labels in tqdm(loader, desc="  Train", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        with autocast():
            logits = model(imgs)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        scaler.step(optimizer)
        scaler.update()

        preds = logits.argmax(dim=1)
        total_loss += loss.item() * imgs.size(0)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / total
    acc      = correct / total
    f1       = f1_score(all_labels, all_preds, average="binary", zero_division=0)
    return avg_loss, acc, f1


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels, all_probs = [], [], []

    for imgs, labels in tqdm(loader, desc="  Eval ", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        with autocast():
            logits = model(imgs)
            loss   = criterion(logits, labels)

        probs  = torch.softmax(logits, dim=1)[:, 1]
        preds  = logits.argmax(dim=1)
        total_loss += loss.item() * imgs.size(0)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    avg_loss  = total_loss / total
    acc       = accuracy_score(all_labels, all_preds)
    f1        = f1_score(all_labels, all_preds, average="binary", zero_division=0)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall    = recall_score(all_labels, all_preds, zero_division=0)

    return {
        "loss": avg_loss, "accuracy": acc, "f1": f1,
        "precision": precision, "recall": recall,
        "preds": all_preds, "labels": all_labels, "probs": all_probs,
    }


# ── Main training function ────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"Model:  {args.model}")

    # ── Weights & Biases ──────────────────────────────────────────────────────
    if not args.no_wandb:
        try:
            import wandb
            wandb.init(project="wildfire-detection", name=args.model,
                       config=vars(args))
            use_wandb = True
        except Exception:
            print("wandb not available — logging to file only.")
            use_wandb = False
    else:
        use_wandb = False

    # ── Data ─────────────────────────────────────────────────────────────────
    train_dl, val_dl, test_dl, class_weights = build_dataloaders(
        args.data_dir, batch_size=args.batch_size, num_workers=args.workers
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = build_model(args.model, pretrained=True).to(device)

    # ── Differential learning rates (backbone vs head) ────────────────────────
    if args.model == "vit":
        backbone_params = list(model.vit.parameters())
        head_params     = list(model.head.parameters())
    elif args.model == "deit":
        backbone_params = list(model.vit.parameters())
        head_params     = list(model.head.parameters())
    else:
        # For CNNs just use the full model with one LR
        backbone_params = list(model.parameters())
        head_params     = []

    param_groups = [{"params": backbone_params, "lr": args.backbone_lr,
                     "weight_decay": args.weight_decay}]
    if head_params:
        param_groups.append({"params": head_params, "lr": args.head_lr,
                              "weight_decay": args.weight_decay})

    optimizer = Adam(param_groups, betas=(0.9, 0.999), eps=1e-8)
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs=args.warmup_epochs,
        T_0=args.T_0,
        base_lr=args.backbone_lr,
    )

    # Weighted cross-entropy
    cw = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=cw)

    # Mixed precision
    scaler = GradScaler()

    # ── Training loop ─────────────────────────────────────────────────────────
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_f1, patience_counter = 0.0, 0
    history = []

    print(f"\nTraining for up to {args.epochs} epochs "
          f"(early stop patience={args.patience})\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc, train_f1 = train_one_epoch(
            model, train_dl, criterion, optimizer, scaler, device
        )
        val_metrics = evaluate(model, val_dl, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr_now  = scheduler.get_lr()

        log = {
            "epoch": epoch, "lr": lr_now,
            "train_loss": train_loss, "train_acc": train_acc, "train_f1": train_f1,
            "val_loss":   val_metrics["loss"],
            "val_acc":    val_metrics["accuracy"],
            "val_f1":     val_metrics["f1"],
            "val_precision": val_metrics["precision"],
            "val_recall":    val_metrics["recall"],
            "time_s": elapsed,
        }
        history.append(log)

        print(
            f"Epoch {epoch:3d}/{args.epochs}  "
            f"lr={lr_now:.2e}  "
            f"train_loss={train_loss:.4f}  train_f1={train_f1:.4f}  "
            f"val_f1={val_metrics['f1']:.4f}  "
            f"val_acc={val_metrics['accuracy']:.4f}  "
            f"({elapsed:.0f}s)"
        )

        if use_wandb:
            import wandb
            wandb.log(log)

        # ── Save best checkpoint ──────────────────────────────────────────────
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            patience_counter = 0
            ckpt_path = os.path.join(args.checkpoint_dir,
                                     f"best_{args.model}.pth")
            torch.save({
                "epoch":      epoch,
                "model_name": args.model,
                "state_dict": model.state_dict(),
                "val_f1":     best_f1,
                "val_acc":    val_metrics["accuracy"],
                "args":       vars(args),
            }, ckpt_path)
            print(f"  ✓ New best F1: {best_f1:.4f} — checkpoint saved.")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch} "
                      f"(no improvement for {args.patience} epochs).")
                break

    # ── Save training history ─────────────────────────────────────────────────
    hist_path = os.path.join(args.checkpoint_dir, f"history_{args.model}.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    # ── Final test evaluation ─────────────────────────────────────────────────
    print(f"\nLoading best checkpoint for test evaluation…")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    test_metrics = evaluate(model, test_dl, criterion, device)

    print("\n" + "="*55)
    print(f"TEST RESULTS  ({args.model})")
    print("="*55)
    print(f"  Accuracy  : {test_metrics['accuracy']:.4f}")
    print(f"  Precision : {test_metrics['precision']:.4f}")
    print(f"  Recall    : {test_metrics['recall']:.4f}")
    print(f"  F1-Score  : {test_metrics['f1']:.4f}")
    print("="*55)

    # Save test results
    result_path = os.path.join(args.checkpoint_dir, f"test_results_{args.model}.json")
    with open(result_path, "w") as f:
        result = {k: v for k, v in test_metrics.items()
                  if k not in ("preds", "labels", "probs")}
        json.dump(result, f, indent=2)

    if use_wandb:
        import wandb
        wandb.log({"test_" + k: v for k, v in result.items()})
        wandb.finish()

    return test_metrics


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model",          default="vit",
                   choices=["vit","resnet50","efficientnet","deit"])
    p.add_argument("--data_dir",       default="./data/raw")
    p.add_argument("--checkpoint_dir", default="./outputs/checkpoints")
    p.add_argument("--epochs",         type=int,   default=100)
    p.add_argument("--batch_size",     type=int,   default=32)
    p.add_argument("--backbone_lr",    type=float, default=3e-5)
    p.add_argument("--head_lr",        type=float, default=3e-4)
    p.add_argument("--weight_decay",   type=float, default=0.05)
    p.add_argument("--warmup_epochs",  type=int,   default=10)
    p.add_argument("--T_0",            type=int,   default=20)
    p.add_argument("--patience",       type=int,   default=15)
    p.add_argument("--workers",        type=int,   default=2)
    p.add_argument("--no_wandb",       action="store_true")
    args = p.parse_args()

    train(args)
