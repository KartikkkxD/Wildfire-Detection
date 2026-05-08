"""
evaluate.py
-----------
Load a saved checkpoint and run full evaluation:
  - Confusion matrix
  - ROC curve + AUC
  - Precision-Recall curve
  - Grad-CAM attention maps on sample patches
  - Per-model comparison table (if multiple checkpoints exist)

Usage:
    python evaluate.py --checkpoint ./outputs/checkpoints/best_vit.pth \
                       --data_dir   ./data/raw \
                       --output_dir ./outputs/evaluation
"""

import os
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, f1_score,
    classification_report
)
from tqdm import tqdm

from dataset import build_dataloaders, WildfireDataset, get_val_transforms
from model   import build_model


# ── Grad-CAM ─────────────────────────────────────────────────────────────────

def get_gradcam_vit(model, imgs, device, layer_idx: int = -1):
    """
    Lightweight Grad-CAM for ViT.
    Attaches hooks to the last (or specified) encoder block's attention.
    Returns saliency maps of shape (B, 224, 224).
    """
    model.eval()
    imgs = imgs.to(device)

    gradients, activations = [], []

    # Hook on the last transformer block
    block = list(model.vit.blocks)[layer_idx]

    def forward_hook(module, inp, out):
        activations.append(out.detach())

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    fh = block.register_forward_hook(forward_hook)
    bh = block.register_full_backward_hook(backward_hook)

    logits = model(imgs)
    target_class = logits.argmax(dim=1)

    model.zero_grad()
    one_hot = torch.zeros_like(logits)
    one_hot.scatter_(1, target_class.unsqueeze(1), 1.0)
    logits.backward(gradient=one_hot)

    fh.remove()
    bh.remove()

    # activations: (B, N+1, D); gradients: (B, N+1, D)
    act  = activations[0][:, 1:, :]   # remove [CLS] → (B, 196, 768)
    grad = gradients[0][:, 1:, :]

    weights = grad.mean(dim=2, keepdim=True)          # (B, 196, 1)
    cam     = (weights * act).sum(dim=2)              # (B, 196)
    cam     = torch.relu(cam)

    # Reshape to (B, 14, 14) and upsample to (B, 224, 224)
    B = cam.shape[0]
    cam = cam.reshape(B, 14, 14)
    cam = torch.nn.functional.interpolate(
        cam.unsqueeze(1), size=(224, 224), mode="bilinear", align_corners=False
    ).squeeze(1)

    # Normalize each map to [0, 1]
    for i in range(B):
        mn, mx = cam[i].min(), cam[i].max()
        if mx > mn:
            cam[i] = (cam[i] - mn) / (mx - mn)

    return cam.cpu().numpy()


# ── Plotting helpers ──────────────────────────────────────────────────────────

def plot_confusion_matrix(cm, classes, output_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes, ax=ax,
                linewidths=0.5, cbar_kws={"shrink": 0.8})
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True",      fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, pad=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_roc_curve(fpr, tpr, roc_auc, output_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, color="#185FA5",
            label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="#888780", lw=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC Curve",            fontsize=14, pad=12)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_pr_curve(precision, recall, output_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, lw=2, color="#3B6D11")
    ax.set_xlabel("Recall",    fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve", fontsize=14, pad=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_gradcam(imgs_np, cams, labels, preds, output_path, n=8):
    """Show n sample patches with their Grad-CAM overlays."""
    n = min(n, len(imgs_np))
    fig = plt.figure(figsize=(n * 2.5, 5))
    gs  = gridspec.GridSpec(2, n, hspace=0.1, wspace=0.05)

    for i in range(n):
        # Use first 3 channels (Red, NIR, SWIR) as RGB for display
        rgb = imgs_np[i][[0, 1, 2]].transpose(1, 2, 0)
        rgb = np.clip(rgb, 0, 1)
        cam = cams[i]

        ax_img = fig.add_subplot(gs[0, i])
        ax_img.imshow(rgb)
        ax_img.set_title(
            f"{'Fire' if labels[i]==1 else 'No-fire'}\n"
            f"({'✓' if labels[i]==preds[i] else '✗'})",
            fontsize=9
        )
        ax_img.axis("off")

        ax_cam = fig.add_subplot(gs[1, i])
        ax_cam.imshow(rgb)
        ax_cam.imshow(cam, alpha=0.55, cmap="jet")
        ax_cam.axis("off")
        if i == 0:
            ax_cam.set_title("Grad-CAM", fontsize=9)

    plt.suptitle("Top: satellite patch | Bottom: attention heatmap",
                 fontsize=10, y=1.01)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def plot_training_history(history_path, output_path):
    with open(history_path) as f:
        hist = json.load(f)
    epochs    = [h["epoch"]    for h in hist]
    val_f1    = [h["val_f1"]   for h in hist]
    train_f1  = [h["train_f1"] for h in hist]
    val_loss  = [h["val_loss"] for h in hist]
    train_loss= [h["train_loss"]for h in hist]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, train_f1, label="Train F1", color="#185FA5")
    ax1.plot(epochs, val_f1,   label="Val F1",   color="#BA7517")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("F1-Score")
    ax1.set_title("F1-Score over Training"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, train_loss, label="Train Loss", color="#185FA5")
    ax2.plot(epochs, val_loss,   label="Val Loss",   color="#BA7517")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.set_title("Loss over Training"); ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


# ── Main evaluation ───────────────────────────────────────────────────────────

def evaluate_checkpoint(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    # Load checkpoint
    ckpt       = torch.load(args.checkpoint, map_location=device)
    model_name = ckpt.get("model_name", "vit")
    print(f"\nEvaluating: {model_name}  (epoch {ckpt['epoch']}, "
          f"saved val_f1={ckpt['val_f1']:.4f})")

    model = build_model(model_name).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Data
    _, _, test_dl, _ = build_dataloaders(
        args.data_dir, batch_size=args.batch_size, num_workers=2
    )

    criterion = nn.CrossEntropyLoss()
    all_preds, all_labels, all_probs = [], [], []
    sample_imgs, sample_labels, sample_preds = [], [], []

    with torch.no_grad():
        for imgs, labels in tqdm(test_dl, desc="Test inference"):
            imgs, labels = imgs.to(device), labels.to(device)
            with autocast():
                logits = model(imgs)
            probs  = torch.softmax(logits, dim=1)[:, 1]
            preds  = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            # Collect samples for Grad-CAM
            if len(sample_imgs) < 16:
                sample_imgs.append(imgs.cpu())
                sample_labels.extend(labels.cpu().numpy())
                sample_preds.extend(preds.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    # ── Metrics ───────────────────────────────────────────────────────────────
    print("\n" + classification_report(all_labels, all_preds,
                                       target_names=["No-fire", "Fire"]))

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(
        cm, ["No-fire", "Fire"],
        os.path.join(args.output_dir, f"confusion_matrix_{model_name}.png")
    )

    # ── ROC curve ─────────────────────────────────────────────────────────────
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc     = auc(fpr, tpr)
    plot_roc_curve(fpr, tpr, roc_auc,
                   os.path.join(args.output_dir, f"roc_{model_name}.png"))

    # ── Precision-Recall curve ────────────────────────────────────────────────
    precision, recall, _ = precision_recall_curve(all_labels, all_probs)
    plot_pr_curve(precision, recall,
                  os.path.join(args.output_dir, f"pr_curve_{model_name}.png"))

    # ── Grad-CAM (ViT only) ───────────────────────────────────────────────────
    if model_name == "vit" and len(sample_imgs) > 0:
        print("\nGenerating Grad-CAM maps…")
        sample_batch = torch.cat(sample_imgs[:2], dim=0)[:8]
        cams = get_gradcam_vit(model, sample_batch, device)
        plot_gradcam(
            sample_batch.numpy(), cams,
            sample_labels[:8], sample_preds[:8],
            os.path.join(args.output_dir, "gradcam_samples.png")
        )

    # ── Training history ──────────────────────────────────────────────────────
    hist_path = args.checkpoint.replace(f"best_{model_name}.pth",
                                        f"history_{model_name}.json")
    if os.path.exists(hist_path):
        plot_training_history(hist_path,
                              os.path.join(args.output_dir,
                                           f"training_history_{model_name}.png"))

    # ── Save full results ─────────────────────────────────────────────────────
    results = {
        "model": model_name,
        "accuracy":  float((all_preds == all_labels).mean()),
        "f1":        float(f1_score(all_labels, all_preds, zero_division=0)),
        "auc_roc":   float(roc_auc),
        "confusion_matrix": cm.tolist(),
    }
    with open(os.path.join(args.output_dir, f"results_{model_name}.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",  required=True)
    p.add_argument("--data_dir",    default="./data/raw")
    p.add_argument("--output_dir",  default="./outputs/evaluation")
    p.add_argument("--batch_size",  type=int, default=32)
    args = p.parse_args()
    evaluate_checkpoint(args)
