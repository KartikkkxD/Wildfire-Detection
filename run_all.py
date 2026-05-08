"""
run_all.py
----------
Trains all four models and prints a comparison table.

Usage:
    python run_all.py --data_dir ./data/raw --epochs 100
"""

import subprocess
import json
import os
import argparse


MODELS = ["vit", "resnet50", "efficientnet", "deit"]


def run_all(args):
    results = {}

    for model in MODELS:
        print(f"\n{'='*55}")
        print(f"  Training: {model}")
        print(f"{'='*55}")

        cmd = [
            "python", "train.py",
            "--model",          model,
            "--data_dir",       args.data_dir,
            "--checkpoint_dir", args.checkpoint_dir,
            "--epochs",         str(args.epochs),
            "--batch_size",     str(args.batch_size),
            "--no_wandb",
        ]
        subprocess.run(cmd, check=True)

        result_path = os.path.join(args.checkpoint_dir,
                                   f"test_results_{model}.json")
        if os.path.exists(result_path):
            with open(result_path) as f:
                results[model] = json.load(f)

    # ── Print comparison table ─────────────────────────────────────────────────
    print("\n\n" + "="*70)
    print("RESULTS COMPARISON")
    print("="*70)
    header = f"{'Model':<18} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}"
    print(header)
    print("-"*70)
    for model, r in results.items():
        print(
            f"{model:<18} "
            f"{r.get('accuracy',0):>10.4f} "
            f"{r.get('precision',0):>10.4f} "
            f"{r.get('recall',0):>10.4f} "
            f"{r.get('f1',0):>10.4f}"
        )
    print("="*70)

    # Save combined results
    out_path = os.path.join(args.checkpoint_dir, "all_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved combined results to {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",       default="./data/raw")
    p.add_argument("--checkpoint_dir", default="./outputs/checkpoints")
    p.add_argument("--epochs",         type=int, default=100)
    p.add_argument("--batch_size",     type=int, default=32)
    args = p.parse_args()
    run_all(args)
