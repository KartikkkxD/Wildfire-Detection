"""
dataset.py
----------
PyTorch Dataset for wildfire satellite patches.
Handles loading .npy patch files, augmentation, and train/val/test splitting.
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ── Augmentation pipelines ────────────────────────────────────────────────────

def get_train_transforms():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.6, border_mode=0),
        A.RandomBrightnessContrast(
            brightness_limit=0.2, contrast_limit=0.2, p=0.5
        ),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        A.GridDistortion(p=0.3),
        A.ElasticTransform(p=0.2),
        A.CoarseDropout(
            max_holes=4, max_height=16, max_width=16,
            min_holes=1, fill_value=0, p=0.4
        ),
        ToTensorV2(),
    ])


def get_val_transforms():
    return A.Compose([ToTensorV2()])


def channel_dropout(x: torch.Tensor, p: float = 0.15) -> torch.Tensor:
    """Randomly zero out one spectral channel with probability p."""
    if torch.rand(1).item() < p:
        ch = torch.randint(0, x.shape[0], (1,)).item()
        x[ch] = 0.0
    return x


# ── Dataset class ─────────────────────────────────────────────────────────────

class WildfireDataset(Dataset):
    """
    Loads 224×224 × 6-channel .npy patches.
    Expected directory structure:
        data/raw/
            fire/       *.npy
            nonfire/    *.npy
            metadata.json   (optional, used for stratified splits)
    """

    def __init__(self, file_paths, labels, transform=None, channel_drop=False):
        self.file_paths   = file_paths
        self.labels       = labels
        self.transform    = transform
        self.channel_drop = channel_drop

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        arr   = np.load(self.file_paths[idx]).astype(np.float32)  # (224,224,6)
        label = int(self.labels[idx])

        # Albumentations expects HWC uint8 or float32
        if self.transform:
            augmented = self.transform(image=arr)
            arr = augmented["image"]              # (6, 224, 224) tensor
        else:
            arr = torch.from_numpy(arr.transpose(2, 0, 1))  # CHW

        if self.channel_drop:
            arr = channel_dropout(arr)

        return arr, torch.tensor(label, dtype=torch.long)


# ── Builder function ───────────────────────────────────────────────────────────

def build_dataloaders(data_dir: str, batch_size: int = 32,
                      val_split: float = 0.15, test_split: float = 0.15,
                      num_workers: int = 2, seed: int = 42):
    """
    Scans data_dir/fire/ and data_dir/nonfire/, performs stratified splits,
    and returns train / val / test DataLoaders + class weights tensor.
    """
    fire_dir    = os.path.join(data_dir, "fire")
    nonfire_dir = os.path.join(data_dir, "nonfire")

    fire_files    = sorted([os.path.join(fire_dir, f)
                            for f in os.listdir(fire_dir) if f.endswith(".npy")])
    nonfire_files = sorted([os.path.join(nonfire_dir, f)
                            for f in os.listdir(nonfire_dir) if f.endswith(".npy")])

    all_files  = fire_files + nonfire_files
    all_labels = [1] * len(fire_files) + [0] * len(nonfire_files)

    print(f"Dataset: {len(fire_files)} fire  |  {len(nonfire_files)} non-fire")

    # Stratified train / temp split
    train_files, temp_files, train_labels, temp_labels = train_test_split(
        all_files, all_labels,
        test_size=val_split + test_split,
        stratify=all_labels,
        random_state=seed,
    )

    # Stratified val / test split from temp
    relative_test = test_split / (val_split + test_split)
    val_files, test_files, val_labels, test_labels = train_test_split(
        temp_files, temp_labels,
        test_size=relative_test,
        stratify=temp_labels,
        random_state=seed,
    )

    print(f"Split  → train: {len(train_files)} | val: {len(val_files)} | test: {len(test_files)}")

    # Datasets
    train_ds = WildfireDataset(train_files, train_labels,
                               transform=get_train_transforms(),
                               channel_drop=True)
    val_ds   = WildfireDataset(val_files,   val_labels,
                               transform=get_val_transforms())
    test_ds  = WildfireDataset(test_files,  test_labels,
                               transform=get_val_transforms())

    # Weighted sampler to handle class imbalance
    class_counts = np.bincount(train_labels)
    sample_weights = [1.0 / class_counts[l] for l in train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights),
                                    replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              sampler=sampler, num_workers=num_workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    # Class weights for loss function
    total = len(train_labels)
    class_weights = torch.tensor(
        [total / (2 * class_counts[0]), total / (2 * class_counts[1])],
        dtype=torch.float32
    )

    return train_loader, val_loader, test_loader, class_weights


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "./data/raw"

    # Generate synthetic patches for testing if no real data yet
    if not os.path.exists(f"{data_dir}/fire"):
        print("No real data found. Generating 20 synthetic patches for testing…")
        os.makedirs(f"{data_dir}/fire",    exist_ok=True)
        os.makedirs(f"{data_dir}/nonfire", exist_ok=True)
        for i in range(10):
            np.save(f"{data_dir}/fire/fire_{i:04d}.npy",
                    np.random.rand(224, 224, 6).astype(np.float32))
            np.save(f"{data_dir}/nonfire/nonfire_{i:04d}.npy",
                    np.random.rand(224, 224, 6).astype(np.float32))

    train_dl, val_dl, test_dl, cw = build_dataloaders(data_dir, batch_size=4)
    imgs, labels = next(iter(train_dl))
    print(f"Batch shape: {imgs.shape}  Labels: {labels}")
    print(f"Class weights: {cw}")
