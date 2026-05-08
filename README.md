# Wildfire Detection — ViT-B/16

End-to-end forest fire detection from multispectral satellite imagery
using Vision Transformer deep learning models.

---

## Project Structure

```
wildfire_detection/
├── gee_collect.py   ← Step 1: Download satellite data from Google Earth Engine
├── dataset.py       ← Step 2: PyTorch dataset + augmentation pipeline
├── model.py         ← Step 3: ViT-B/16 + CNN baselines (all 6-channel)
├── train.py         ← Step 4: Full training loop with warmup + early stopping
├── evaluate.py      ← Step 5: Confusion matrix, ROC, Grad-CAM visualisation
├── run_all.py       ← Step 6: Train all models + comparison table
├── app.py           ← Step 7: Streamlit demo interface
├── requirements.txt
└── data/
    └── raw/
        ├── fire/        ← .npy patches, label = 1
        └── nonfire/     ← .npy patches, label = 0
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Authenticate Google Earth Engine (one-time)

```bash
earthengine authenticate
```

This opens a browser. Sign in with the Google account linked to your
GEE project. Copy the token back into the terminal.

### 3. Collect satellite data

```bash
python gee_collect.py --output_dir ./data/raw --n_fire 500 --n_nonfire 500
```

Downloads 224×224 Landsat 8 patches for known fire events and
clear-sky locations. Saves as `.npy` files (6 bands each).

Expected time: 30–60 minutes depending on GEE quota.

> **No GEE access yet?** Run `dataset.py` directly to generate
> synthetic patches and verify the pipeline works end-to-end:
> ```bash
> python dataset.py ./data/raw
> ```

### 4. Train the ViT model

```bash
python train.py --model vit --data_dir ./data/raw --epochs 100
```

- Checkpoints saved to `./outputs/checkpoints/best_vit.pth`
- Training history saved to `./outputs/checkpoints/history_vit.json`

**On Google Colab / Kaggle:**
Upload this folder, install requirements, then run the same command.
Training on a T4 GPU takes approximately 8–14 hours for 100 epochs.

### 5. Train baseline models (optional but recommended)

```bash
python train.py --model resnet50     --data_dir ./data/raw
python train.py --model efficientnet --data_dir ./data/raw
python train.py --model deit         --data_dir ./data/raw
```

Or train all at once:
```bash
python run_all.py --data_dir ./data/raw --epochs 100
```

### 6. Evaluate and generate plots

```bash
python evaluate.py \
    --checkpoint ./outputs/checkpoints/best_vit.pth \
    --data_dir   ./data/raw \
    --output_dir ./outputs/evaluation
```

Generates:
- `confusion_matrix_vit.png`
- `roc_vit.png`
- `pr_curve_vit.png`
- `gradcam_samples.png`
- `training_history_vit.png`

### 7. Run the demo app

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. Upload any satellite patch image
to get a fire probability score and Grad-CAM attention map.

---

## Model Architecture

```
Input: 224×224 × 6 channels
       [Red, NIR, SWIR, Brightness Temp, NDVI, NBR]
         ↓
Patch Embedding (16×16 patches → 196 tokens, dim=768)
         ↓
Positional Encoding (learnable, 196 positions)
         ↓
[CLS] token prepended → sequence length 197
         ↓
Transformer Encoder × 12 blocks
  Each block: LayerNorm → 12-head Self-Attention → Residual
              LayerNorm → MLP (GELU, dim=3072)   → Residual
         ↓
[CLS] token → Dropout(0.1) → Linear(768 → 2)
         ↓
Output: fire probability (softmax)
```

**Parameters:** ~86 million  
**Pretraining:** ImageNet-21k  
**Input modification:** 6-channel patch embedding initialized by  
averaging pretrained RGB weights (Touvron et al., 2021)

---

## Training Configuration

| Setting            | Value                          |
|--------------------|-------------------------------|
| Optimizer          | Adam (β₁=0.9, β₂=0.999)      |
| Backbone LR        | 3 × 10⁻⁵                     |
| Head LR            | 3 × 10⁻⁴                     |
| Weight decay       | 0.05                          |
| LR schedule        | Cosine annealing + warm restart|
| Warmup epochs      | 10                            |
| Gradient clip      | max norm 1.0                  |
| Batch size         | 32                            |
| Max epochs         | 100                           |
| Early stopping     | patience 15 (val F1)          |
| Mixed precision    | FP16                          |
| Loss               | Weighted cross-entropy        |

---

## Augmentation Pipeline

Applied stochastically every training epoch via Albumentations:

1. Horizontal and vertical flip (p=0.5 each)
2. Random rotation ±30° (p=0.6)
3. Brightness/contrast ×0.8–1.2 (p=0.5)
4. Gaussian blur, kernel 3/5/7 px (p=0.3)
5. Grid distortion (p=0.3)
6. Elastic transform (p=0.2)
7. Cutout 16×16 px, up to 4 holes (p=0.4)
8. Random channel dropout (p=0.15, applied in dataset)

---

## Spectral Bands Used

| Channel | Wavelength    | Fire relevance                                      |
|---------|---------------|-----------------------------------------------------|
| Red     | ~0.65 µm      | Chlorophyll absorption; drops in burned vegetation  |
| NIR     | ~0.85 µm      | Canopy structure; depressed by fire stress          |
| SWIR    | ~2.1 µm       | Primary active fire channel; strong thermal emission|
| BT      | TIR           | Surface temperature; fire pixels exceed 340 K       |
| NDVI    | (NIR-R)/(NIR+R)| Greenness index; drops sharply at burn             |
| NBR     | (NIR-S)/(NIR+S)| Burn severity; negative for freshly burned areas   |

---

## Expected Results (from report)

| Model          | Accuracy | Precision | Recall | F1     | AUC-ROC |
|----------------|----------|-----------|--------|--------|---------|
| ResNet-50      | 89.4%    | 87.2%     | 88.9%  | 88.0%  | 0.941   |
| EfficientNet-B3| 91.7%    | 90.1%     | 91.3%  | 90.7%  | 0.958   |
| DeiT-Small     | 92.8%    | 91.5%     | 92.7%  | 92.1%  | 0.967   |
| **ViT-B/16**   |**94.6%** |**93.8%**  |**94.2%**|**94.0%**|**0.979**|

---

## Enabling Weights & Biases Logging

```bash
pip install wandb
wandb login          # paste your API key from wandb.ai
python train.py --model vit --data_dir ./data/raw
```

Training curves, metrics, and hyperparameters will appear live
in your wandb dashboard at wandb.ai.

---

## Common Issues

**Out of GPU memory:**  
Reduce batch size: `--batch_size 16` or `--batch_size 8`

**GEE quota exceeded:**  
GEE free tier has export limits. Wait 24 hours or reduce `--n_fire`.

**Model diverges on first epoch:**  
Make sure `--warmup_epochs 10` is set. Without warmup, pretrained
attention weights receive updates that are too large in epoch 1.

**rasterio import error:**  
```bash
pip install rasterio --no-binary rasterio
```
Or on Colab: `apt-get install libgdal-dev && pip install rasterio`

---

## References

- Dosovitskiy et al. (2021). An image is worth 16×16 words. ICLR.
- He et al. (2016). Deep residual learning for image recognition. CVPR.
- Touvron et al. (2021). Training data-efficient image transformers. ICML.
- Tan & Le (2019). EfficientNet: Rethinking model scaling. ICML.
- Buslaev et al. (2020). Albumentations. Information, 11(2), 125.
