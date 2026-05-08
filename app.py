"""
app.py
------
Streamlit demo: upload a satellite image patch → get fire prediction + Grad-CAM.

Run:
    streamlit run app.py -- --checkpoint ./outputs/checkpoints/best_vit.pth
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import io

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Wildfire Detection — ViT Demo",
    page_icon="🔥",
    layout="wide",
)

# ── Load model (cached) ───────────────────────────────────────────────────────
@st.cache_resource
def load_model(checkpoint_path: str, device):
    sys.path.insert(0, os.path.dirname(__file__))
    from model import build_model

    ckpt       = torch.load(checkpoint_path, map_location=device)
    model_name = ckpt.get("model_name", "vit")
    model      = build_model(model_name).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, model_name, ckpt.get("val_f1", 0.0)


def preprocess_upload(uploaded_file) -> np.ndarray:
    """
    Accept a PNG/JPG image and convert to (1, 6, 224, 224) float32 tensor.
    For demo purposes: load as RGB, replicate to 6 channels, normalize.
    In real use: load 6-band GeoTIFF with rasterio.
    """
    img  = Image.open(uploaded_file).convert("RGB").resize((224, 224))
    arr  = np.array(img, dtype=np.float32) / 255.0   # (224, 224, 3)
    # Replicate to 6 channels (R, G, B, R, G, B) — placeholder for real bands
    arr6 = np.concatenate([arr, arr], axis=2)[:, :, :6]  # (224, 224, 6)
    tensor = torch.from_numpy(arr6.transpose(2, 0, 1)).unsqueeze(0)  # (1,6,224,224)
    return tensor, arr


def get_gradcam(model, tensor, device):
    tensor = tensor.to(device)
    gradients, activations = [], []

    block = list(model.vit.blocks)[-1]

    fh = block.register_forward_hook(lambda m, i, o: activations.append(o.detach()))
    bh = block.register_full_backward_hook(lambda m, gi, go: gradients.append(go[0].detach()))

    logits = model(tensor)
    model.zero_grad()
    logits[0, logits.argmax()].backward()
    fh.remove(); bh.remove()

    act  = activations[0][0, 1:, :]   # (196, 768)
    grad = gradients[0][0, 1:, :]
    cam  = (grad.mean(dim=1, keepdim=True) * act).sum(dim=1)
    cam  = torch.relu(cam).reshape(14, 14)
    cam  = torch.nn.functional.interpolate(
        cam.unsqueeze(0).unsqueeze(0), size=(224, 224),
        mode="bilinear", align_corners=False
    ).squeeze().cpu().numpy()

    mn, mx = cam.min(), cam.max()
    if mx > mn:
        cam = (cam - mn) / (mx - mn)
    return cam, logits.softmax(dim=1)[0].detach().cpu().numpy()


def overlay_cam(rgb: np.ndarray, cam: np.ndarray, alpha=0.5) -> np.ndarray:
    heatmap = cm.jet(cam)[:, :, :3]  # (224,224,3)
    overlay = (1 - alpha) * rgb + alpha * heatmap
    return np.clip(overlay, 0, 1)


# ── UI ────────────────────────────────────────────────────────────────────────

def main():
    st.title("🔥 Wildfire Detection — Vision Transformer Demo")
    st.markdown(
        "Upload a satellite image patch and the ViT-B/16 model will predict "
        "whether it contains an active fire, along with a Grad-CAM attention map "
        "showing which regions influenced the decision."
    )

    # Sidebar
    with st.sidebar:
        st.header("Model Info")
        checkpoint = st.text_input(
            "Checkpoint path",
            value="./outputs/checkpoints/best_vit.pth"
        )
        device_name = st.selectbox("Device", ["cpu", "cuda"])
        device = torch.device(device_name if torch.cuda.is_available() else "cpu")
        threshold = st.slider("Detection threshold", 0.0, 1.0, 0.75, 0.01)
        st.markdown("---")
        st.markdown("**Bands (6-channel input)**")
        st.markdown("1. Red (~0.65 µm)\n2. NIR (~0.85 µm)\n3. SWIR (~2.1 µm)\n"
                    "4. Brightness Temp\n5. NDVI\n6. NBR")

    # Load model
    if not os.path.exists(checkpoint):
        st.warning(
            f"Checkpoint not found at `{checkpoint}`. "
            "Train the model first with `python train.py --model vit`."
        )
        st.stop()

    model, model_name, val_f1 = load_model(checkpoint, device)

    with st.sidebar:
        st.success(f"Model: **{model_name}**\nBest val F1: **{val_f1:.4f}**")

    # Upload
    uploaded = st.file_uploader(
        "Upload a satellite image patch (PNG or JPG)",
        type=["png", "jpg", "jpeg", "tif"],
    )

    if uploaded is not None:
        tensor, rgb = preprocess_upload(uploaded)

        with st.spinner("Running inference + Grad-CAM…"):
            cam, probs = get_gradcam(model, tensor, device)

        fire_prob   = float(probs[1])
        nofire_prob = float(probs[0])
        predicted   = "FIRE" if fire_prob >= threshold else "NO FIRE"

        # Result banner
        if predicted == "FIRE":
            st.error(f"🔥 **{predicted}** — confidence: {fire_prob:.1%}")
        else:
            st.success(f"✅ **{predicted}** — confidence: {nofire_prob:.1%}")

        # Probability bar
        st.markdown("**Class probabilities**")
        col1, col2 = st.columns(2)
        col1.metric("Fire",    f"{fire_prob:.1%}")
        col2.metric("No-fire", f"{nofire_prob:.1%}")
        st.progress(fire_prob)

        # Images
        st.markdown("---")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.subheader("Input patch")
            st.image(rgb, use_column_width=True, clamp=True)

        with c2:
            st.subheader("Grad-CAM heatmap")
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(cam, cmap="jet")
            ax.axis("off")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
            st.image(buf, use_column_width=True)
            plt.close()

        with c3:
            st.subheader("Overlay")
            overlay = overlay_cam(rgb, cam)
            st.image(overlay, use_column_width=True, clamp=True)

        st.markdown(
            "> **Reading the heatmap**: red/yellow regions are where the model "
            "focused most attention. For correct fire detections, these should "
            "align with thermally active pixels and smoke plume boundaries."
        )

    else:
        st.info("Upload a satellite image patch to start.")

        # Show example with synthetic data
        with st.expander("See a synthetic example"):
            st.markdown("Below is what the output looks like with a random patch "
                        "(results are meaningless without real satellite data).")
            fake_rgb = np.random.rand(224, 224, 3).astype(np.float32)
            fake_cam = np.random.rand(224, 224).astype(np.float32)
            overlay  = overlay_cam(fake_rgb, fake_cam)
            c1, c2 = st.columns(2)
            c1.image(fake_rgb,  caption="Input patch",  use_column_width=True)
            c2.image(overlay,   caption="Overlay",       use_column_width=True)


if __name__ == "__main__":
    main()
