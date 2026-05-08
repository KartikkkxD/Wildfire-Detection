"""
model.py
--------
Vision Transformer (ViT-B/16) modified for 6-channel multispectral input.
Also includes ResNet-50 and EfficientNet-B3 baselines for comparison.
"""

import torch
import torch.nn as nn
import timm


# ── ViT-B/16 with 6-channel input ────────────────────────────────────────────

class WildfireViT(nn.Module):
    """
    ViT-B/16 fine-tuned for 6-channel satellite fire detection.
    Pretrained on ImageNet-21k; patch embedding extended to 6 channels
    using weight-averaging initialization (Touvron et al., 2021).
    """

    def __init__(self, num_classes: int = 2, in_channels: int = 6,
                 pretrained: bool = True, dropout: float = 0.1):
        super().__init__()

        # Load pretrained ViT-B/16 (3-channel)
        self.vit = timm.create_model(
            "vit_base_patch16_224",
            pretrained=pretrained,
            num_classes=0,          # remove head; we add our own
            drop_rate=dropout,
        )

        # ── Extend patch embedding from 3 → in_channels ──────────────────────
        old_proj = self.vit.patch_embed.proj  # Conv2d(3, 768, 16, 16)
        old_weight = old_proj.weight.data     # (768, 3, 16, 16)

        new_proj = nn.Conv2d(in_channels, old_proj.out_channels,
                             kernel_size=old_proj.kernel_size,
                             stride=old_proj.stride,
                             padding=old_proj.padding,
                             bias=(old_proj.bias is not None))

        with torch.no_grad():
            # Tile the RGB weights across the extra channels, then average
            # so the initial magnitude matches the pretrained 3-channel scale
            repeats = (in_channels + 2) // 3   # ceil(6/3) = 2
            tiled   = old_weight.repeat(1, repeats, 1, 1)[:, :in_channels, :, :]
            new_proj.weight.data = tiled / repeats
            if old_proj.bias is not None:
                new_proj.bias.data = old_proj.bias.data.clone()

        self.vit.patch_embed.proj = new_proj

        # ── Classification head ───────────────────────────────────────────────
        embed_dim = self.vit.embed_dim   # 768 for ViT-B
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.vit.forward_features(x)   # (B, N+1, 768)
        cls_tok  = features[:, 0]                 # (B, 768) — [CLS] token
        return self.head(cls_tok)


# ── ResNet-50 baseline ────────────────────────────────────────────────────────

class WildfireResNet(nn.Module):
    """ResNet-50 with 6-channel input for apples-to-apples comparison."""

    def __init__(self, num_classes: int = 2, in_channels: int = 6,
                 pretrained: bool = True):
        super().__init__()
        self.model = timm.create_model(
            "resnet50", pretrained=pretrained, num_classes=num_classes
        )
        # Replace first conv: 3→6 channels
        old_conv = self.model.conv1
        new_conv = nn.Conv2d(in_channels, old_conv.out_channels,
                             kernel_size=old_conv.kernel_size,
                             stride=old_conv.stride,
                             padding=old_conv.padding,
                             bias=False)
        with torch.no_grad():
            repeats  = (in_channels + 2) // 3
            tiled    = old_conv.weight.data.repeat(1, repeats, 1, 1)[:, :in_channels]
            new_conv.weight.data = tiled / repeats
        self.model.conv1 = new_conv

    def forward(self, x):
        return self.model(x)


# ── EfficientNet-B3 baseline ──────────────────────────────────────────────────

class WildfireEfficientNet(nn.Module):
    """EfficientNet-B3 with 6-channel input."""

    def __init__(self, num_classes: int = 2, in_channels: int = 6,
                 pretrained: bool = True):
        super().__init__()
        self.model = timm.create_model(
            "efficientnet_b3", pretrained=pretrained, num_classes=num_classes
        )
        old_conv = self.model.conv_stem
        new_conv = nn.Conv2d(in_channels, old_conv.out_channels,
                             kernel_size=old_conv.kernel_size,
                             stride=old_conv.stride,
                             padding=old_conv.padding,
                             bias=False)
        with torch.no_grad():
            repeats  = (in_channels + 2) // 3
            tiled    = old_conv.weight.data.repeat(1, repeats, 1, 1)[:, :in_channels]
            new_conv.weight.data = tiled / repeats
        self.model.conv_stem = new_conv

    def forward(self, x):
        return self.model(x)


# ── DeiT-Small baseline ───────────────────────────────────────────────────────

class WildfireDeiT(nn.Module):
    """DeiT-Small with 6-channel input."""

    def __init__(self, num_classes: int = 2, in_channels: int = 6,
                 pretrained: bool = True):
        super().__init__()
        self.vit = timm.create_model(
            "deit_small_patch16_224",
            pretrained=pretrained,
            num_classes=0,
        )
        old_proj    = self.vit.patch_embed.proj
        old_weight  = old_proj.weight.data
        new_proj    = nn.Conv2d(in_channels, old_proj.out_channels,
                                kernel_size=old_proj.kernel_size,
                                stride=old_proj.stride)
        with torch.no_grad():
            repeats = (in_channels + 2) // 3
            tiled   = old_weight.repeat(1, repeats, 1, 1)[:, :in_channels]
            new_proj.weight.data = tiled / repeats
        self.vit.patch_embed.proj = new_proj
        embed_dim = self.vit.embed_dim
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        feat = self.vit.forward_features(x)
        return self.head(feat[:, 0])


# ── Factory function ──────────────────────────────────────────────────────────

def build_model(name: str = "vit", pretrained: bool = True,
                num_classes: int = 2, in_channels: int = 6) -> nn.Module:
    """
    name: one of "vit", "resnet50", "efficientnet", "deit"
    """
    builders = {
        "vit":          WildfireViT,
        "resnet50":     WildfireResNet,
        "efficientnet": WildfireEfficientNet,
        "deit":         WildfireDeiT,
    }
    if name not in builders:
        raise ValueError(f"Unknown model: {name}. Choose from {list(builders)}")
    return builders[name](num_classes=num_classes, in_channels=in_channels,
                          pretrained=pretrained)


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    x = torch.randn(2, 6, 224, 224)
    for name in ["vit", "resnet50", "efficientnet", "deit"]:
        m = build_model(name, pretrained=False)
        out = m(x)
        params = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"{name:15s} → output: {out.shape}  params: {params:.1f}M")
