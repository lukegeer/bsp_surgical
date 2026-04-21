"""Small CNN over (RGB + seg one-hot + depth) that preserves spatial
information. No DINOv2 — the segmentation masks already provide
pixel-perfect semantic localization, and depth gives 3D structure."""
import numpy as np
import torch
import torch.nn as nn


NEEDLEPICK_SEG_MAP: dict[int, int] = {
    1: 0,          # psm (robot + gripper)
    5: 1,          # needle
    4: 2,          # tray pad
    3: 3,          # goal sphere
    2: 4,          # table
    0: 5,          # plane
    16777215: 6,   # void / sky
    # channel 7 = "other" (catch-all)
}


def seg_to_onehot(seg_map: np.ndarray, num_channels: int = 8,
                  fixed_map: dict | None = None) -> np.ndarray:
    """One-hot encode PyBullet seg_map into num_channels channels.

    If fixed_map is provided, body_id -> channel is fixed (keeps channel
    semantics stable across scenes — required for visuomotor learning
    when object positions vary). If None, falls back to legacy
    per-image frequency ranking."""
    body_ids = (seg_map & 0xFFFFFF).astype(np.int32)
    out = np.zeros((num_channels, *seg_map.shape), dtype=np.float32)
    if fixed_map is not None:
        assigned = np.zeros_like(body_ids, dtype=bool)
        for bid, ch in fixed_map.items():
            if 0 <= ch < num_channels:
                mask = (body_ids == bid)
                out[ch] = np.maximum(out[ch], mask.astype(np.float32))
                assigned |= mask
        out[num_channels - 1] = np.maximum(
            out[num_channels - 1], (~assigned).astype(np.float32))
        return out
    ids, counts = np.unique(body_ids, return_counts=True)
    order = np.argsort(-counts)
    top_ids = ids[order][:num_channels]
    for ch, bid in enumerate(top_ids):
        out[ch] = (body_ids == bid).astype(np.float32)
    return out


class RGBDSegEncoder(nn.Module):
    """Input: (B, 3+num_seg+1, H, W). Output: (B, feature_dim) flat feature.

    Shrunk from the original 22M-param version: we use a 1x1 conv to
    squeeze the 256-channel 8x8 feature map down to 32 channels *before*
    flattening, so the projection Linear is 2048->feature_dim instead of
    16384->feature_dim. Dropout in the head guards against memorizing
    the small (~20k-pair) training set.
    """

    def __init__(
        self,
        num_seg_channels: int = 8,
        resolution: int = 128,
        feature_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        in_ch = 3 + num_seg_channels + 1  # RGB + seg one-hot + depth
        # 128 -> 64 -> 32 -> 16 -> 8 spatial
        self.backbone = nn.Sequential(
            nn.Conv2d(in_ch, 32, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        spatial = resolution // 16  # 8 for 128
        self.squeeze = nn.Sequential(
            nn.Conv2d(256, 32, 1),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(32 * spatial * spatial, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, feature_dim),
        )
        self.feature_dim = feature_dim
        self.num_seg_channels = num_seg_channels

    def forward(self, rgb: torch.Tensor, seg_onehot: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        x = torch.cat([rgb, seg_onehot, depth], dim=1)
        x = self.backbone(x)
        x = self.squeeze(x)
        return self.head(x)
