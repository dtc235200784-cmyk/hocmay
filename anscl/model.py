"""Bộ mã hóa CNN gọn và đầu chiếu MLP."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin: int, cout: int, k: int, stride: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    def __init__(self, width: int = 16, feat_dim: int = 128, proj_dim: int = 64):
        super().__init__()
        w = width
        self.backbone = nn.Sequential(
            _block(1, w, 5, 2),             # 28 -> 14
            _block(w, 2 * w, 3, 2),         # 14 -> 7
            _block(2 * w, 4 * w, 3, 1),
            _block(4 * w, feat_dim, 3, 2),  # 7 -> 4
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.projector = nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.ReLU(inplace=True),
                                       nn.Linear(feat_dim, proj_dim))
        self.to(memory_format=torch.channels_last)  # nhanh hơn đáng kể trên CPU

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Đặc trưng h dùng cho tác vụ phía sau (phân loại, tìm ảnh gần nhất)."""
        return self.backbone(((x - 0.286) / 0.353).contiguous(memory_format=torch.channels_last))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.features(x)
        return h, F.normalize(self.projector(h), dim=1)
