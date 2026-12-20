"""Tăng cường dữ liệu theo lô, chạy bằng tensor nên nhanh trên CPU."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def augment(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Tạo một góc nhìn ngẫu nhiên: cắt-phóng, lật, xoay, đổi sáng/tương phản, xóa vùng."""
    n, _, h, w = x.shape

    def rand(*shape):
        return torch.rand(*shape, generator=generator)

    # Cắt-phóng + lật + xoay gộp trong một phép biến đổi affine
    scale = torch.sqrt(0.45 + 0.55 * rand(n))
    ratio = torch.exp((rand(n) - 0.5) * 2 * math.log(4 / 3))
    sx, sy = scale * ratio.sqrt(), scale / ratio.sqrt()
    tx, ty = (rand(n) * 2 - 1) * (1 - sx).clamp(min=0), (rand(n) * 2 - 1) * (1 - sy).clamp(min=0)
    flip = torch.where(rand(n) < 0.5, -1.0, 1.0)
    ang = (rand(n) - 0.5) * 2 * math.radians(12)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([flip * sx * cos, -sy * sin, tx], 1),
                         torch.stack([flip * sx * sin, sy * cos, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)

    # Đổi tương phản, độ sáng, gamma
    contrast, bright = 0.6 + 0.8 * rand(n, 1, 1, 1), (rand(n, 1, 1, 1) - 0.5) * 0.3
    gamma = 0.6 + 0.9 * rand(n, 1, 1, 1)
    x = (x.clamp(1e-4, 1) ** gamma * contrast + bright * (x > 0.02)).clamp(0, 1)

    # Xóa ngẫu nhiên một hình chữ nhật trên một nửa số ảnh
    eh, ew = 4 + 8 * rand(n), 4 + 8 * rand(n)
    cy, cx = rand(n) * h, rand(n) * w
    yy, xx = torch.arange(h).view(1, h, 1), torch.arange(w).view(1, 1, w)
    hole = ((yy - cy.view(n, 1, 1)).abs() < eh.view(n, 1, 1) / 2) & \
           ((xx - cx.view(n, 1, 1)).abs() < ew.view(n, 1, 1) / 2)
    hole &= (rand(n) < 0.5).view(n, 1, 1)
    return x.masked_fill(hole.unsqueeze(1), 0.0)
