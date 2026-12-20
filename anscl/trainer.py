"""Vòng lặp huấn luyện tự giám sát."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from .augment import augment
from .evaluate import false_negative_share
from .losses import DensityMemory, LossConfig, contrastive_loss, ramp_lambda
from .model import Encoder


@dataclass
class TrainConfig:
    loss: LossConfig = field(default_factory=LossConfig)
    epochs: int = 30
    batch: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-4
    width: int = 16
    kappa: float = 0.75
    seed: int = 0


def train(x: torch.Tensor, cfg: TrainConfig, y: torch.Tensor | None = None,
          on_epoch=None, should_stop=None):
    """Huấn luyện trên ảnh x (không cần nhãn).

    y chỉ dùng để ghi lại thống kê âm giả phục vụ phân tích, không ảnh hưởng tới gradient.
    Trả về (model, memory, history).
    """
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = Encoder(cfg.width)
    memory = DensityMemory(len(x), 64, cfg.kappa)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    batch = min(cfg.batch, len(x))
    steps = max(1, len(x) // batch)
    total = cfg.epochs * steps
    history = []
    step, refreshed = 0, False
    for epoch in range(cfg.epochs):
        model.train()
        t0 = time.time()
        perm = torch.from_numpy(rng.permutation(len(x)))
        losses, fn_shares = [], []
        for s in range(steps):
            idx = perm[s * batch:(s + 1) * batch]
            warm = min(1.0, (step + 1) / (3 * steps))
            lr = cfg.lr * warm * 0.5 * (1 + math.cos(math.pi * step / total))
            for group in opt.param_groups:
                group["lr"] = lr
            xb = x[idx]
            _, z = model(torch.cat([augment(xb), augment(xb)]))
            z1, z2 = z.chunk(2)
            rho = extra = pick = None
            if cfg.loss.method == "ans":
                memory.update(idx, z1.detach(), z2.detach())
                rho = memory.density(torch.nn.functional.normalize(z1 + z2, dim=1).detach())
                if ramp_lambda(step / total, cfg.loss) > 0:
                    if s == 0 or not refreshed:
                        memory.refresh()
                        refreshed = True
                    pick, extra = memory.sample(idx, cfg.loss.memory_negatives)
            loss = contrastive_loss(z1, z2, cfg.loss, rho, step / total, extra)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if y is not None and s == 0:
                active = cfg.loss.method != "ans" or ramp_lambda(step / total, cfg.loss) >= 1
                probe_cfg = cfg.loss if active else LossConfig(method="simclr", tau=cfg.loss.tau)
                fn_shares.append(false_negative_share(z1.detach(), z2.detach(), y[idx], rho, probe_cfg,
                                                      extra if active else None,
                                                      None if pick is None else y[pick]))
            step += 1
        row = {"epoch": epoch + 1, "loss": float(np.mean(losses)), "seconds": time.time() - t0}
        if fn_shares:
            row["fn_share"] = float(np.mean(fn_shares))
        history.append(row)
        if on_epoch:
            on_epoch(row, model)
        if should_stop and should_stop():
            break
    return model, memory, history
