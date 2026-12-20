"""Đánh giá chất lượng biểu diễn. Nhãn chỉ được dùng ở bước này, không dùng khi huấn luyện."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import NUM_CLASSES, Split
from .losses import LossConfig, adaptive_weights, pair_masks


@torch.no_grad()
def extract(model, x: torch.Tensor, batch: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    hs, zs = zip(*(model(b) for b in x.split(batch)))
    return torch.cat(hs), torch.cat(zs)


class LinearProbe:
    """Hồi quy logistic trên đặc trưng đóng băng."""

    def __init__(self, l2: float = 1e-3):
        self.l2 = l2

    def fit(self, h: torch.Tensor, y: torch.Tensor) -> "LinearProbe":
        self.mean, self.std = h.mean(0), h.std(0) + 1e-6
        x = (h - self.mean) / self.std
        self.w = torch.zeros(h.shape[1], NUM_CLASSES, requires_grad=True)
        self.b = torch.zeros(NUM_CLASSES, requires_grad=True)
        opt = torch.optim.LBFGS([self.w, self.b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(x @ self.w + self.b, y) + self.l2 * (self.w ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.w, self.b = self.w.detach(), self.b.detach()
        return self

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return (h - self.mean) / self.std @ self.w + self.b


def per_class_accuracy(pred: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    return np.array([(pred[y == c] == c).float().mean().item() for c in range(NUM_CLASSES)])


def summarize(per_class: np.ndarray, split: Split) -> dict:
    """Độ chính xác cân bằng, theo nhóm many/medium/few và độ lệch giữa các nhóm."""
    g = {name: float(per_class[cls].mean()) for name, cls in split.groups.items()}
    return {"acc": float(per_class.mean()), **g,
            "gap": float(np.std(list(g.values()))), "per_class": per_class.round(4).tolist()}


def fit_probe(h_train, y_train, h_val, y_val, grid=(1e-4, 1e-3, 1e-2)) -> LinearProbe:
    """Chọn hệ số L2 bằng tập val."""
    best, best_acc = None, -1.0
    for l2 in grid:
        probe = LinearProbe(l2).fit(h_train, y_train)
        acc = per_class_accuracy(probe.logits(h_val).argmax(1), y_val).mean()
        if acc > best_acc:
            best, best_acc = probe, acc
    return best


def knn_predict(h_train, y_train, h, k: int = 10) -> torch.Tensor:
    a, b = F.normalize(h_train, dim=1), F.normalize(h, dim=1)
    sim, idx = (b @ a.T).topk(k, dim=1)
    votes = torch.zeros(len(h), NUM_CLASSES).scatter_add_(1, y_train[idx], (sim / 0.1).exp())
    return votes.argmax(1)


def evaluate(model, x_train, y_train, x_eval, y_eval, split: Split) -> dict:
    """Ba phép đo: probe cân bằng, probe trên chính tập đuôi dài, và kNN."""
    h_lt, _ = extract(model, x_train[split.lt_idx])
    h_pr, _ = extract(model, x_train[split.probe_idx])
    h_va, _ = extract(model, x_train[split.val_idx])
    h_te, _ = extract(model, x_eval)
    y_lt, y_pr, y_va = (y_train[i] for i in (split.lt_idx, split.probe_idx, split.val_idx))
    balanced = fit_probe(h_pr, y_pr, h_va, y_va)
    longtail = fit_probe(h_lt, y_lt, h_va, y_va)
    pred = balanced.logits(h_te).argmax(1)
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    confusion.index_put_((y_eval, pred), torch.ones(len(pred), dtype=torch.long), accumulate=True)
    return {
        "probe_balanced": summarize(per_class_accuracy(pred, y_eval), split),
        "probe_longtail": summarize(per_class_accuracy(longtail.logits(h_te).argmax(1), y_eval), split),
        "knn": summarize(per_class_accuracy(knn_predict(h_pr, y_pr, h_te), y_eval), split),
        "confusion": confusion.tolist(),
    }


@torch.no_grad()
def false_negative_share(z1, z2, y, rho, cfg: LossConfig, extra=None, y_extra=None) -> float:
    """Phần trọng số (đã nhân exp(s/tau)) rơi vào âm giả, tức mẫu âm cùng lớp với neo.

    extra là các mẫu âm lấy từ bộ nhớ (nếu có), y_extra là nhãn của chúng.
    Chỉ để phân tích: nhãn không tham gia huấn luyện.
    """
    z = torch.cat([z1, z2])
    sim = z @ z.T
    _, mask = pair_masks(len(z1))
    yy = y.repeat(2)
    y_neg, rho_neg = yy, rho.repeat(2) if rho is not None else None
    if extra is not None:
        z_mem, rho_mem, valid = extra
        sim = torch.cat([sim, z @ z_mem.T], 1)
        mask = torch.cat([mask, valid.repeat(2, 1)], 1)
        y_neg, rho_neg = torch.cat([yy, y_extra]), torch.cat([rho_neg, rho_mem])
    same = (yy.view(-1, 1) == y_neg.view(1, -1)) & mask
    if cfg.method == "ans":
        w = adaptive_weights(sim, mask, rho.repeat(2), rho_neg, cfg)["weight"]
    elif cfg.method == "hcl":
        w = torch.exp(cfg.hcl_beta * sim / cfg.tau) * mask
    else:
        w = mask.float()
    force = w * torch.exp(sim / cfg.tau) * mask
    return float(((force * same).sum(1) / force.sum(1)).mean())
