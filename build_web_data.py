"""Tạo dữ liệu tĩnh cho trang web: ảnh ghép, bản đồ embedding, bảng kết quả.

Chạy sau run_experiments.py:  python build_web_data.py
"""
from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image
from sklearn.manifold import TSNE

from anscl.augment import augment
from anscl.data import CLASS_NAMES, ROOT, load_raw, make_split, to_tensor
from anscl.evaluate import extract
from anscl.losses import LossConfig
from anscl.model import Encoder
from anscl.report import aggregate, write_csv

GEN = ROOT / "static" / "gen"
COLS = 72
INK = (26, 24, 23)


def sprite(images: np.ndarray, path) -> None:
    """Ghép ảnh thành một file PNG trong suốt: nét mực đậm nhạt theo cường độ điểm ảnh."""
    rows = -(-len(images) // COLS)
    alpha = np.zeros((rows * 28, COLS * 28), np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, COLS)
        alpha[r * 28:r * 28 + 28, c * 28:c * 28 + 28] = im
    rgba = np.zeros((*alpha.shape, 4), np.uint8)
    rgba[..., :3] = INK
    rgba[..., 3] = alpha
    Image.fromarray(rgba, "RGBA").save(path, optimize=True)


def spread(p: np.ndarray, size: float, aspect: float = 1.12, steps: int = 400) -> np.ndarray:
    """Đẩy nhẹ các ảnh đang chồng lên nhau ra xa, giữ nguyên bố cục chung của t-SNE."""
    scale = np.array([1.0, 1 / aspect])
    q = p * scale
    for _ in range(steps):
        d = q[:, None] - q[None]
        dist = np.sqrt((d ** 2).sum(-1)) + 1e-9
        np.fill_diagonal(dist, 9)
        push = np.clip(size - dist, 0, None) / dist
        if push.max() < 1e-3:
            break
        q = np.clip(q + 0.25 * (d * push[..., None]).sum(1), 0, scale)
    return q / scale


def sphere(h: np.ndarray, align: np.ndarray | None, size: float = 0.15) -> np.ndarray:
    """t-SNE 3 chiều, chiếu lên mặt cầu đơn vị rồi giãn nhẹ cho ảnh khỏi chồng nhau."""
    p = TSNE(n_components=3, perplexity=30, init="pca", random_state=0, metric="cosine").fit_transform(h)
    p = p - p.mean(0)
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    if align is not None:  # xoay cho khớp mô hình trước, để chuyển cảnh không bị lật
        u, _, v = np.linalg.svd(p.T @ align)
        p = p @ (u @ v)
    for _ in range(500):
        d = p[:, None] - p[None]
        dist = np.sqrt((d ** 2).sum(-1)) + 1e-9
        np.fill_diagonal(dist, 9)
        push = np.clip(size - dist, 0, None) / dist
        if push.max() < 1e-2:
            break
        p = p + 0.25 * (d * push[..., None]).sum(1)
        p /= np.linalg.norm(p, axis=1, keepdims=True)
    return p


def same_class_share(p: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    d = ((p[:, None] - p[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    return float((y[np.argsort(d, 1)[:, :k]] == y[:, None]).mean())


def main() -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    results = aggregate(ROOT / "outputs" / "runs")
    loss = LossConfig()
    results["defaults"] = {k: getattr(loss, k) for k in ("tau", "beta", "gamma", "fn_scale", "fn_power")}
    (GEN / "results.json").write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    write_csv(results, ROOT / "outputs" / "ket_qua.csv")

    ckpts = {n: torch.load(ROOT / "outputs" / "models" / f"{n}.pt", weights_only=True)
             for n in ("simclr", "hcl", "ans")}
    split = make_split(raw["train_y"], ckpts["ans"]["seed"], ckpts["ans"]["imbalance"])
    sprite(raw["train_x"][split.lt_idx], GEN / "lt.png")

    # 60 ảnh test mỗi lớp để vẽ bản đồ
    rng = np.random.default_rng(0)
    test_idx = np.concatenate([rng.choice(np.flatnonzero(raw["test_y"] == c), 60, replace=False) for c in range(10)])
    test_idx = rng.permutation(test_idx)
    sprite(raw["test_x"][test_idx], GEN / "test.png")
    x = to_tensor(raw["test_x"][test_idx])
    maps, balls, previous = {}, {}, None
    for name, ck in ckpts.items():
        model = Encoder(ck["width"])
        model.load_state_dict(ck["model"])
        h, _ = extract(model, x)
        h = torch.nn.functional.normalize(h - h.mean(0), dim=1).numpy()
        p = TSNE(perplexity=30, init="pca", random_state=0, metric="cosine").fit_transform(h)
        p = (p - p.min(0)) / (p.max(0) - p.min(0))
        maps[name] = spread(p, size=1 / 34).round(4).tolist()
        previous = sphere(h, previous)
        balls[name] = previous.round(4).tolist()
        y = raw["test_y"][test_idx]
        print(f"{name}: 5 ảnh gần nhất cùng lớp, trên mặt phẳng {same_class_share(p, y):.2f}, trên mặt cầu {same_class_share(previous, y):.2f}, đặc trưng gốc {same_class_share(h, y):.2f}")

    # Vài ảnh gốc kèm hai góc nhìn tăng cường, để minh họa quy trình
    torch.manual_seed(3)
    picks = [int(np.flatnonzero(raw["train_y"][split.lt_idx] == c)[2]) for c in split.class_order[:6]]
    original = to_tensor(raw["train_x"][split.lt_idx][picks])
    views = torch.stack([original, augment(original), augment(original)], 1).flatten(0, 1)
    sprite((views[:, 0].numpy() * 255).round().astype(np.uint8), GEN / "views.png")

    meta = {
        "classes": CLASS_NAMES, "cols": COLS, "counts": split.counts.tolist(),
        "order": split.class_order.tolist(), "groups": split.groups, "imbalance": split.imbalance,
        "lt_labels": raw["train_y"][split.lt_idx].tolist(),
        "test_labels": raw["test_y"][test_idx].tolist(), "test_idx": test_idx.tolist(),
    }
    (GEN / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    (GEN / "maps.json").write_text(json.dumps({"flat": maps, "sphere": balls}), encoding="utf-8")


if __name__ == "__main__":
    main()
