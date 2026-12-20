"""Đọc Fashion-MNIST và tạo tập huấn luyện phân phối đuôi dài (long-tailed)."""
from __future__ import annotations

import gzip
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "fashion-mnist"
BASE_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}
CLASS_NAMES = ["Áo thun", "Quần dài", "Áo len", "Váy liền", "Áo khoác",
               "Dép sandal", "Áo sơ mi", "Giày thể thao", "Túi xách", "Bốt cổ ngắn"]
NUM_CLASSES = 10


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        shape = struct.unpack(">" + "I" * (magic & 0xFF), f.read(4 * (magic & 0xFF)))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)


def load_raw() -> dict[str, np.ndarray]:
    """Trả về mảng ảnh uint8; tự tải dữ liệu nếu trong thư mục data/ chưa có."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, name in FILES.items():
        path = DATA_DIR / name
        if not path.exists():
            print(f"Đang tải {name} ...")
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(BASE_URL + name, tmp)
            tmp.rename(path)
        out[key] = _read_idx(path)
    return out


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """uint8 [N,28,28] -> float [N,1,28,28] trong khoảng 0..1."""
    return torch.from_numpy(np.array(images, dtype=np.float32) / 255.0).unsqueeze(1)


def long_tail_counts(n_max: int, imbalance: float, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """Số mẫu theo hạng: n_k = n_max * IR^(-k/(C-1)), hạng 0 nhiều nhất."""
    k = np.arange(num_classes)
    return np.maximum(1, np.round(n_max * imbalance ** (-k / (num_classes - 1)))).astype(int)


@dataclass
class Split:
    """Một cách chia dữ liệu. Các tập lt / probe / val không giao nhau."""
    seed: int
    imbalance: float
    class_order: np.ndarray   # class_order[hạng] = nhãn lớp
    counts: np.ndarray        # counts[nhãn] = số mẫu trong tập đuôi dài
    lt_idx: np.ndarray        # tập đuôi dài, dùng để học tự giám sát
    probe_idx: np.ndarray     # tập cân bằng nhỏ có nhãn, dùng để đánh giá
    val_idx: np.ndarray       # tập cân bằng, dùng để chọn siêu tham số
    groups: dict[str, list[int]]  # many / medium / few -> danh sách nhãn


def make_split(labels: np.ndarray, seed: int, imbalance: float, n_max: int = 2000,
               n_probe: int = 100, n_val: int = 200) -> Split:
    """Tạo tập đuôi dài.

    Thứ tự lớp xoay vòng theo seed: nếu cố định, nhóm đuôi luôn là các lớp dễ (giày, túi)
    và kết quả theo nhóm sẽ phản ánh độ khó của lớp thay vì mức mất cân bằng. Mỗi khối
    10 seed dùng một hoán vị gốc, seed kế tiếp dịch đi 2 hạng, nên sau 5 seed mỗi lớp
    đều đã nằm ở cả vùng đầu lẫn vùng đuôi.
    """
    rng = np.random.default_rng(seed)
    base = np.random.default_rng(1000 + seed // 10).permutation(NUM_CLASSES)
    order = np.roll(base, 2 * (seed % 10))
    by_rank = long_tail_counts(n_max, imbalance)
    counts = np.zeros(NUM_CLASSES, dtype=int)
    lt, probe, val = [], [], []
    for rank, c in enumerate(order):
        idx = rng.permutation(np.flatnonzero(labels == c))
        n = by_rank[rank]
        counts[c] = n
        probe.append(idx[:n_probe])
        val.append(idx[n_probe:n_probe + n_val])
        lt.append(idx[n_probe + n_val:n_probe + n_val + n])
    groups = {"many": [int(c) for c in order[:3]],
              "medium": [int(c) for c in order[3:7]],
              "few": [int(c) for c in order[7:]]}
    return Split(seed, imbalance, order, counts, rng.permutation(np.concatenate(lt)),
                 np.concatenate(probe), np.concatenate(val), groups)
