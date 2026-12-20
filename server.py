"""Máy chủ web cho đồ án:  python server.py  rồi mở http://127.0.0.1:8000"""
from __future__ import annotations

import argparse
import base64
import io
import socket
import threading
import webbrowser
from contextlib import asynccontextmanager
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from anscl.data import ROOT, load_raw, make_split, to_tensor
from anscl.evaluate import extract, knn_predict
from anscl.losses import LossConfig, adaptive_weights
from anscl.model import Encoder
from anscl.trainer import TrainConfig, train

STATIC = ROOT / "static"
METHODS = ("simclr", "hcl", "ans")
MAX_UPLOAD = 8 * 1024 * 1024
S: dict = {}


def load_state() -> None:
    raw = load_raw()
    S["raw"] = raw
    S["models"] = {}
    for name in METHODS:
        ck = torch.load(ROOT / "outputs" / "models" / f"{name}.pt", weights_only=True)
        model = Encoder(ck["width"])
        model.load_state_dict(ck["model"])
        model.eval()
        S["models"][name] = {"net": model, **ck}
    ck = S["models"]["ans"]
    split = make_split(raw["train_y"], ck["seed"], ck["imbalance"])
    S["split"] = split
    S["x"] = to_tensor(raw["train_x"][split.lt_idx])
    S["y"] = torch.from_numpy(raw["train_y"][split.lt_idx].astype("int64"))
    for name in METHODS:
        h, z = extract(S["models"][name]["net"], S["x"])
        S["models"][name].update(h=h, z=z)
    S["rho"] = density(S["models"]["ans"]["z"], S["models"]["ans"]["z"], ck["threshold"], ck["soft"])


def density(z, bank, threshold, soft):
    near = torch.sigmoid((z @ bank.T - threshold) / soft).mean(1)
    return near.clamp(1.0 / len(bank), 0.5)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_state()
    if S.get("open"):
        threading.Timer(1.0, webbrowser.open, (f"http://127.0.0.1:{S['port']}",)).start()
    yield
    JOB["stop"] = True


app = FastAPI(title="ANS-CL", lifespan=lifespan)


@app.middleware("http")
async def always_revalidate(request, call_next):
    """Chạy lại thực nghiệm sẽ đổi ảnh ghép và số liệu, nên trình duyệt phải hỏi lại máy chủ."""
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response


# ---------- Soi mẫu âm ----------
class InspectRequest(BaseModel):
    anchor: int = Field(ge=0)
    batch_seed: int = Field(0, ge=0, le=10_000)
    size: int = Field(256, ge=32, le=512)
    beta: float = Field(1.0, ge=0, le=4)
    gamma: float = Field(1.0, ge=0, le=2)
    tau: float = Field(0.2, ge=0.05, le=1)


def push_force(sim, mask, rho_anchor, rho_neg, beta, gamma, tau) -> tuple[dict, torch.Tensor]:
    """Lực đẩy (gradient của mất mát theo s_ij, chuẩn hóa tổng bằng 1) theo từng chiến lược."""
    cfg = LossConfig(**{**S["models"]["ans"]["loss"], "beta": beta, "gamma": gamma, "tau": tau})
    parts = adaptive_weights(sim, mask, rho_anchor, rho_neg, cfg)
    weights = {"simclr": torch.ones_like(sim), "hcl": torch.exp(beta * sim / tau), "ans": parts["weight"]}
    out = {}
    for name, w in weights.items():
        force = w * torch.exp(sim / tau) * mask
        out[name] = force / force.sum(1, keepdim=True)
    return out, parts["keep"]


@lru_cache(maxsize=256)
def average_false_negative(beta: float, gamma: float, tau: float) -> dict[str, list[float]]:
    """Phần lực đẩy nhầm trung bình theo lớp của neo, chia toàn tập huấn luyện thành các lô 256."""
    z, rho, y = S["models"]["ans"]["z"], S["rho"], S["y"]
    perm = torch.randperm(len(z), generator=torch.Generator().manual_seed(0))
    wrong = {m: torch.zeros(len(z)) for m in METHODS}
    for idx in perm.split(256):
        mask = ~torch.eye(len(idx), dtype=torch.bool)
        share, _ = push_force(z[idx] @ z[idx].T, mask, rho[idx], rho[idx], beta, gamma, tau)
        same = y[idx].view(-1, 1) == y[idx].view(1, -1)
        for m in METHODS:
            wrong[m][idx] = (share[m] * same).sum(1)
    return {m: [float(v[y == c].mean()) for c in range(10)] for m, v in wrong.items()}


@app.post("/api/inspect")
def inspect(q: InspectRequest):
    """Với một neo và một lô ngẫu nhiên, tính lực đẩy mà mỗi chiến lược dành cho từng mẫu âm."""
    n = len(S["x"])
    if q.anchor >= n:
        raise HTTPException(404, "Không có ảnh này trong tập huấn luyện")
    rng = np.random.default_rng(q.batch_seed)
    pool = np.setdiff1d(np.arange(n), [q.anchor])
    neg = torch.from_numpy(rng.choice(pool, min(q.size, n) - 1, replace=False))
    z, rho, y = S["models"]["ans"]["z"], S["rho"], S["y"]
    sim = (z[q.anchor] @ z[neg].T).view(1, -1)
    mask = torch.ones_like(sim, dtype=torch.bool)
    force, keep = push_force(sim, mask, rho[q.anchor].view(1), rho[neg], q.beta, q.gamma, q.tau)
    share = {m: f.squeeze(0).tolist() for m, f in force.items()}
    same = y[neg] == y[q.anchor]
    return {"anchor": {"id": q.anchor, "label": int(y[q.anchor]), "rho": float(rho[q.anchor]),
                       "true_share": float((y == y[q.anchor]).float().mean())},
            "ids": neg.tolist(), "labels": y[neg].tolist(), "sim": sim.squeeze(0).tolist(),
            "keep": keep.squeeze(0).tolist(), "rho": rho[neg].tolist(), "share": share,
            "false_neg": {m: float(f.squeeze(0)[same].sum()) for m, f in force.items()},
            "average": average_false_negative(q.beta, q.gamma, q.tau)}


# ---------- Dự đoán ----------
def prepare(img: Image.Image) -> np.ndarray:
    """Đưa ảnh bất kỳ về dạng Fashion-MNIST: vật sáng trên nền đen, 28x28."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        base = Image.new("RGBA", img.size, "white")
        base.alpha_composite(img)
        img = base
    img = img.convert("L")
    img.thumbnail((512, 512))
    a = np.asarray(img, dtype=np.float32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if np.median(border) > 127:
        a, border = 255 - a, 255 - border
    a = np.clip(a - np.median(border) - 12, 0, None)
    on = a > max(10.0, a.max() * 0.12)
    if on.any():
        ys, xs = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
        a = a[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    if a.max() > 0:
        a = a / a.max() * 255
    im = Image.fromarray(a.astype(np.uint8))
    k = 28 / max(im.size)
    im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.Resampling.LANCZOS)
    out = Image.new("L", (28, 28))
    out.paste(im, ((28 - im.width) // 2, (28 - im.height) // 2))
    return np.asarray(out)


@app.post("/api/predict")
def predict(file: UploadFile | None = File(None), test_index: int | None = Form(None)):
    label = None
    if file is not None:
        data = file.file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Ảnh lớn hơn 8 MB")
        try:
            image = prepare(Image.open(io.BytesIO(data)))
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
            raise HTTPException(400, "Không đọc được file này. Hãy dùng ảnh JPG, PNG hoặc WebP.") from e
    elif test_index is not None and 0 <= test_index < len(S["raw"]["test_x"]):
        image, label = S["raw"]["test_x"][test_index], int(S["raw"]["test_y"][test_index])
    else:
        raise HTTPException(400, "Cần gửi một ảnh hoặc chỉ số ảnh test")
    x = to_tensor(image[None])
    out = {}
    for name in METHODS:
        m = S["models"][name]
        with torch.no_grad():
            h = m["net"].features(x)
        pr = m["probe"]
        prob = torch.softmax((h - pr["mean"]) / pr["std"] @ pr["w"] + pr["b"], 1)[0]
        sim, idx = (F.normalize(h, dim=1) @ F.normalize(m["h"], dim=1).T)[0].topk(10)
        out[name] = {"prob": prob.tolist(), "neighbors": idx.tolist(), "similarity": sim.tolist()}
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, "PNG")
    return {"label": label, "methods": out,
            "image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}


# ---------- Huấn luyện trực tiếp ----------
class TrainRequest(BaseModel):
    method: str = Field("ans", pattern="^(simclr|hcl|ans)$")
    epochs: int = Field(10, ge=1, le=40)
    imbalance: float = Field(100, ge=1, le=200)
    n_max: int = Field(500, ge=100, le=2000)
    tau: float = Field(0.2, ge=0.05, le=1)
    beta: float | None = Field(None, ge=0, le=4)
    gamma: float | None = Field(None, ge=0, le=2)
    seed: int = Field(0, ge=0, le=1000)


JOB: dict = {"state": "idle", "stop": False, "epochs": [], "id": 0}
LOCK = threading.Lock()


def garment_sheet(x: torch.Tensor, cols: int = 20) -> bytes:
    """Ghép các ảnh kiểm định thành một PNG trong suốt để trang Huấn luyện vẽ lên bản đồ."""
    rows = -(-len(x) // cols)
    alpha = torch.zeros(rows * cols, 28, 28)
    alpha[:len(x)] = x[:, 0]
    alpha = alpha.view(rows, cols, 28, 28).permute(0, 2, 1, 3).reshape(rows * 28, cols * 28)
    rgba = np.zeros((*alpha.shape, 4), np.uint8)
    rgba[..., 3] = (alpha.numpy() * 255).round()
    out = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(out, "PNG")
    return out.getvalue()


def run_job(q: TrainRequest, job: dict) -> None:
    try:
        raw = S["raw"]
        split = make_split(raw["train_y"], q.seed, q.imbalance, q.n_max)
        x = to_tensor(raw["train_x"][split.lt_idx])
        y = torch.from_numpy(raw["train_y"][split.lt_idx].astype("int64"))
        xp, yp = to_tensor(raw["train_x"][split.probe_idx]), torch.from_numpy(raw["train_y"][split.probe_idx].astype("int64"))
        xv, yv = to_tensor(raw["train_x"][split.val_idx]), torch.from_numpy(raw["train_y"][split.val_idx].astype("int64"))
        show = torch.arange(0, len(xv), 5)
        job.update(total=len(x), counts=split.counts.tolist(), groups=split.groups,
                   point_labels=yv[show].tolist())
        job["sheet"] = garment_sheet(xv[show])
        previous = [None]

        def snapshot(row, model):
            hp, _ = extract(model, xp)
            hv, _ = extract(model, xv)
            hit = (knn_predict(hp, yp, hv) == yv).float()
            e = F.normalize(hv[show] - hv[show].mean(0), dim=1)
            u, s, _ = torch.linalg.svd(e, full_matrices=False)
            p = u[:, :2] * s[:2]
            if previous[0] is not None:  # xoay cho khớp epoch trước để hình không nhảy
                a, _, b = torch.linalg.svd(p.T @ previous[0])
                p = p @ (a @ b)
            previous[0] = p
            job["points"] = (p / p.abs().max()).tolist()
            job["epochs"].append({**row, "knn": float(hit.mean()),
                                  **{g: float(hit[torch.isin(yv, torch.tensor(c))].mean())
                                     for g, c in split.groups.items()}})
            model.train()

        extra = {k: v for k, v in (("beta", q.beta), ("gamma", q.gamma)) if v is not None}
        if q.beta is not None:
            extra["hcl_beta"] = q.beta
        cfg = TrainConfig(loss=LossConfig(method=q.method, tau=q.tau, **extra),
                          epochs=q.epochs, seed=q.seed)
        train(x, cfg, y, on_epoch=snapshot, should_stop=lambda: job["stop"])
        job["state"] = "stopped" if job["stop"] else "done"
    except Exception as e:  # báo lỗi lên giao diện thay vì chết lặng trong luồng nền
        job.update(state="error", error=f"{type(e).__name__}: {e}")
        raise


@app.post("/api/train")
def train_start(q: TrainRequest):
    global JOB
    with LOCK:
        if JOB["state"] == "running":
            raise HTTPException(409, "Đang có một lượt huấn luyện. Hãy dừng lượt đó trước.")
        JOB = {"state": "running", "stop": False, "epochs": [], "id": JOB["id"] + 1, "config": q.model_dump()}
    threading.Thread(target=run_job, args=(q, JOB), daemon=True).start()
    return {"id": JOB["id"]}


@app.get("/api/train")
def train_status():
    return {k: v for k, v in JOB.items() if k not in ("stop", "sheet")}


@app.get("/api/train/sheet")
def train_sheet():
    if "sheet" not in JOB:
        raise HTTPException(404, "Chưa có lượt huấn luyện nào.")
    return Response(JOB["sheet"], media_type="image/png")


@app.delete("/api/train")
def train_stop():
    JOB["stop"] = True
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")

def free_port(start: int = 8000) -> int:
    """Cổng trống đầu tiên từ start, để mở được web cả khi cổng 8000 đang có chương trình khác dùng."""
    for port in range(start, start + 20):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", action="store_true", help="tự mở trình duyệt khi web sẵn sàng")
    S["open"] = ap.parse_args().open
    S["port"] = free_port()
    print(f"Dia chi web: http://127.0.0.1:{S['port']}  (nhan Ctrl + C de tat)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=S["port"], log_level="warning")
