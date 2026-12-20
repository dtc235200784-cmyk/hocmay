"""Chạy toàn bộ thực nghiệm và ghi kết quả vào outputs/runs.

    python run_experiments.py                  # cấu hình trong báo cáo
    python run_experiments.py --seeds 1 --epochs 10 --out outputs/thu   # chạy thử nhanh

Mỗi lượt chạy là một file JSON; chạy lại lệnh sẽ bỏ qua các lượt đã xong.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from anscl.data import ROOT, load_raw, make_split, to_tensor
from anscl.evaluate import evaluate, extract, fit_probe
from anscl.losses import LossConfig
from anscl.trainer import TrainConfig, train

MAIN = {
    "simclr": LossConfig(method="simclr"),
    "hcl": LossConfig(method="hcl"),
    "ans": LossConfig(method="ans"),
}
ABLATION = {
    "ans_no_filter": LossConfig(method="ans", use_filter=False),
    "ans_no_hard": LossConfig(method="ans", use_hard=False),
    "ans_no_rare": LossConfig(method="ans", use_rare=False),
    "ans_no_memory": LossConfig(method="ans", memory_negatives=0),
}


def save_checkpoint(path: Path, name: str, model, memory, split, probe, cfg) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"name": name, "model": model.state_dict(), "width": cfg.width,
                "bank": memory.bank, "threshold": memory.threshold, "soft": memory.soft,
                "loss": asdict(cfg.loss), "seed": split.seed, "imbalance": split.imbalance,
                "probe": {"w": probe.w, "b": probe.b, "mean": probe.mean, "std": probe.std}}, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--ir", type=float, nargs="+", default=[100])
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = ap.parse_args()

    raw = load_raw()
    x, y = to_tensor(raw["train_x"]), torch.from_numpy(raw["train_y"].astype("int64"))
    xt, yt = to_tensor(raw["test_x"]), torch.from_numpy(raw["test_y"].astype("int64"))
    runs = args.out / "runs"
    runs.mkdir(parents=True, exist_ok=True)

    # Chạy xong ba phương pháp chính rồi mới tới các biến thể bỏ bớt thành phần
    groups = [MAIN] if args.no_ablation else [MAIN, ABLATION]
    for ir, variants in [(ir, g) for ir in args.ir for g in groups]:
        for seed in range(args.seeds):
            split = make_split(raw["train_y"], seed, ir)
            for name, loss in variants.items():
                path = runs / f"{name}_ir{int(ir)}_s{seed}.json"
                if path.exists():
                    continue
                t0 = time.time()
                cfg = TrainConfig(loss=loss, epochs=args.epochs, seed=seed)
                model, memory, history = train(x[split.lt_idx], cfg, y[split.lt_idx])
                train_seconds = time.time() - t0
                result = evaluate(model, x, y, xt, yt, split)
                if seed == 0 and name in MAIN and ir == args.ir[0]:
                    h, _ = extract(model, x[split.probe_idx])
                    hv, _ = extract(model, x[split.val_idx])
                    probe = fit_probe(h, y[split.probe_idx], hv, y[split.val_idx])
                    save_checkpoint(args.out / "models" / f"{name}.pt", name, model, memory,
                                    split, probe, cfg)
                path.write_text(json.dumps({
                    "name": name, "seed": seed, "imbalance": ir, "epochs": args.epochs,
                    "counts": split.counts.tolist(), "groups": split.groups,
                    "seconds": round(train_seconds, 1), "loss_config": asdict(loss),
                    "history": history, "result": result}), encoding="utf-8")
                p, lt = result["probe_balanced"], result["probe_longtail"]
                print(f"IR={ir:.0f} seed={seed} {name:14s} acc={p['acc']:.4f} few={p['few']:.4f} "
                      f"| LT acc={lt['acc']:.4f} few={lt['few']:.4f} | {train_seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
