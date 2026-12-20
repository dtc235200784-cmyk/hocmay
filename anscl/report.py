"""Tổng hợp các file kết quả trong outputs/runs thành số liệu cho web và báo cáo."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LABELS = {
    "simclr": "SimCLR", "hcl": "HCL", "ans": "ANS-CL",
    "ans_no_filter": "Bỏ lọc âm giả", "ans_no_hard": "Bỏ ưu tiên mẫu khó",
    "ans_no_rare": "Bỏ cân bằng vùng thưa", "ans_no_memory": "Bỏ mẫu âm từ bộ nhớ",
}
METRICS = ("probe_balanced", "probe_longtail", "knn")
PARTS = ("acc", "many", "medium", "few", "gap")


def _stat(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}


def aggregate(runs_dir: Path) -> dict:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(runs_dir.glob("*.json"))]
    table = defaultdict(dict)
    for r in runs:
        table[(int(r["imbalance"]), r["name"])][r["seed"]] = r
    out = {"labels": LABELS, "settings": []}
    for ir in sorted({k[0] for k in table}, reverse=True):
        setting = {"ir": ir, "methods": {}}
        for name in LABELS:
            by_seed = table.get((ir, name))
            if not by_seed:
                continue
            seeds = sorted(by_seed)
            rs = [by_seed[s] for s in seeds]
            entry = {"seeds": seeds, "epochs": rs[0]["epochs"],
                     "seconds": float(np.mean([r["seconds"] for r in rs]))}
            for m in METRICS:
                entry[m] = {p: _stat([r["result"][m][p] for r in rs]) for p in PARTS}
                # Độ chính xác theo hạng lớp (hạng 1 nhiều mẫu nhất), trung bình qua các seed
                ranked = [np.array(r["result"][m]["per_class"])[np.argsort(-np.array(r["counts"]))] for r in rs]
                entry[m]["by_rank"] = np.mean(ranked, 0).round(4).tolist()
                # So sánh theo cặp với SimCLR trên cùng seed, cùng cách chia dữ liệu
                base = table.get((ir, "simclr"), {})
                common = [s for s in seeds if s in base]
                if name != "simclr" and common:
                    entry[m]["vs_simclr"] = {}
                    for p in PARTS:
                        diff = [by_seed[s]["result"][m][p] - base[s]["result"][m][p] for s in common]
                        entry[m]["vs_simclr"][p] = {**_stat(diff), "diffs": np.round(diff, 5).tolist(),
                                                    "wins": int(sum(d > 0 for d in diff)), "n": len(diff)}
            entry["fn_share"] = np.mean([[h["fn_share"] for h in r["history"]] for r in rs], 0).round(4).tolist()
            last = [r["history"][-1]["fn_share"] for r in rs]
            entry["fn_last"] = _stat(last)
            if name != "simclr" and common:
                entry["fn_last"]["vs_simclr"] = {**_stat([
                    by_seed[s]["history"][-1]["fn_share"] - base[s]["history"][-1]["fn_share"] for s in common]), "n": len(common)}
            entry["loss"] = np.mean([[h["loss"] for h in r["history"]] for r in rs], 0).round(4).tolist()
            if 0 in by_seed:
                entry["confusion"] = by_seed[0]["result"]["confusion"]
            setting["methods"][name] = entry
        # Bảng bỏ bớt thành phần chỉ hiện khi đã chạy đủ seed như ANS-CL đầy đủ
        full = setting["methods"].get("ans", {}).get("seeds")
        for name in [n for n in setting["methods"] if n.startswith("ans_")]:
            if setting["methods"][name]["seeds"] != full:
                del setting["methods"][name]
        if setting["methods"]:
            first = next(r for r in runs if int(r["imbalance"]) == ir)
            setting["counts"] = sorted(first["counts"], reverse=True)
            out["settings"].append(setting)
    return out


def write_csv(data: dict, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["IR", "Phương pháp", "Phép đo", "Số seed"] + [f"{p}_{s}" for p in PARTS for s in ("tb", "std")])
        for s in data["settings"]:
            for name, e in s["methods"].items():
                for m in METRICS:
                    w.writerow([s["ir"], LABELS[name], m, len(e["seeds"])] +
                               [round(100 * e[m][p][k], 2) for p in PARTS for k in ("mean", "std")])
