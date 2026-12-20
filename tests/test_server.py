"""Kiểm thử API. Cần chạy run_experiments.py và build_web_data.py trước."""
import io
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if not (ROOT / "outputs" / "models" / "ans.pt").exists():
    pytest.skip("chưa có mô hình đã huấn luyện", allow_module_level=True)

from fastapi.testclient import TestClient

from server import app, prepare


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_pages(client):
    assert client.get("/").status_code == 200
    for f in ("app.js", "style.css", "gen/meta.json", "gen/results.json", "gen/lt.png"):
        assert client.get(f"/static/{f}").status_code == 200


def test_inspect(client):
    d = client.post("/api/inspect", json={"anchor": 5}).json()
    assert len(d["ids"]) == 255 and 5 not in d["ids"] and len(d["average"]["ans"]) == 10
    for name in ("simclr", "hcl", "ans"):
        assert abs(sum(d["share"][name]) - 1) < 1e-4
    assert client.post("/api/inspect", json={"anchor": 10**6}).status_code == 404
    assert client.post("/api/inspect", json={"anchor": 1, "beta": 99}).status_code == 422


def test_predict_test_image(client):
    d = client.post("/api/predict", data={"test_index": 0}).json()
    assert d["label"] is not None
    for m in d["methods"].values():
        assert abs(sum(m["prob"]) - 1) < 1e-4 and len(m["neighbors"]) == 10


def test_predict_upload(client):
    im = Image.new("RGB", (300, 200), "white")
    im.paste((20, 20, 120), (100, 40, 200, 180))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    r = client.post("/api/predict", files={"file": ("a.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200 and r.json()["label"] is None


def test_predict_rejects_bad_input(client):
    assert client.post("/api/predict", files={"file": ("a.png", b"khong phai anh", "image/png")}).status_code == 400
    assert client.post("/api/predict").status_code == 400
    assert client.post("/api/predict", files={"file": ("a.png", b"0" * (8 * 1024 * 1024 + 5), "image/png")}).status_code == 413


def test_prepare_normalizes_background():
    dark_on_white = Image.new("L", (90, 90), 255)
    dark_on_white.paste(0, (30, 10, 60, 80))
    a = prepare(dark_on_white)
    assert a.shape == (28, 28) and a[14, 14] > 200 and a[14, 0] == 0
    assert prepare(Image.new("RGB", (50, 50), "white")).max() == 0


def test_training_job(client):
    body = {"method": "ans", "epochs": 2, "n_max": 100, "imbalance": 10}
    assert client.post("/api/train", json=body).status_code == 200
    assert client.post("/api/train", json=body).status_code == 409
    for _ in range(240):
        s = client.get("/api/train").json()
        if s["state"] != "running":
            break
        time.sleep(0.5)
    assert s["state"] == "done" and len(s["epochs"]) == 2 and len(s["points"]) == 400
    assert np.isfinite(s["epochs"][-1]["loss"])
    sheet = client.get("/api/train/sheet")
    assert Image.open(io.BytesIO(sheet.content)).size == (20 * 28, 20 * 28) and "sheet" not in s
