import io
import json

import cv2 as cv
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from bottle_volume import models, ocr, preprocessing
from bottle_volume.api import app
from bottle_volume.engine import Engine
from training.dataset import load
from training.synthetic import generate


def sample(scale=1, y=0.5):
    rgb = np.full((300 * scale, 180 * scale, 3), 210, np.uint8)
    rgb[20 * scale : 280 * scale, 50 * scale : 130 * scale] = 160
    rgb[int((20 + 260 * y) * scale) : 280 * scale, 50 * scale : 130 * scale] = [
        30,
        60,
        150,
    ]
    return cv.imencode(".png", rgb)[1].tobytes()


def segment(rgb, accurate, path):
    return rgb[:, :, 0] != 210, 0.9, {}


@pytest.mark.parametrize("scale", [1, 2])
def test_interface(scale):
    r = Engine(segment).analyze(
        sample(scale), nominal_capacity_ml=700, diagnostics=True
    )
    assert r.level == pytest.approx(0.5, abs=0.02)
    assert 335 < r.estimated_remaining_ml < 410
    assert r.diagnostics["masks"]["estimated_liquid"]


@pytest.mark.parametrize("y", [0.075, 0.93, 1])
def test_reject_cap_base_or_invisible(y):
    r = Engine(segment).analyze(sample(y=y), nominal_capacity_ml=700)
    assert r.estimated_remaining_ml is None


def test_occlusion_and_manual():
    def covered(im, *args):
        mask, s, _ = segment(im, *args)
        return mask, s, {"label": mask.astype("f")}

    e = Engine(covered)
    assert "occluded" in e.analyze(sample(), ocr=False).warnings
    assert e.analyze(sample(), level=0.4, ocr=False).estimated_fill_percentage > 50


def test_tilt():
    def tilted(im, *args):
        mask = np.zeros(im.shape[:2], np.uint8)
        cv.line(mask, (40, 30), (140, 270), 1, 40)
        return mask.astype(bool), 0.9, {}

    assert (
        "unsuitable_perspective" in Engine(tilted).analyze(sample(), ocr=False).warnings
    )


def test_formats():
    for fmt in ["PNG", "WEBP", "JPEG"]:
        f = io.BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (80, 100)).save(f, format=fmt, exif=exif)
        assert preprocessing.decode(f.getvalue()).shape == (80, 100, 3)


def test_ocr():
    assert ocr.parse("700 ml 750ml 70 cl 0,7 l 0.7L 1 L 1 litre") == [700, 750, 1000]
    assert ocr.parse("40% vol. 1887 Lot 123 ml 700 g") == []


def test_api_limits(monkeypatch):
    client = TestClient(app)
    monkeypatch.setenv("API_KEY", "secret")
    assert client.get("/v1/model-info").status_code == 401
    client.headers["x-api-key"] = "secret"
    assert client.post("/v1/analyze", files={"photo": b"bad"}).status_code == 422
    assert (
        client.post(
            "/v1/analyze", files={"photo": sample()}, data={"nominal_capacity_ml": -1}
        ).status_code
        == 422
    )
    monkeypatch.setattr(preprocessing, "MAX_PIXELS", 100)
    assert client.post("/v1/analyze", files={"photo": sample()}).status_code == 422
    monkeypatch.setattr(preprocessing, "MAX_BYTES", 50)
    assert client.post("/v1/analyze", files={"photo": sample()}).status_code == 413


@pytest.mark.skipif(
    not (models.ROOT / "nano.onnx").exists(),
    reason="run python -m bottle_volume.models",
)
def test_real_onnx(tmp_path, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setenv("ENV", "local")
    client = TestClient(app)
    assert client.get("/ready").is_success
    row = generate(tmp_path, 14)
    data = (tmp_path / row["image"]).read_bytes()
    response = client.post(
        "/v1/analyze",
        files={"photo": data, "second": data},
        data={"nominal_capacity_ml": 700, "diagnostics": True},
    )
    assert response.is_success
    r = response.json()
    assert not r["profile"]["paired"]
    assert "second_view_rejected" in r["warnings"]
    assert r["level"] == pytest.approx(row["level"], abs=0.025)
    monkeypatch.setattr(models, "detect", lambda *_: pytest.fail("inference repeated"))
    corrected = client.post(
        "/v1/recalculate",
        json={"profile": r["profile"], "level": 1, "nominal_capacity_ml": 700},
    )
    assert corrected.json()["estimated_remaining_ml"] == 0


def test_split(tmp_path):
    path = tmp_path / "d"

    def save(groups):
        path.write_text(
            "\n".join(json.dumps({"bottle_id": "x", "group": g}) for g in groups)
        )

    save(["a", "a"])
    assert len({r["split"] for r in load(path)}) == 1
    save(["a", "b"])
    with pytest.raises(ValueError):
        load(path)
