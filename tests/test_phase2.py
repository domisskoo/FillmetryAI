import hashlib
import json

import cv2 as cv
import numpy as np
import pytest
from fastapi.testclient import TestClient

from bottle_volume import api, models
from bottle_volume.engine import Engine, Result, recalculate
from bottle_volume.geometry import Profile, build, view_quality
from bottle_volume.segmentation import Refusal
from training.dataset import load
from training.registry import gate
from training.synthetic import generate


def image():
    a = np.full((256, 180, 3), 200, np.uint8)
    a[20:230, 50:130] = 150
    a[120:230, 50:130] = 40
    return cv.imencode(".png", a)[1].tobytes()


def engine():
    return Engine(lambda rgb, *args: (rgb[:, :, 0] != 200, 0.9, {}))


def test_auto_keeps_useful_fast(monkeypatch):
    e = engine()

    def infer(*args):
        if args[-1]:
            raise Refusal("weak_contour")
        r = recalculate(build(np.full(200, 70.0), risk=0.8), 0.6, 700)
        return r

    monkeypatch.setattr(e, "_pass", infer)
    result = e.analyze(image())
    assert result.level == 0.6 and result.estimated_remaining_ml > 0
    assert len(result.metrics["passes"]) == 2 and result.manual_review_required


def test_disagreement(monkeypatch):
    e = engine()

    def infer(*args):
        return recalculate(
            build(np.full(200, 70.0), risk=0.2 if args[-1] else 0.8),
            0.65 if args[-1] else 0.45,
            700,
        )

    monkeypatch.setattr(e, "_pass", infer)
    r = e.analyze(image())
    assert "pass_disagreement" in r.warnings and r.status == "manual_review_required"


def test_relative_and_policy():
    assert engine().analyze(image(), ocr=False).status == "relative_success"
    assert (
        engine().analyze(image(), min_reliability=1, ocr=False).manual_review_required
    )


def test_no_fake_measurement(monkeypatch):
    monkeypatch.setenv("API_KEY", "key")
    monkeypatch.setattr(api, "engine", engine())
    client = TestClient(api.app, headers={"X-API-Key": "key"})
    a = client.post(
        "/v1/analyze", files={"photo": image()}, data={"nominal_capacity_ml": 700}
    ).json()
    params = {
        "profile": a["profile"],
        "profile_signature": a["profile_signature"],
        "nominal_capacity_ml": 700,
        "level": 0,
    }
    r = client.post("/v1/recalculate", json=params).json()
    assert (
        r["provenance"] == "verified_profile"
        and r["model_version"] == a["model_version"]
    )
    assert r["estimated_remaining_ml"] == 700 and r["manual_review_required"]
    params["profile"]["risk"] = 0.99
    assert client.post("/v1/recalculate", json=params).status_code == 422
    del params["profile_signature"]
    r = client.post("/v1/recalculate", json=params).json()
    assert r["provenance"] == "client_profile" and r["model_version"] == "unverified"
    params["profile"]["width"][0] = -2
    assert client.post("/v1/recalculate", json=params).status_code == 422


def test_auth_rate_and_busy(monkeypatch):
    c = TestClient(api.app)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("ENV", raising=False)
    assert c.get("/v1/model-info").status_code == 503
    monkeypatch.setenv("API_KEY", "secret")
    c.headers["x-api-key"] = "secret"
    monkeypatch.setenv("RATE_PER_MINUTE", "0")
    assert c.post("/v1/analyze", files={"photo": image()}).status_code == 429
    monkeypatch.setenv("RATE_PER_MINUTE", "1000")
    monkeypatch.setattr(api, "slots", api.asyncio.Semaphore(0))
    assert c.post("/v1/analyze", files={"photo": image()}).status_code == 429


@pytest.mark.parametrize("bad", ["missing", "broken", "hash"])
def test_bad_models(bad, tmp_path, monkeypatch):
    path = tmp_path / "model.onnx"
    if bad != "missing":
        path.write_bytes(b"bad")
    monkeypatch.setenv("SEG_MODEL", str(path))
    monkeypatch.setenv(
        "SEG_SHA256", hashlib.sha256(b"bad").hexdigest() if bad != "hash" else "0" * 64
    )
    monkeypatch.setenv("ENV", "local")
    monkeypatch.setattr(api, "engine", Engine())
    assert TestClient(api.app).get("/ready").status_code == 503
    with pytest.raises(models.ModelError):
        api.engine.analyze(image())


def test_heel_and_views():
    v = np.r_[np.ones(55) * 20, np.ones(145) * 80]
    assert view_quality(v, v) == pytest.approx(1)
    assert view_quality(v, np.ones_like(v) * 80) == 0
    assert build(v, heel=0.9).values(0.93, 750)[1] == 0
    raw = build(v).model_dump()
    raw["depth"] = [5000] * len(v)
    with pytest.raises(ValueError):
        Profile(**raw)


def test_label_rejection(tmp_path):
    r = generate(tmp_path, 1021)
    if not (models.ROOT / "nano.onnx").is_file():
        pytest.skip("install NanoDet")
    result = Engine().analyze(
        (tmp_path / r["image"]).read_bytes(), nominal_capacity_ml=700
    )
    assert result.level is None and result.manual_review_required


def test_repeated_image(tmp_path):
    (tmp_path / "a").write_bytes(image())
    path = tmp_path / "rows"
    path.write_text(
        "\n".join(
            json.dumps({"image": "a", "bottle_id": i, "group": i})
            for i in ("family1", "family2")
        )
    )
    with pytest.raises(ValueError, match="repeated"):
        load(path)


def test_gate_rejects_mismatched_images():
    report = {
        "manifest_sha": "id",
        "split": "test",
        "mode": "AUTO",
        "groups": {"source": {"measured": {}}},
        "samples": [{"image_id": "a", "source": "measured"}],
    }
    with pytest.raises(ValueError, match="different inputs"):
        gate(report, {**report, "samples": [{"image_id": "b", "source": "measured"}]})


def test_time_limit(monkeypatch):
    import time

    class Slow:
        def analyze(self, *a, **kw):
            time.sleep(0.15)
            return Result()

    monkeypatch.setattr(api, "engine", Slow())
    monkeypatch.setenv("REQUEST_TIMEOUT", ".03")
    monkeypatch.setenv("API_KEY", "key")
    c = TestClient(api.app, headers={"X-API-Key": "key"})
    assert c.post("/v1/analyze", files={"photo": image()}).status_code == 504


def test_conflicting_reflection():
    from bottle_volume.liquid import locate

    rgb = np.full((300, 100, 3), 220, np.uint8)
    rgb[80:] = 130
    rgb[213:] = 95
    rgb[213:215] = 20
    y, _, report, error = locate(rgb, 0, np.full(300, 50), np.full(300, 90), {}, True)
    assert y is None and error == "interface_conflict" and report["meniscus"]


def test_second_view_used():
    side = cv.imdecode(np.frombuffer(image(), np.uint8), 1)
    side[:, :65] = 200
    side[:, 115:] = 200
    result = engine().analyze(
        image(), cv.imencode(".png", side)[1].tobytes(), ocr=False, level=0.5
    )
    assert result.profile.paired and result.profile.view_quality > 0.9
    assert max(result.profile.depth) < max(result.profile.width)


def test_gate_rejects_regressions_and_simulations():
    report = {
        "manifest_sha": "paired",
        "split": "test",
        "mode": "AUTO",
        "groups": {"source": {"measured": {}}},
        "samples": [
            {"image_id": "id", "source": "measured", "ok": True, "accepted": 4}
        ],
        "overall": {
            "success": 1,
            "accepted": {"mae": 4},
            "accepted_visible": 1,
            "false_accept_per_input": 0,
        },
    }
    gate(report, report)
    for change in (
        {"success": 0.9},
        {"accepted_visible": 0.9},
        {"accepted": {"mae": 22}},
        {"false_accept_per_input": 0.1},
    ):
        with pytest.raises(ValueError, match="regression"):
            gate(report, {**report, "overall": {**report["overall"], **change}})
    with pytest.raises(ValueError, match="real measurements"):
        gate(report, {**report, "groups": {"source": {"simulation": {}}}})


def test_deployment_review_policy(monkeypatch):
    monkeypatch.setenv("API_KEY", "key")
    monkeypatch.setenv("REQUIRE_REVIEW", "1")
    monkeypatch.setattr(api, "engine", engine())
    c = TestClient(api.app, headers={"X-API-Key": "key"})
    assert c.get("/v1/model-info").json()["require_review"]
    for fields in ({"nominal_capacity_ml": 700}, {"ocr": "false"}):
        r = c.post(
            "/v1/analyze",
            files={"photo": image()},
            data={**fields, "min_reliability": 0, "diagnostics": True},
        ).json()
        assert r["status"] == "manual_review_required" and r["manual_review_required"]
        assert r["diagnostics"]["annotated"]
        assert "deployment_review_policy" in r["warnings"] and r["profile_signature"]
