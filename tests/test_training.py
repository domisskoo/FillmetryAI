import json

import numpy as np
import pytest

from bottle_volume.engine import Result
from training.coco import convert
from training.feedback import Feedback, export
from training.registry import point, promote, rollback


def test_polygon(tmp_path):
    path = tmp_path / "a.json"
    path.write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "name": "bottle"}],
                "images": [
                    {"id": 3, "height": 20, "width": 20, "file_name": "foo.jpg"}
                ],
                "annotations": [
                    {
                        "image_id": 3,
                        "category_id": 1,
                        "segmentation": [[1, 1, 1, 10, 10, 10, 10, 1]],
                    }
                ],
            }
        )
    )
    r = next(convert(path, tmp_path, {"foo.jpg": {"group": "g", "bottle_id": "b"}}))
    assert np.load(tmp_path / r["annotation"])["masks"][0].sum() == 100
    assert "actual_ml" not in r


def test_feedback(tmp_path):
    f = Feedback(
        prediction=Result(),
        image="x",
        bottle_id="a",
        group="b",
        corrected_level=0.3,
        confirmed_capacity_ml=700,
        remaining_ml=350,
        evidence="estimated",
        reason="reflection",
        approved=True,
    )
    src = tmp_path / "src"
    src.write_text(
        f.model_dump_json()
        + "\n"
        + f.model_copy(update={"consent": True}).model_dump_json()
    )
    export(src, tmp_path / "out")
    assert json.loads((tmp_path / "out").read_text())["actual_ml"] is None


def test_rollback(tmp_path):
    a = tmp_path / "old"
    a.touch()
    point(tmp_path / "previous.onnx", a)
    with pytest.raises(OSError):
        rollback(tmp_path)
    assert not (tmp_path / "current.onnx").exists()
    report = {
        "manifest_sha": "test",
        "mode": "AUTO",
        "split": "test",
        "groups": {"source": {"simulation": {}}},
    }
    with pytest.raises(ValueError):
        promote(tmp_path, a, report, report)
