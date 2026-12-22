"""Optional training dependencies. Exercise real weights, not fabricated ONNX."""

import hashlib
import json
from argparse import Namespace

import pytest

from bottle_volume import models
from bottle_volume.engine import Engine
from training.dataset import partition
from training.registry import point, rollback
from training.synthetic import generate


def test_training_lifecycle(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from training.train import train

    torch.set_num_threads(2)
    manifest = tmp_path / "d.jsonl"
    indices = [
        next(i for i in range(low, low + 100) if partition(f"s{i:07}") == s)
        for low, s in [(20, "train"), (120, "val"), (220, "train")]
    ]
    rows = [generate(tmp_path, i) for i in indices]
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows[:2]))
    a = Namespace(
        manifest=manifest,
        out=tmp_path / "v1",
        lr=0.001,
        freeze=0,
        epochs=1,
        seed=5,
        batch=1,
        patience=2,
        resume=False,
        scratch=True,
        regression=False,
        init_checkpoint=None,
        teacher=None,
        teacher_cache=None,
        clip=2.0,
        loss="hybrid",
    )
    train(a)
    a.resume = True
    a.epochs = 2
    train(a)
    old = a.out / "last.pt"
    before = hashlib.sha256(old.read_bytes()).digest()
    assert torch.load(old, map_location="cpu", weights_only=True)["epoch"] == 1
    manifest.write_text(manifest.read_text() + json.dumps(rows[2]) + "\n")
    with pytest.raises(ValueError, match="manifest"):
        train(a)
    a.out = tmp_path / "v2"
    a.init_checkpoint = old
    a.resume = False
    a.lr = 0.0001
    a.epochs = 1
    train(a)
    new = torch.load(a.out / "best.pt", map_location="cpu", weights_only=True)
    assert new["lineage"][-1]["version"] == "v1" and new["epoch"] == 0
    assert new["opt"]["param_groups"][0]["lr"] == a.lr
    assert hashlib.sha256(old.read_bytes()).digest() == before
    monkeypatch.setenv("REGISTRY_ROOT", str(tmp_path))
    monkeypatch.setenv("ENV", "production")
    monkeypatch.setenv("SEG_MODEL", str(tmp_path / "current.onnx"))
    digests = []
    for version in ("v1", "v2"):
        source = tmp_path / version / (version + ".onnx")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        dest = tmp_path / (digest + ".onnx")
        dest.write_bytes(source.read_bytes())
        dest.with_suffix(".json").write_text(
            json.dumps({"sha256": digest, "holdout": "test-fixture"})
        )
        point(tmp_path / "current.onnx", dest)
        if not digests:
            point(tmp_path / "previous.onnx", dest)
        digests.append(digest)
        monkeypatch.setenv("SEG_SHA256", digest)
        assert Engine().ready().get_outputs()[0].shape == [1, 11, 256, 256]
    assert digests[0] != digests[1]
    rollback(tmp_path)
    monkeypatch.setenv("SEG_SHA256", digests[0])
    assert Engine().ready() == models.validate_seg(
        (tmp_path / "current.onnx").resolve(), digests[0]
    )
    from training.registry import check_exposure

    check_exposure(
        source, digest, [{"image_id": "new", "group": "new", "bottle_id": "new"}]
    )
    with pytest.raises(ValueError, match="overlapping"):
        check_exposure(
            source,
            digest,
            [{"image_id": "new", "group": rows[0]["group"], "bottle_id": "new"}],
        )
