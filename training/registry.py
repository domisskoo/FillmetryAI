"""Promote immutable artifacts only with trusted paired holdout reports."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from bottle_volume.models import SHA, validate_seg


def point(link: Path, target: Path):
    tmp = link.with_suffix(".pending")
    tmp.symlink_to(os.path.relpath(target.resolve(strict=True), link.parent.resolve()))
    os.replace(tmp, link)


def gate(previous: dict, candidate: dict):
    if (
        previous["manifest_sha"] != candidate["manifest_sha"]
        or candidate["split"] != "test"
        or previous["split"] != "test"
        or candidate["mode"] != previous["mode"]
    ):
        raise ValueError("incompatible reports")
    for report in (previous, candidate):
        if set(report["groups"]["source"]) != {"measured"}:
            raise ValueError("real measurements required")
        if not report.get("samples") or any(
            r["source"] != "measured" for r in report["samples"]
        ):
            raise ValueError("no measurements")
    pairs = list(zip(previous["samples"], candidate["samples"], strict=True))
    if any(a["image_id"] != b["image_id"] for a, b in pairs):
        raise ValueError("different inputs")
    baseline, proposed = previous["overall"], candidate["overall"]
    common = [
        (abs(a["accepted"]), abs(b["accepted"]))
        for a, b in pairs
        if a["ok"] and b["ok"]
    ]
    if (
        not proposed["accepted"]
        or proposed["success"] < baseline["success"]
        or proposed["accepted"]["mae"] >= 20
        or proposed["accepted_visible"] is None
        or proposed["accepted_visible"] <= 0.9
        or proposed["false_accept_per_input"] > baseline["false_accept_per_input"]
        or sum(b - a for a, b in common) > 0
        or baseline["accepted"]
        and proposed["accepted"]["mae"] > baseline["accepted"]["mae"]
    ):
        raise ValueError("regression or unmet acceptance criteria")


def check_exposure(model: Path, digest: str, samples: list):
    record = json.loads(model.with_suffix(".exposure.json").read_text())
    seen = record["exposure"]
    if record["sha256"] != digest or "__unknown_parent__" in seen["group"]:
        raise ValueError("unverified training history")
    for key, field in (
        ("image_sha", "image_id"),
        ("group", "group"),
        ("bottle_id", "bottle_id"),
    ):
        if not seen[key] or set(seen[key]).intersection(r[field] for r in samples):
            raise ValueError("missing or overlapping training history")


def promote(root: Path, model: Path, previous: dict, candidate: dict):
    gate(previous, candidate)
    root.mkdir(exist_ok=True, parents=True)
    current = root / "current.onnx"
    if previous["model_sha"] != (current.resolve().stem if current.exists() else SHA):
        raise ValueError("wrong baseline")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if digest != candidate["model_sha"]:
        raise ValueError("model digest changed")
    check_exposure(model, digest, candidate["samples"])
    validate_seg(model, digest)
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        check=True,
        env={
            k: v
            for k, v in os.environ.items()
            if k not in ("SEG_MODEL", "SEG_SHA256", "ENV", "API_KEY")
        },
    )
    target = root / (digest + ".onnx")
    if not target.exists():
        temp = root / (digest + ".tmp")
        with temp.open("xb") as f:
            f.write(model.read_bytes())
        temp.replace(target)
    validate_seg(target, digest)
    target.with_suffix(".json").write_text(
        json.dumps(
            {
                "sha256": digest,
                "version": candidate["version"],
                "holdout": candidate["manifest_sha"],
                "overall": candidate["overall"],
            }
        )
    )
    if current.exists():
        point(root / "previous.onnx", current)
    point(current, target)


def rollback(root: Path):
    target = (root / "previous.onnx").resolve(strict=True)
    if (
        target.parent != root.resolve()
        or json.loads(target.with_suffix(".json").read_text())["sha256"] != target.stem
    ):
        raise ValueError("invalid rollback")
    validate_seg(target, target.stem)
    point(root / "current.onnx", target)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2] == "rollback":
        rollback(root)
    else:
        promote(
            root,
            Path(sys.argv[2]),
            *[json.loads(Path(p).read_text()) for p in sys.argv[3:]],
        )
