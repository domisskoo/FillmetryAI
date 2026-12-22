"""Local atomic promotion and rollback. Restart workers after promotion."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from bottle_volume.models import session


def point(link: Path, target: Path):
    tmp = link.with_suffix(".pending")
    tmp.symlink_to(target.resolve(strict=True))
    os.replace(tmp, link)


def promote(root: Path, model: Path, previous: dict, candidate: dict):
    if (
        previous["manifest_sha"] != candidate["manifest_sha"]
        or candidate["split"] != "test"
        or previous["split"] != "test"
        or candidate["mode"] != previous["mode"]
    ):
        raise ValueError("incompatible reports")
    if set(candidate["groups"]["source"]) != {"measured"}:
        raise ValueError("real measurements required")
    a, b = previous["overall"], candidate["overall"]
    if (
        not b["accepted"]
        or b["success"] < a["success"]
        or (a["accepted"] and b["accepted"]["mae"] > a["accepted"]["mae"])
    ):
        raise ValueError("regression")
    if candidate["version"].split("+")[-1] != model.stem:
        raise ValueError("wrong checkpoint")
    if hashlib.sha256(model.read_bytes()).hexdigest() != candidate["model_sha"]:
        raise ValueError("model digest changed")
    session(model)
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
    root.mkdir(exist_ok=True, parents=True)
    current = root / "current.onnx"
    if current.exists():
        point(root / "previous.onnx", current)
    point(current, model)


def rollback(root: Path):
    point(root / "current.onnx", root / "previous.onnx")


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
