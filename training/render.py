"""Parallel independent Blender processes with resumable, atomic scene records."""

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def render(job):
    root, seed, size, background = job
    name = root / f"cycles-{seed:08d}"
    marker = name.with_suffix(".json")
    if marker.exists():
        row = json.loads(marker.read_text())
        if (
            row.get("background", "bar") != background
            or row["camera"]["size"] != size
            or row["version"] != "cycles2"
        ):
            raise ValueError("use a new folder for a different resolution")
        if name.with_suffix(".png").is_file() and name.with_suffix(".npz").is_file():
            return row
    if shutil.disk_usage(root).free < 256 * 1024**2 + size * size * 32:
        raise OSError("insufficient free disk")
    with name.with_suffix(".log").open("w") as log:
        subprocess.run(
            [
                "blender",
                "-b",
                "-t",
                "1",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "-P",
                str(Path(__file__).with_name("cycles.py")),
                "--",
                background,
                str(name.resolve()),
                str(seed),
                str(size),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    row = json.loads(marker.read_text())
    with np.load(name.with_suffix(".npz")) as f:
        if (
            f["masks"].shape != (11, size, size)
            or not f["depth"].any()
            or not 0 <= row["actual_ml"] <= row["nominal_capacity_ml"]
        ):
            raise ValueError("invalid render")
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    for key, v in [("count", 4), ("start", 0), ("size", 384), ("workers", 1)]:
        parser.add_argument("--" + key, type=int, default=v)
    parser.add_argument("--background", choices=["bar", "single"], default="bar")
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(
            render,
            (
                (a.out, i, a.size, a.background)
                for i in range(a.start, a.start + a.count)
            ),
        ):
            print(json.dumps(row), flush=True)
