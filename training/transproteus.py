"""Preserve non-liquid content and raw depth separately from supervised channels."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from bottle_volume.models import CLASSES


def convert(root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for image in root.rglob("VesselWithContent_*_RGB.jpg"):
        folder = image.parent
        suffix = image.name.removeprefix("VesselWithContent_").removesuffix("_RGB.jpg")
        vessel = cv.imread(str(folder / "VesselMask.png"), 0)
        content = cv.imread(str(folder / f"Content_{suffix}_Mask.png"))
        depth = cv.imread(str(folder / f"VesselWithContent_{suffix}_Depth.png"), -1)
        if any(v is None for v in (vessel, content, depth)):
            continue
        masks = np.zeros((len(CLASSES), *vessel.shape), np.uint8)
        masks[0] = vessel > 0
        name = hashlib.sha256(str(image).encode()).hexdigest()[:16] + ".npz"
        np.savez_compressed(out / name, masks=masks, content=content, raw_depth=depth)
        yield {
            "image": str(image.resolve()),
            "annotation": name,
            "classes": ["bottle"],
            "source": "TransProteus",
            "group": "transproteus",
            "bottle_id": str(folder),
            "train_only": True,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    for row in convert(a.root, a.out):
        print(json.dumps(row))
