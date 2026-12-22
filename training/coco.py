"""COCO polygon importer for reviewed bottle datasets such as LiquiContain."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np

from bottle_volume.models import CLASSES


def convert(path: Path, out: Path, groups: dict):
    data = json.loads(path.read_text())
    categories = {c["id"]: c["name"].lower() for c in data["categories"]}
    by = defaultdict(list)
    for ann in data["annotations"]:
        by[ann["image_id"]].append(ann)
    out.mkdir(exist_ok=True, parents=True)
    for im in data["images"]:
        name = im["file_name"]
        if name not in groups:
            continue
        if (
            not (path.parent / name).resolve().is_relative_to(path.parent.resolve())
            or type(im["id"]) is not int
        ):
            raise ValueError("unsafe COCO path")
        masks = np.zeros((len(CLASSES), im["height"], im["width"]), np.uint8)
        for ann in by[im["id"]]:
            label = categories[ann["category_id"]]
            if label not in CLASSES:
                continue
            if not isinstance(ann["segmentation"], list):
                raise TypeError("COCO polygon export required")
            for poly in ann["segmentation"]:
                cv.fillPoly(
                    masks[CLASSES.index(label)],
                    [np.rint(poly).astype(np.int32).reshape(-1, 2)],
                    1,
                )
        if not masks[0].any():
            continue
        dest = f"coco-{im['id']}.npz"
        np.savez_compressed(out / dest, masks=masks)
        yield dict(
            image=str((path.parent / name).resolve()),
            annotation=dest,
            classes=sorted(set(categories.values()) & set(CLASSES)),
            source="coco",
            **groups[name],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ["path", "out", "groups"]:
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    for row in convert(a.path, a.out, json.loads(a.groups.read_text())):
        print(json.dumps(row))
