"""One JSONL row per view. Partition entire design families together."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from bottle_volume.models import CLASSES


def load(path: Path) -> list:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = {}
    seen = {}
    train_only = {r["group"] for r in rows if r.get("train_only")}
    for r in rows:
        if (
            not r["group"]
            or not r["bottle_id"]
            or ids.setdefault(r["bottle_id"], r["group"]) != r["group"]
        ):
            raise ValueError("inconsistent design group")
        # External samples with unknown identities stay in training only.
        r["split"] = "train" if r["group"] in train_only else partition(r["group"])
        for key in ("image", "annotation"):
            if key not in r:
                continue
            f = (path.parent / r[key]).resolve()
            if key == "annotation" and not f.is_relative_to(path.parent.resolve()):
                raise ValueError("unsafe annotation path")
            if key == "image":
                with f.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if seen.setdefault(digest, r["group"]) != r["group"]:
                    raise ValueError("image repeated across groups")
                r["image_sha"] = digest
    return rows


def partition(group: str) -> str:
    k = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 10
    return "test" if k == 0 else ("val" if k < 3 else "train")


def import_labpics(root: Path, out: Path):
    """Import explicit vessel, liquid and transparent masks without inferring ml."""
    out.mkdir(parents=True, exist_ok=True)
    for mask in root.rglob("*.png"):
        if mask.parent.name == "1_Vessel":
            image = mask.parents[2] / "Image" / (mask.stem + ".jpg")
        elif mask.name == "Vessel.png" and mask.parent.name == "FullImage":
            image = mask.parents[2] / "Image.jpg"
        else:
            continue
        if not image.exists():
            continue
        m = cv.imread(str(mask), 0)
        if m is None:
            continue
        name = hashlib.sha256(str(mask).encode()).hexdigest()[:20]
        masks = np.zeros((len(CLASSES), *m.shape), np.uint8)
        masks[0] = m > 0
        classes = ["bottle"]
        if mask.parent.name == "FullImage":
            for label in ("liquid", "transparent"):
                f = mask.with_name(label.title() + ".png")
                if f.exists():
                    masks[CLASSES.index(label)] = cv.imread(str(f), 0) > 0
                    classes.append(label)
        np.savez_compressed(out / (name + ".npz"), masks=masks)
        yield {
            "image": str(image.resolve()),
            "annotation": name + ".npz",
            "classes": classes,
            "source": "LabPics",
            "group": "labpics",
            "bottle_id": name,
            "train_only": True,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    for r in import_labpics(a.root, a.out):
        print(json.dumps(r))
