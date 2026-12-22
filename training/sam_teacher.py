"""Optional Sagieppel SAM2 small teacher. Isolated from the inference install."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.special import expit

from bottle_volume.segmentation import from_mask

CHECKSUM = "dcd97bdc724a8bba9b73d25ce0bb287790f7a334b05af7e28b3e3901e26b45e9"


class Teacher:
    def __init__(self, path: Path, device="cpu"):
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != CHECKSUM:
                raise ValueError("unexpected SAM2 teacher digest")
            f.seek(0)
            weights = torch.load(f, map_location="cpu", weights_only=True)
        model = build_sam2("sam2_hiera_s.yaml", device=device)
        model.load_state_dict(weights, strict=True)
        self.predictor = SAM2ImagePredictor(model.eval())

    def maps(self, rgb: np.ndarray):
        import torch

        h, w = rgb.shape[:2]
        s = 1024 / max(h, w)
        a, b = round(w * s), round(h * s)
        canvas = np.zeros((1024, 1024, 3), np.uint8)
        canvas[:b, :a] = cv.resize(rgb, (a, b))
        with torch.inference_mode():
            self.predictor.set_image(canvas[None])
            logits, _, _ = self.predictor.predict(
                point_coords=np.ones((1, 2), np.float32),
                point_labels=np.ones(1, np.int32),
                multimask_output=True,
                return_logits=True,
            )
        return {
            name: cv.resize(expit(layer[:b, :a]), (w, h))
            for name, layer in zip(
                ("bottle", "filled", "transparent"), logits, strict=True
            )
        }

    def __call__(self, rgb, accurate, path):
        maps = self.maps(rgb)
        mask = maps["bottle"] > 0.5
        return from_mask(
            mask, float(maps["bottle"][mask].mean()) if mask.any() else 0, maps
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cpu")
    from .dataset import load

    args = p.parse_args()
    teacher = Teacher(args.checkpoint, args.device)
    args.out.mkdir(exist_ok=True, parents=True)
    for r in load(args.manifest):
        if r["split"] != "train":
            continue
        data = (args.manifest.parent / r["image"]).read_bytes()
        target = args.out / (hashlib.sha256(data).hexdigest() + ".npz")
        if target.exists():
            continue
        start = time.perf_counter()
        maps = teacher.maps(cv.imdecode(np.frombuffer(data, np.uint8), 1)[:, :, ::-1])
        np.savez_compressed(
            target,
            **{k: cv.resize(v, (256, 256)).astype("float16") for k, v in maps.items()},
        )
        print(
            json.dumps(
                {
                    "elapsed": time.perf_counter() - start,
                    "means": {k: float(v.mean()) for k, v in maps.items()},
                }
            ),
            flush=True,
        )
