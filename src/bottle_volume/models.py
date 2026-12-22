"""Local CPU adapters. Network access is confined to the explicit installer."""

import hashlib
import os
import urllib.request
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort
from scipy.special import expit, softmax

URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_nanodet/object_detection_nanodet_2022nov.onnx"
SHA = "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186"
ROOT = Path(os.getenv("MODEL_DIR", "models"))
CLASSES = [
    "bottle",
    "liquid",
    "interior",
    "neck",
    "shoulder",
    "base",
    "cap",
    "label",
    "transparent",
    "occluded",
    "surface",
]
THREADS = int(os.getenv("CPU_THREADS", "2"))
cv.setNumThreads(1)


def install():
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read(4000000)
    if hashlib.sha256(data).hexdigest() != SHA:
        raise RuntimeError("Checkpoint checksum mismatch")
    ROOT.mkdir(exist_ok=True, parents=True)
    temp = ROOT / "nano.tmp"
    temp.write_bytes(data)
    temp.replace(ROOT / "nano.onnx")


class ModelError(RuntimeError):
    pass


@lru_cache(maxsize=5)
def session(path: Path, expected: str | None = None) -> ort.InferenceSession:
    if path == ROOT / "nano.onnx":
        expected = SHA
    try:
        if not path.is_file() or path.stat().st_size > 256 * 1024**2:
            raise ModelError("invalid model file")
        data = path.read_bytes()
    except OSError as exc:
        raise ModelError("unavailable model") from exc
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ModelError("checksum mismatch")
    o = ort.SessionOptions()
    o.intra_op_num_threads = THREADS
    o.inter_op_num_threads = 1
    o.log_severity_level = 3
    try:
        return ort.InferenceSession(data, o, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ModelError("invalid ONNX") from exc


@lru_cache(maxsize=3)
def validate_seg(path: Path, digest: str):
    if not digest or len(digest) != 64:
        raise ModelError("missing checkpoint checksum")
    s = session(path, digest)
    ins, outs = s.get_inputs(), s.get_outputs()
    if (
        len(ins) != 1
        or len(outs) != 1
        or ins[0].shape != [1, 3, 256, 256]
        or outs[0].shape != [1, len(CLASSES), 256, 256]
        or any(t.type != "tensor(float)" for t in ins + outs)
    ):
        raise ModelError("invalid segmentation contract")
    infer(s, np.zeros((1, 3, 256, 256), dtype="f"))
    return s


def infer(s, x):
    try:
        outputs = s.run(
            None, {s.get_inputs()[0].name: x.astype(np.float32, copy=False)}
        )
    except Exception as exc:
        raise ModelError("inference failed") from exc
    if not all(np.isfinite(v).all() for v in outputs):
        raise ModelError("nonfinite model output")
    return outputs


def run(path: Path, x: np.ndarray):
    s = session(path)
    return infer(s, x)


def detect(rgb: np.ndarray) -> list:
    """Decode COCO bottle boxes from three distributional regression heads."""
    h, w = rgb.shape[:2]
    scale = 416 / max(h, w)
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (416 - a) // 2, (416 - b) // 2
    canvas = np.zeros((416, 416, 3), np.float32)
    canvas[y : y + b, x : x + a] = cv.resize(rgb, (a, b))
    tensor = (canvas - [103.53, 116.28, 123.675]) / [57.375, 57.12, 58.395]
    out = run(ROOT / "nano.onnx", tensor.transpose(2, 0, 1)[None])
    boxes, scores = [], []
    for cls, reg, s in zip(out[:3], out[3:], (8, 16, 32)):
        for i in np.flatnonzero(cls[0, :, 39] > 0.22):
            left, top, right, bottom = (
                softmax(reg[0, i].reshape(4, 8), axis=1) @ np.arange(8) * s
            )
            cy, cx = divmod(int(i), 416 // s)
            u, v = cx * s + (s - 1) / 2 - x, cy * s + (s - 1) / 2 - y
            box = (
                np.rint(
                    np.array([u - left, v - top, left + right, top + bottom]) / scale
                )
                .astype(int)
                .tolist()
            )
            if box[3] > h * 0.15 and box[2] > 8:
                boxes.append(box)
                scores.append(float(cls[0, i, 39]))
    return [
        (boxes[i], scores[i])
        for i in np.ravel(cv.dnn.NMSBoxes(boxes, scores, 0.22, 0.45))
    ]


def semantic(rgb: np.ndarray, path: tuple[Path, str], tta: bool) -> dict:
    """Multilabel full-frame adapter for our training export."""
    x = cv.resize(rgb, (256, 256)).transpose(2, 0, 1)[None] / 255.0
    s = validate_seg(*path)
    z = expit(infer(s, x)[0][0])
    if tta:
        z = (z + expit(infer(s, x[:, :, :, ::-1])[0][0])[:, :, ::-1]) / 2
    return {
        name: cv.resize(p, rgb.shape[1::-1]) for name, p in zip(CLASSES, z, strict=True)
    }


def relative_depth(rgb: np.ndarray, path: Path) -> np.ndarray:
    """Depth Anything V2 Small, fixed 518 square RGB input, diagnostic only."""
    x = (cv.resize(rgb, (518, 518)) / 255.0 - [0.485, 0.456, 0.406]) / [
        0.229,
        0.224,
        0.225,
    ]
    digest = os.getenv("DEPTH_SHA256")
    if not digest:
        raise ModelError("depth checksum required")
    s = session(path, digest)
    depth = infer(s, x.transpose(2, 0, 1)[None])[0].squeeze()
    if depth.ndim != 2:
        raise ModelError("depth output")
    return cv.resize(depth, rgb.shape[1::-1])


if __name__ == "__main__":
    install()
