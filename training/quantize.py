"""Experimental QDQ export, never promotes the result."""

import argparse
import hashlib
from pathlib import Path

import cv2 as cv
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

from bottle_volume.models import validate_seg

from .dataset import load


class Reader(CalibrationDataReader):
    def __init__(self, path):
        self.files = iter(
            [path.parent / r["image"] for r in load(path) if r["split"] == "train"][:64]
        )

    def get_next(self):
        f = next(self.files, None)
        if f is None:
            return None
        x = cv.resize(cv.imread(str(f)), (256, 256))[:, :, ::-1]
        return {"input": x.transpose(2, 0, 1)[None].astype("f") / 255}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "manifest", "out"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    if a.out.exists():
        raise ValueError("output exists")
    quantize_static(
        a.model,
        a.out,
        Reader(a.manifest),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv"],
    )
    sha = hashlib.sha256(a.out.read_bytes()).hexdigest()
    validate_seg(a.out, sha)
    print(sha)
