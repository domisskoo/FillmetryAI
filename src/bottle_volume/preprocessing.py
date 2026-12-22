import io
import os

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

MAX_BYTES = int(os.getenv("MAX_BYTES", "10000000"))
MAX_PIXELS = int(os.getenv("MAX_PIXELS", "20000000"))


def decode(data: bytes) -> np.ndarray:
    if len(data) > MAX_BYTES:
        raise ValueError("file_limit")
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as im:
            if (
                im.width * im.height > MAX_PIXELS
                or min(im.size) < 48
                or max(im.size) > 10000
                or max(im.size) > 12 * min(im.size)
                or getattr(im, "is_animated", False)
            ):
                raise ValueError("image_dimensions")
            return np.array(ImageOps.exif_transpose(im).convert("RGB"))
    except (OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise ValueError("invalid_image") from e


def resize(rgb: np.ndarray, accurate: bool) -> np.ndarray:
    s = min(1, (1400 if accurate else 640) / max(rgb.shape[:2]))
    return cv.resize(rgb, None, fx=s, fy=s, interpolation=cv.INTER_AREA)


def quality(rgb: np.ndarray, mask: np.ndarray) -> tuple:
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    v = gray[mask]
    bright = (gray > 246) & mask
    glare = cv.morphologyEx(
        bright.astype("uint8"), cv.MORPH_OPEN, np.ones((7, 3), np.uint8)
    )
    metrics = {
        "sharpness": float(cv.Laplacian(gray, cv.CV_32F)[mask].var()),
        "brightness": float(v.mean()),
        "clipped": float((v > 250).mean()),
        "glare": float(glare.sum() / len(v)),
    }
    warnings = [
        k
        for k, bad in zip(
            ("blur", "dark", "overexposed", "glare"),
            (
                metrics["sharpness"] < 18,
                v.mean() < 45,
                metrics["clipped"] > 0.25,
                metrics["glare"] > 0.14,
            ),
        )
        if bad
    ]
    return metrics, warnings


def marker_height(rgb: np.ndarray, pixels: int, size_mm: float) -> float:
    detector = cv.aruco.ArucoDetector(
        cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    )
    corners, _, _ = detector.detectMarkers(rgb)
    if len(corners) != 1:
        raise ValueError("one_marker_required")
    sides = np.linalg.norm(
        np.diff(corners[0][0], axis=0, append=corners[0][0, :1]), axis=1
    )
    if sides.min() < 20 or sides.max() / sides.min() > 1.12:
        raise ValueError("marker_perspective")
    return float(size_mm * pixels / sides.mean())


def undistort(rgb: np.ndarray, intrinsics: tuple, distortion: tuple) -> np.ndarray:
    """Apply a supplied OpenCV pinhole calibration in EXIF-corrected pixels."""
    fx, fy, cx, cy = intrinsics
    if min(fx, fy) <= 0:
        raise ValueError("invalid camera focal length")
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
    return cv.undistort(rgb, k, np.array(distortion, dtype=float))
