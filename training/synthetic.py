"""Vectorized pinhole projection of sampled superellipses with randomized shading."""

import argparse
import json
import math
from pathlib import Path

import cv2 as cv
import numpy as np

from bottle_volume.models import CLASSES


def generate(root: Path, index: int) -> dict:
    rng = np.random.default_rng(index)
    u = rng.uniform
    shape = ["cylindrical", "rectangular", "elliptical", "irregular"][index % 4]
    height = u(220, 320)
    n = 512
    z = (np.arange(n) + 0.5) / n
    shoulder = u(0.18, 0.35)
    radius = u(32, 47) * np.interp(
        z,
        [0, 0.02, 0.075, 0.085, shoulder - 0.06, shoulder, shoulder + 0.04, 0.97, 1],
        [0.34, 0.38, 0.38, 0.32, 0.35, 0.8, 1, 1, 0.92],
    )
    if shape == "irregular":
        radius *= 1 + 0.13 * np.sin(20 * z)
    depth = radius * (u(0.48, 0.8) if shape == "elliptical" else 1)
    exponent = 12 if shape == "rectangular" else 2
    wall = u(1.3, 3.8)
    base = u(0.925, 0.975)
    a = (radius - wall) * ((z > 0.055) & (z < base))
    b = np.maximum(0, depth - wall) * (a > 0)
    full = u(0.085, 0.16)
    level = [full, 1.0, u(full, base), u(full, base), u(full, base)][index % 5]
    area = 4 * a * b * math.gamma(1 + 1 / exponent) ** 2 / math.gamma(1 + 2 / exponent)

    def volume(y):
        return float(area[z >= y].sum() * height / n / 1000)

    H, W = 512, 352
    Y, X = np.mgrid[:H, :W]
    focal = u(850, 2200)
    distance = focal * height / u(385, 465)
    cx = W / 2 + u(-20, 20)
    slope = u(-0.15, 0.15)
    # Project each cross section from its central plane.
    h = (Y - H / 2) * distance / (focal - slope * (Y - H / 2))
    Z = distance + h * slope
    x = (X - cx) * Z / focal
    v = h / height + 0.5
    i = np.clip((v * n).astype(int), 0, n - 1)
    r = radius[i]
    inside = (v >= 0) & (v < 1)
    outer = inside & (abs(x) < r)
    inner = inside & (abs(x) < a[i])
    wet = inner & (v >= level)
    q = x / r
    front = Z - depth[i] * np.maximum(0, 1 - abs(q) ** exponent) ** (1 / exponent)
    bg = np.broadcast_to(u(125, 245, 3), (H, W, 3)).copy() + u(-45, 45) * (
        Y[:, :, None] / H - 0.5
    )
    if index % 3 == 0:
        bg += 12 * np.sin(X[:, :, None] / 21)
    # Approximate refraction via normal-dependent background lookup.
    img = bg.copy()
    img[outer] = bg[Y[outer], np.clip((X - 34 * q).astype(int), 0, W - 1)[outer]] * u(
        0.68, 0.95, 3
    )
    img[outer & ~inner] *= 0.55
    img[wet] *= u(0.25, 0.95, 3) if index % 6 else 0.91
    surface = inner & (abs(v - level) < 0.004)
    img[surface] *= 0.55
    img[outer] += 105 * np.exp(-(((q[outer, None] - 0.68) / 0.075) ** 2))
    cap = outer & (v < 0.075)
    img[cap] = u(10, 95, 3)
    label = outer & (v > 0.47) & (v < 0.73) & (abs(q) < 0.95) & (index % 3 == 1)
    img[label] = u(90, 250, 3)
    if label.any():
        cv.putText(
            img, "RESERVE", (int(cx) - 46, 300), 0, 0.55, (35, 30, 30), 1, cv.LINE_AA
        )
    occ = outer & (X < cx - 15) & (v > 0.68) & (index % 7 == 6)
    img[occ] = u(10, 135, 3)
    masks = [
        outer,
        wet,
        inner,
        outer & (v < shoulder - 0.06),
        outer & (abs(v - shoulder) < 0.06),
        outer & (v > base),
        cap,
        label,
        inner & ~label & ~occ,
        occ,
        surface,
    ]
    name = f"s{index:07}"
    root.mkdir(parents=True, exist_ok=True)
    cv.imwrite(
        str(root / (name + ".png")),
        np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype("uint8"),
    )
    np.savez_compressed(
        root / (name + ".npz"),
        masks=np.array(masks, dtype="uint8"),
        depth=np.where(outer, front, 0).astype("f"),
        outer_radii=np.array([radius, depth]),
        inner_radii=np.array([a, b]),
        exponent=exponent,
    )
    return {
        "image": name + ".png",
        "annotation": name + ".npz",
        "group": name,
        "bottle_id": name,
        "shape": shape,
        "glass": "tinted",
        "transparency": "transparent",
        "lighting": "synthetic",
        "visible": bool((surface & ~label & ~occ).any()),
        "height_mm": height,
        "level": level,
        "full": full,
        "nominal_capacity_ml": volume(full),
        "actual_ml": volume(level),
        "source": "simulation",
        "camera": {
            "focal_px": focal,
            "cx": cx,
            "cy": H / 2,
            "distance_mm": distance,
            "slope": slope,
        },
        "classes": CLASSES,
        "version": "sim1",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--start", type=int, default=0)
    args = p.parse_args()
    for j in range(args.start, args.start + args.count):
        print(json.dumps(generate(args.root, j)), flush=True)
