"""Layers run top to bottom. Coordinates denote edges in normalized bottle height."""

from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.ndimage import gaussian_filter1d

Shape = Literal[
    "cylindrical",
    "rectangular",
    "rounded_rectangular",
    "elliptical",
    "conical",
    "spherical",
    "flat_flask",
    "irregular",
]
Capacity = Annotated[float, Field(gt=0, le=50000)]
Level = Annotated[float, Field(ge=0, le=1)]
Vector = Annotated[
    list[Annotated[float, Field(ge=0, le=5000)]], Field(min_length=2, max_length=5000)
]


def cumulative(area: np.ndarray, dh: float) -> np.ndarray:
    """Remaining volume at each layer boundary, in cubic input units."""
    if (
        not np.isfinite(dh)
        or dh <= 0
        or np.any(area < 0)
        or not np.isfinite(area).all()
    ):
        raise ValueError("invalid layers")
    return np.r_[np.cumsum(area[::-1])[::-1] * dh, 0]


class Profile(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    width: Vector
    depth: Vector
    factor: Annotated[list[Annotated[float, Field(gt=0, le=1)]], Field(max_length=5000)]
    wall: Vector
    shape: Shape
    height_mm: float | None = Field(default=None, gt=0, le=5000)
    full: float = Field(default=0.09, ge=0, le=0.5)
    paired: bool = False
    risk: Level = 0.5
    view_quality: Level = 0
    perspective: Level = 0
    sigma_level: Level = 0.015
    capacity_sigma: Level = 0
    heel: Level = 0.96
    wall_source: Literal["prior", "edges", "edges_and_mask"] = "prior"
    origin: str = Field(default="client", max_length=120)
    assumptions: list[Annotated[str, Field(max_length=80)]] = Field(
        default_factory=list, max_length=32
    )

    @model_validator(mode="after")
    def validate_layers(self):
        if (
            len({len(v) for v in [self.width, self.depth, self.factor, self.wall]}) != 1
            or self.curve()[int(self.full * len(self.width))] <= 0
        ):
            raise ValueError("invalid profile")
        limit = 2 * (self.height_mm or 1)
        if (
            max(max(self.width), max(self.depth), max(self.wall)) > limit
            or self.height_mm
            and self.curve()[0] > 50_000_000
        ):
            raise ValueError("implausible dimensions")
        if any((w == 0) != (d == 0) for w, d in zip(self.width, self.depth)):
            raise ValueError("invalid empty cross section")
        return self

    def curve(self) -> np.ndarray:
        return cumulative(
            np.array(self.width) * self.depth * self.factor,
            (self.height_mm or 1) / len(self.width),
        )

    def values(self, y: float, capacity: float | None) -> tuple:
        if not 0 <= y <= 1 or (capacity is not None and not 0 < capacity <= 50000):
            raise ValueError("invalid measurement")
        c = self.curve()
        now, full = np.interp([y, self.full], np.linspace(0, 1, len(c)), c)
        ratio = min(1.0, now / full)
        return float(ratio), float(capacity * ratio) if capacity else (
            float(now / 1000) if self.height_mm else None
        )


def silhouette(mask: np.ndarray) -> tuple:
    y, _x = np.nonzero(mask)
    if len(y) < 300:
        raise ValueError("no_contour")
    t, b = y.min(), y.max() + 1
    m = mask[t:b]
    left = m.argmax(1)
    right = m.shape[1] - m[:, ::-1].argmax(1)
    valid = np.flatnonzero(m.any(1))

    def smooth(v):
        return gaussian_filter1d(
            np.interp(np.arange(len(m)), valid, v[valid]), max(1, len(m) * 0.007)
        )

    return int(t), smooth((left + right) / 2), smooth(right - left)


def build(
    width: np.ndarray,
    side: np.ndarray | None = None,
    height: float | None = None,
    shape: Shape | None = None,
    full: float | None = None,
    risk: float = 0.5,
    *,
    wall_fraction=0.027,
    heel=0.96,
    wall_source="prior",
    view_quality=0.0,
) -> Profile:
    """Estimate an inner surface with explicit glass, heel and punt priors."""
    n = max(32, round(height)) if height else len(width)
    z = (np.arange(n) + 0.5) / n

    def sample(v):
        return (
            np.interp(z, (np.arange(len(v)) + 0.5) / len(v), v) / len(v) * (height or 1)
        )

    w = sample(width)
    d = sample(side) if side is not None else w.copy()
    body = w[int(0.42 * n) : int(0.9 * n)]
    ratio = np.median(d / w)
    slope = np.polyfit(np.linspace(0, 1, len(body)), body, 1)[0] / body.mean()
    neck_end = float(z[np.argmax(w > 0.68 * np.median(body))])
    if full is None:
        full = float(np.clip(0.55 * neck_end, 0.08, 0.15))
    if shape is None:
        if min(ratio, 1 / ratio) < 0.46:
            shape = "flat_flask"
        elif w.max() / (height or 1) > 0.65 and w[-n // 12] < 0.85 * w.max():
            shape = "spherical"
        elif abs(slope) > 0.25:
            shape = "conical"
        elif body.std() / body.mean() > 0.08:
            shape = "irregular"
        elif (
            side is not None
            and abs(ratio - 1) > 0.13
            and body.std() / body.mean() < 0.017
            and np.std(d[n // 2 : 4 * n // 5]) / d.max() < 0.017
            and 0.1 < neck_end < 0.4
        ):
            shape = "rounded_rectangular"
        elif abs(ratio - 1) > 0.13:
            shape = "elliptical"
        else:
            shape = "cylindrical"
    wall = (
        wall_fraction
        * min(w.max(), d.max())
        * (1 + 0.35 * (z < neck_end) + 0.55 * (z > 0.88))
    )
    active = (z >= 0.035) & (z < heel)
    wi, di = [np.maximum(0, v - 2 * wall) * active for v in (w, d)]
    wi[(wi == 0) | (di == 0)] = 0
    di[wi == 0] = 0
    # Rounded rectangle: remove four corner segments. Blend to round neck.
    corner = {"rectangular": 0, "rounded_rectangular": 0.18, "flat_flask": 0.31}.get(
        shape
    )
    factor = np.full(n, np.pi / 4)
    if corner is not None:
        rect = 1 - (4 - np.pi) * corner**2 * np.minimum(wi, di) / np.maximum(
            np.maximum(wi, di), 1e-8
        )
        factor += (rect - factor) * np.clip(
            (z - max(0.15, neck_end) + 0.05) / 0.12, 0, 1
        )
    factor *= 1 - 0.32 * np.clip((z - heel + 0.05) / 0.05, 0, 1) ** 2
    return Profile(
        width=wi,
        depth=di,
        wall=wall,
        factor=factor,
        shape=shape,
        height_mm=height,
        paired=side is not None,
        full=full,
        risk=risk,
        heel=heel,
        wall_source=wall_source,
        view_quality=view_quality,
    )


def inner_evidence(rgb, t, c, w, maps) -> dict:
    """Measure symmetric wall transitions and the inner heel in rectified rows."""
    import cv2 as cv

    n = len(c)
    cols = np.linspace(-0.5, 0.5, 161)
    x = (c[:, None] + w[:, None] * cols).astype("f")
    y = np.broadcast_to(np.arange(t, t + n, dtype="f")[:, None], x.shape)

    def sample(a):
        return cv.remap(a, x, y, cv.INTER_LINEAR)

    gray = sample(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)).astype(float)
    side = np.minimum(
        np.diff(gray, axis=1)[:, 2:17], np.diff(gray[:, ::-1], axis=1)[:, 2:17]
    )
    reliable = side.max(1) > 10
    offsets = (side.argmax(1) + 2.5) / 160
    body = (np.arange(n) > n * 0.4) & (np.arange(n) < n * 0.9) & reliable
    wall = (
        float(np.median((offsets * w)[body]) / w.max())
        if body.sum() > 0.18 * n
        else 0.027
    )
    wall = float(np.clip(wall, 0.015, 0.065))
    # A heel is continuous across the body and has a lower boundary near the floor.
    contrasts = np.median(abs(np.diff(gray[:, 40:120], axis=0)), axis=1)
    start = int(0.925 * n)
    idx = start + int(np.argmax(contrasts[start : int(0.985 * n)]))
    heel = (idx + 1) / n if contrasts[idx] > 16 else 0.96
    source = "edges" if body.sum() > 0.18 * n else "prior"
    if "interior" in maps:
        ratio = (sample(maps["interior"]) > 0.5).mean(1)
        valid = (ratio > 0.76) & (ratio < 0.98) & (w > 0.75 * w.max())
        if valid.sum() > 0.3 * n:
            est = np.median(((1 - ratio) * w)[valid]) / (2 * w.max())
            wall = float(0.6 * wall + 0.4 * np.clip(est, 0.015, 0.065))
            source = "edges_and_mask"
            bottom = (np.flatnonzero(ratio > 0.5)[-1] + 1) / n
            if 0.9 < bottom < 0.99:
                heel = 0.7 * heel + 0.3 * bottom
    return {"wall_fraction": wall, "heel": float(heel), "wall_source": source}


def view_quality(front, side) -> float:
    """Compare normalized shoulder/neck landmarks, allowing different body widths."""

    def landmarks(w):
        body = np.median(w[len(w) // 2 : len(w) * 4 // 5])
        ratios = np.interp(
            np.linspace(0.05, 0.88, 64), np.arange(len(w)) / len(w), w / body
        )
        return np.argmax(ratios > 0.8) / 64, ratios

    a, u = landmarks(front)
    b, v = landmarks(side)
    if abs(a - b) > 0.13 or np.mean(abs(u - v)) > 0.27:
        return 0.0
    return float(np.clip(1 - 3 * abs(a - b) - np.mean(abs(u - v)), 0, 1))
