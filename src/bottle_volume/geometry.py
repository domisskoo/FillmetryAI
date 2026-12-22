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
    if dh <= 0 or np.any(area < 0) or not np.isfinite(area).all():
        raise ValueError("invalid layers")
    return np.r_[np.cumsum(area[::-1])[::-1] * dh, 0]


class Profile(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    width: Vector
    depth: Vector
    factor: Annotated[list[Annotated[float, Field(gt=0, le=1)]], Field(max_length=5000)]
    wall: Vector
    shape: Shape
    height_mm: float | None = Field(default=None, gt=0, le=5000)
    full: float = Field(default=0.09, ge=0, le=0.5)
    paired: bool = False
    risk: Level = 0.5

    @model_validator(mode="after")
    def validate_layers(self):
        if (
            len({len(v) for v in [self.width, self.depth, self.factor, self.wall]}) != 1
            or self.curve()[int(self.full * len(self.width))] <= 0
        ):
            raise ValueError("invalid profile")
        return self

    def curve(self) -> np.ndarray:
        return cumulative(
            np.array(self.width) * self.depth * self.factor,
            (self.height_mm or 1) / len(self.width),
        )

    def values(self, y: float, capacity: float | None) -> tuple:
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
    full: float = 0.09,
    risk: float = 0.5,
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
    if shape is None:
        if min(ratio, 1 / ratio) < 0.46:
            shape = "flat_flask"
        elif w.max() / (height or 1) > 0.65 and w[-n // 12] < 0.85 * w.max():
            shape = "spherical"
        elif abs(slope) > 0.25:
            shape = "conical"
        elif body.std() / body.mean() > 0.08:
            shape = "irregular"
        elif abs(ratio - 1) > 0.13:
            shape = "elliptical"
        else:
            shape = "cylindrical"
    wall = 0.027 * min(w.max(), d.max()) * (1 + 0.35 * (z < 0.22) + 0.55 * (z > 0.88))
    active = (z >= 0.035) & (z < 0.96)
    wi, di = [np.maximum(0, v - 2 * wall) * active for v in (w, d)]
    # Rounded rectangle: remove four corner segments. Blend to round neck.
    corner = {"rectangular": 0, "rounded_rectangular": 0.18, "flat_flask": 0.31}.get(
        shape
    )
    factor = np.full(n, np.pi / 4)
    if corner is not None:
        rect = 1 - (4 - np.pi) * corner**2 * np.minimum(wi, di) / np.maximum(
            np.maximum(wi, di), 1e-8
        )
        factor += (rect - factor) * np.clip((z - 0.16) / 0.18, 0, 1)
    factor *= 1 - 0.32 * np.clip((z - 0.91) / 0.05, 0, 1) ** 2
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
    )
