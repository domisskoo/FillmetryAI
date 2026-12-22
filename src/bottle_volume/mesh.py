"""Diagnostic loft, preserving each estimated slice area."""

import numpy as np

from .geometry import Profile


def obj(p: Profile, count: int = 48) -> str:
    rings = []
    theta = np.arange(count) * 2 * np.pi / count
    for i, (w, d, k) in enumerate(zip(p.width, p.depth, p.factor)):
        if w * d == 0:
            continue
        # Radial blend between ellipse and bounding rectangle.
        v = np.stack([np.cos(theta), np.sin(theta)], 1)
        box = v / np.max(abs(v), axis=1, keepdims=True)

        def area(a):
            return (
                abs(
                    np.dot(a[:, 0], np.roll(a[:, 1], 1))
                    - np.dot(a[:, 1], np.roll(a[:, 0], 1))
                )
                / 2
            )

        lo, hi = 0.0, 1.0
        for _ in range(12):
            t = (lo + hi) / 2
            xy = (v * (1 - t) + box * t) * [w / 2, d / 2]
            if area(xy) < w * d * k:
                lo = t
            else:
                hi = t
        rings.append(
            (
                xy * np.sqrt(w * d * k / area(xy)),
                (i + 0.5) * (p.height_mm or 1) / len(p.width),
            )
        )
    lines = [f"v {x} {y} {-z}" for xy, z in rings for x, y in xy]
    for i in range(len(rings) - 1):
        for j in range(count):
            a = i * count + j + 1
            b = i * count + (j + 1) % count + 1
            lines.append(f"f {a} {a + count} {b + count} {b}")
    for ids in [
        range(1, count + 1),
        range(len(rings) * count, (len(rings) - 1) * count, -1),
    ]:
        lines.append("f " + " ".join(map(str, ids)))
    return "\n".join(lines) + "\n"
