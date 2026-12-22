"""Sensitivity envelope, without empirical coverage guarantees."""

import numpy as np

from .geometry import Profile, cumulative


def interval(p: Profile, y: float, capacity: float | None, samples: int) -> list:
    rng = np.random.default_rng(42)
    n = len(p.width)
    grid = np.linspace(0, 1, n + 1)
    z = grid[:-1]
    results = [p.values(y, capacity)[1]]
    if results[0] is None:
        return []
    for _ in range(samples):
        delta = np.array(p.wall) * rng.uniform(-0.75, 0.75)
        w, d = [
            np.where(np.array(a) > 0, np.maximum(a - delta, 0), 0)
            for a in [p.width, p.depth]
        ]
        scale = (0.05 if p.paired else 0.25) + 0.12 * p.risk
        d *= 1 + rng.uniform(-scale, scale) + rng.uniform(-scale, scale) * (z - 0.5)
        area = w * d * p.factor
        area[z > rng.uniform(0.935, 0.985)] = 0
        curve = cumulative(area, (p.height_mm or 1) / n)
        now, full = np.interp(
            [
                y + rng.normal(0, 0.006 + 0.045 * p.risk),
                p.full + rng.uniform(-0.04, 0.04),
            ],
            grid,
            curve,
        )
        results.append(
            capacity * min(1, now / max(full, 1e-12)) if capacity else now / 1000
        )
    lo, hi = np.percentile(results, [5, 95])
    return [round(min(lo, results[0]), 1), round(max(hi, results[0]), 1)]
