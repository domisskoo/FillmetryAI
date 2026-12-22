"""Sensitivity envelope, without empirical coverage guarantees."""

import numpy as np

from .geometry import Profile


def interval(p: Profile, y: float, capacity: float | None, samples: int) -> list:
    estimate = p.values(y, capacity)[1]
    if estimate is None:
        return []
    rng = np.random.default_rng(42)
    n = len(p.width)
    z = (np.arange(n) + 0.5) / n
    original_w, original_d, wall = map(np.asarray, (p.width, p.depth, p.wall))
    scale = 0.25 - 0.2 * p.view_quality + 0.12 * p.risk
    results = []
    # Bound peak allocations even on 5000-row profiles.
    for start in range(0, samples, 32):
        m = min(32, samples - start)

        def noise(m=m):
            return rng.uniform(-1, 1, (m, 1))

        delta = wall * noise() * (0.75 if p.wall_source == "prior" else 0.45)
        w, d = [
            np.where(a > 0, np.maximum(a - delta, 0), 0)
            for a in (original_w, original_d)
        ]
        d *= 1 + scale * (noise() + noise() * (z - 0.5))
        area = w * d * p.factor * (1 + 0.18 * p.perspective * noise() * (z - 0.5))
        if p.shape in ("irregular", "rounded_rectangular", "flat_flask"):
            area *= 1 + 0.14 * noise() * np.clip((z - 0.2) * 4, 0, 1)
        # Displace the inner floor in either direction, including into prior glass.
        src = np.clip(
            np.arange(n)[None, :]
            + np.rint(noise() * 0.02 * n * np.clip((z - 0.8) * 8, 0, 1)).astype(int),
            0,
            n - 1,
        )
        area = np.take_along_axis(area, src, axis=1)

        def integrate(level, area=area):
            return (
                (area * np.clip((z - level) * n + 0.5, 0, 1)).sum(1)
                * (p.height_mm or 1)
                / n
            )

        level = y + rng.normal(0, p.sigma_level + 0.012 * p.risk, (m, 1))
        now = integrate(level)
        if capacity:
            full = integrate(p.full + noise() * 0.04)
            values = (
                capacity
                * np.clip(now / np.maximum(full, 1e-12), 0, 1)
                * (1 + p.capacity_sigma * noise().ravel())
            )
        else:
            values = now / 1000
        results.extend(values)
    lo, hi = np.percentile(results, [5, 95])
    return [round(min(lo, estimate), 1), round(max(hi, estimate), 1)]
