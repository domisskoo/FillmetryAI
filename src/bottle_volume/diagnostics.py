from base64 import b64encode

import cv2 as cv
import numpy as np

from .geometry import Profile


def encode(im: np.ndarray) -> str:
    return b64encode(cv.imencode(".png", im)[1]).decode()


def render(rgb, mask, maps, label, t, c, p: Profile, result) -> dict:
    out = rgb.copy()
    n = len(c)
    yy, xx = np.indices(mask.shape)
    row = np.clip(yy - t, 0, n - 1)
    width = (
        np.interp(np.arange(n) / n, np.arange(len(p.width)) / len(p.width), p.width)
        * n
        / (p.height_mm or 1)
    )
    inner = (abs(xx - c[row]) < width[row] / 2) & mask
    occ = mask & label[row]
    layers = {
        "bottle": mask,
        "estimated_interior": inner,
        "suspected_occlusion": occ,
        **{"model_" + k: v > 0.5 for k, v in maps.items()},
    }
    if result.level is not None:
        line = t + round(n * result.level)
        liquid = inner & (yy >= line)
        layers["estimated_liquid"] = liquid
        out[liquid] = out[liquid] * 0.6 + [0, 70, 95]
        cv.line(out, (0, line), (out.shape[1], line), (255, 50, 0), 2)
    out[occ] = [230, 130, 0]
    for region, color in [(mask, (30, 220, 90)), (inner, (80, 120, 255))]:
        contours = cv.findContours(
            region.astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )[0]
        cv.drawContours(out, contours, -1, color, 2)
    out[inner & (row % max(1, n // 24) == 0)] = [160, 220, 255]
    # Keep the original pixel origin so mask and manual coordinates align.
    x = out.shape[1]
    out = cv.copyMakeBorder(
        out, 0, max(0, 525 - len(out)), 0, 310, cv.BORDER_CONSTANT, value=(19, 32, 45)
    )

    def caption(text, y, size=0.47, color=(192, 211, 228)):
        cv.putText(
            out, text, (x + 22, y), cv.FONT_HERSHEY_SIMPLEX, size, color, 1, cv.LINE_AA
        )

    caption("FILLMETRY   /   VOLUME", 34, 0.52, (92, 221, 193))
    ml = result.estimated_remaining_ml
    percent = result.estimated_fill_percentage
    caption(
        f"{ml:g} ml" if ml is not None else "No ml estimate", 84, 0.9, (255, 255, 255)
    )
    if percent is not None:
        caption(f"{percent:g}%   /   {p.shape.replace('_', ' ')}", 111)
    interval = result.volume_interval_ml
    if interval:
        caption(f"{interval.lower:g} - {interval.upper:g} ml", 141, 0.55)
        caption("Uncalibrated range", 162, 0.41)
    caption("IMAGE KEY", 207, 0.43, (92, 221, 193))
    for j, (color, title) in enumerate(
        [
            ((30, 220, 90), "Bottle outline"),
            ((80, 120, 255), "Estimated interior"),
            ((160, 220, 255), "Integration layers"),
            (
                (255, 50, 0),
                "Detected surface"
                if result.liquid_surface_visible
                else "Manual level"
                if result.level is not None
                else "Surface unavailable",
            ),
            ((230, 130, 0), "Possible occlusion"),
        ]
    ):
        y = 234 + 24 * j
        cv.line(out, (x + 22, y - 5), (x + 40, y - 5), color, 3)
        cv.putText(
            out,
            title,
            (x + 54, y),
            cv.FONT_HERSHEY_SIMPLEX,
            0.45,
            (216, 226, 235),
            1,
            cv.LINE_AA,
        )
    caption(
        result.status.replace("_", " ").upper(),
        374,
        0.48,
        (92, 221, 193) if not result.manual_review_required else (255, 190, 110),
    )
    for j, warning in enumerate(result.warnings):
        caption(warning.replace("_", " "), 403 + j * 19, 0.42)
    return {
        "annotated": encode(out[:, :, ::-1]),
        "masks": {k: encode(v.astype("uint8") * 255) for k, v in layers.items()},
        "curve": p.curve().tolist(),
        "contour": cv.findContours(
            mask.astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )[0][0][:, 0].tolist(),
    }
