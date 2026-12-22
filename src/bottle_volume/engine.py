"""Public stateless measurement interface. No photos retained."""

import os
import subprocess
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from . import diagnostics, liquid, models, ocr, uncertainty
from . import preprocessing as prep
from .geometry import Capacity, Level, Profile, Shape, build, silhouette
from .segmentation import Refusal, segment


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    nominal_capacity_ml: Capacity | None = None
    level: Level | None = None
    mode: Literal["FAST", "ACCURATE", "AUTO"] = "AUTO"
    height_mm: float | None = Field(default=None, ge=20, le=5000)
    marker_mm: float | None = Field(default=None, gt=0, le=1000)
    shape: Shape | None = None
    full: float = Field(default=0.09, ge=0, le=0.5)
    diagnostics: bool = False
    ocr: bool = True
    intrinsics: tuple[float, float, float, float] | None = None
    distortion: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)


class Interval(BaseModel):
    lower: float
    upper: float
    calibrated: Literal[False] = False


class Result(BaseModel):
    status: Literal["success", "manual_review_required", "measurement_impossible"] = (
        "measurement_impossible"
    )
    confidence_level: Literal["high", "medium", "low"] = "low"
    estimated_remaining_ml: float | None = None
    estimated_fill_percentage: float | None = None
    nominal_capacity_ml: float | None = None
    capacity_source: str = "unknown"
    capacity_candidates: list[int] = []
    volume_interval_ml: Interval | None = None
    level: Level | None = None
    liquid_surface_visible: bool = False
    manual_review_required: bool = True
    second_image_recommended: bool = False
    bottle_shape: Shape | None = None
    model_version: str = "0.1.0+nano.4b82da99"
    warnings: list[str] = []
    profile: Profile | None = None
    metrics: dict = {}
    diagnostics: dict = {}


def recalculate(
    profile: Profile,
    level: Level,
    nominal_capacity_ml: Capacity | None = None,
    *,
    accurate: bool = True,
) -> Result:
    """Reintegrate a previously returned profile. Level zero is the bottle top."""
    opts = Options(level=level, nominal_capacity_ml=nominal_capacity_ml)
    if opts.level is None:
        raise ValueError("level_required")
    pct, ml = profile.values(level, nominal_capacity_ml)
    bounds = uncertainty.interval(
        profile, level, nominal_capacity_ml, 256 if accurate else 48
    )
    risky = profile.risk > 0.58
    return Result(
        status="manual_review_required" if risky else "success",
        manual_review_required=risky,
        confidence_level="low" if risky else "medium",
        profile=profile,
        bottle_shape=profile.shape,
        level=level,
        nominal_capacity_ml=nominal_capacity_ml,
        capacity_source="user_input"
        if nominal_capacity_ml
        else ("physical_scale" if profile.height_mm else "unknown"),
        estimated_fill_percentage=round(pct * 100, 1),
        estimated_remaining_ml=round(ml, 1) if ml is not None else None,
        volume_interval_ml=Interval(lower=bounds[0], upper=bounds[1])
        if bounds
        else None,
        warnings=["relative_only"] if ml is None else [],
        second_image_recommended=not profile.paired and risky,
    )


class Engine:
    def __init__(self, segmenter=None):
        self.segmenter = segmenter or segment
        self.path = Path(os.environ["SEG_MODEL"]) if os.getenv("SEG_MODEL") else None
        self.version = "0.1.0+" + (
            self.path.resolve().stem if self.path else "nano.4b82da99"
        )

    def analyze(self, photo: bytes, second: bytes | None = None, **kwargs) -> Result:
        opt = Options(**kwargs)
        original = prep.decode(photo)
        side = prep.decode(second) if second is not None else None
        if opt.intrinsics:
            original = prep.undistort(original, opt.intrinsics, opt.distortion)
            if side is not None:
                side = prep.undistort(side, opt.intrinsics, opt.distortion)
        for accurate in (
            [False, True] if opt.mode == "AUTO" else [opt.mode == "ACCURATE"]
        ):
            try:
                result = self._pass(original, side, opt, accurate)
            except Refusal as e:
                result = Result(warnings=[str(e)], second_image_recommended=True)
            result.model_version = self.version
            if result.status == "success":
                break
        return result

    def _pass(self, original, side, opt, accurate):
        rgb = prep.resize(original, accurate)
        mask, score, maps = self.segmenter(rgb, accurate, self.path)
        t, c, w = silhouette(mask)
        n = len(c)
        metrics, warnings = prep.quality(rgb, mask)
        tilt = float(np.degrees(np.arctan(np.polyfit(np.arange(n), c, 1)[0])))
        taper = float(
            abs(
                np.polyfit(
                    np.linspace(0, 1, len(w[n // 2 : -n // 10])),
                    w[n // 2 : -n // 10],
                    1,
                )[0]
            )
            / w.max()
        )
        if abs(tilt) > 10 or taper > 0.55:
            raise Refusal("unsuitable_perspective")
        if abs(tilt) > 4 or taper > 0.18:
            warnings.append("perspective")
        side_width = None
        if side is not None:
            try:
                m, _, _ = self.segmenter(
                    prep.resize(side, accurate), accurate, self.path
                )
                _, sc, sw = silhouette(m)
                if abs(np.polyfit(np.arange(len(sc)), sc, 1)[0]) > 0.15:
                    raise Refusal()
                side_width = sw
            except Refusal:
                warnings.append("second_view_rejected")
        height = opt.height_mm
        if not height and opt.marker_mm:
            height = prep.marker_height(rgb, n, opt.marker_mm)
        y, label, evidence, error = liquid.locate(rgb, t, c, w, maps, accurate)
        manual = opt.level is not None
        if manual:
            y = opt.level
        if not manual and ("dark" in warnings or "overexposed" in warnings):
            y, error = None, "poor_visibility"
        risk = min(
            1.0,
            0.32 * (1 - score)
            + 0.12 * len(warnings)
            + (0.2 if side_width is None else 0.04)
            + (0.18 if opt.shape in ("irregular", "flat_flask") else 0)
            + (0 if manual else evidence.get("disagreement", 0.4)),
        )
        if height and not 20 <= height <= 5000:
            raise Refusal("invalid_physical_scale")
        profile = build(w, side_width, height, opt.shape, opt.full, risk)
        if profile.shape == "irregular":
            profile.risk = min(1, profile.risk + 0.18)
        if not opt.shape:
            warnings.append("cross_section_assumed")
        capacity = opt.nominal_capacity_ml
        candidates = []
        if not capacity and opt.ocr:
            xs = np.where(mask)[1]
            try:
                candidates = ocr.read(rgb[t : t + n, xs.min() : xs.max() + 1])
            except (OSError, subprocess.SubprocessError):
                warnings.append("ocr_unavailable")
            if len(candidates) == 1:
                capacity = candidates[0]
            if candidates:
                warnings.append("confirm_ocr")
        if y is None:
            result = Result(
                status="manual_review_required"
                if error
                not in ("surface_not_visible", "possibly_opaque", "poor_visibility")
                else "measurement_impossible",
                profile=profile,
                bottle_shape=profile.shape,
                nominal_capacity_ml=capacity,
                second_image_recommended=True,
                warnings=[error],
            )
        else:
            result = recalculate(profile, y, capacity, accurate=accurate)
            result.liquid_surface_visible = not manual
            if candidates:
                result.status = "manual_review_required"
                result.manual_review_required = True
        if capacity:
            result.capacity_source = "user_input" if opt.nominal_capacity_ml else "ocr"
        result.capacity_candidates = candidates
        result.warnings += warnings
        result.metrics = dict(
            **metrics,
            tilt_deg=tilt,
            taper=taper,
            detector_score=score,
            level_evidence=evidence,
            top=t,
            height=n,
            scale_xy=[rgb.shape[i] / original.shape[i] for i in (1, 0)],
            mode="ACCURATE" if accurate else "FAST",
            region_scores={
                k: float(v[v > 0.5].mean()) for k, v in maps.items() if (v > 0.5).any()
            },
        )
        if opt.intrinsics:
            result.metrics.update(intrinsics=opt.intrinsics, distortion=opt.distortion)
        if opt.diagnostics:
            result.diagnostics = diagnostics.render(
                rgb, mask, maps, label, t, c, profile, result
            )
            if accurate and os.getenv("DEPTH_MODEL"):
                depth = models.relative_depth(rgb, Path(os.environ["DEPTH_MODEL"]))
                result.diagnostics["relative_depth"] = diagnostics.encode(
                    ((depth - depth.min()) / max(np.ptp(depth), 1e-8) * 255).astype(
                        "uint8"
                    )
                )
        return result
