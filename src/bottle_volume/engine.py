"""Public stateless measurement interface. No photos retained."""

import json
import os
import subprocess
from pathlib import Path
from typing import Literal

import cv2 as cv
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from . import diagnostics, liquid, models, ocr, uncertainty
from . import preprocessing as prep
from .geometry import (
    Capacity,
    Level,
    Profile,
    Shape,
    build,
    inner_evidence,
    silhouette,
    view_quality,
)
from .segmentation import Refusal, segment


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    nominal_capacity_ml: Capacity | None = None
    level: Level | None = None
    mode: Literal["FAST", "ACCURATE", "AUTO"] = "AUTO"
    height_mm: float | None = Field(default=None, ge=20, le=5000)
    marker_mm: float | None = Field(default=None, gt=0, le=1000)
    shape: Shape | None = None
    full: float | None = Field(default=None, ge=0, le=0.5)
    min_reliability: Level = 0.42
    diagnostics: bool = False
    ocr: bool = True
    intrinsics: tuple[float, float, float, float] | None = None
    distortion: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)


class Interval(BaseModel):
    lower: float
    upper: float
    calibrated: Literal[False] = False


class Result(BaseModel):
    status: Literal[
        "success",
        "relative_success",
        "second_image_required",
        "manual_review_required",
        "measurement_impossible",
    ] = "measurement_impossible"
    provenance: Literal["analysis", "manual", "verified_profile", "client_profile"] = (
        "analysis"
    )
    profile_signature: str | None = None
    reliability: Level = 0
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
    model_version: str = "unverified"
    warnings: list[str] = []
    profile: Profile | None = None
    metrics: dict = {}
    diagnostics: dict = {}
    _render_inputs: tuple | None = PrivateAttr(default=None)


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
        status="manual_review_required"
        if risky
        else ("relative_success" if ml is None else "success"),
        provenance="manual",
        reliability=1 - profile.risk,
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
        self.path = (
            Path(os.environ["SEG_MODEL"]).resolve() if os.getenv("SEG_MODEL") else None
        )
        self.digest = os.getenv("SEG_SHA256", "") if self.path else models.SHA
        self.version = "0.2.0+" + (
            (self.path.stem[:64] if self.path else "nano") + "." + self.digest[:12]
        )

    def ready(self):
        if self.path:
            if os.getenv("ENV") == "production":
                root = Path(os.getenv("REGISTRY_ROOT", "/registry")).resolve()
                if (
                    not self.path.is_relative_to(root)
                    or self.path.name != self.digest + ".onnx"
                ):
                    raise models.ModelError("unregistered model")
                try:
                    record = json.loads(self.path.with_suffix(".json").read_text())
                    if record["sha256"] != self.digest or not record["holdout"]:
                        raise models.ModelError("missing approval")
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    raise models.ModelError("invalid registry record") from exc
            return models.validate_seg(self.path, self.digest)
        return models.session(models.ROOT / "nano.onnx")

    def analyze(
        self,
        photo: bytes,
        second: bytes | None = None,
        *,
        require_review: bool = False,
        **kwargs,
    ) -> Result:
        opt = Options(**kwargs)
        original = prep.decode(photo)
        side = prep.decode(second) if second is not None else None
        if opt.intrinsics:
            original = prep.undistort(original, opt.intrinsics, opt.distortion)
            if side is not None:
                side = prep.undistort(side, opt.intrinsics, opt.distortion)
        if self.path:
            self.ready()
        candidates = []
        for accurate in (
            [False, True] if opt.mode == "AUTO" else [opt.mode == "ACCURATE"]
        ):
            try:
                result = self._pass(original, side, opt, accurate)
            except Refusal as e:
                reason = str(e)
                result = Result(
                    status="second_image_required"
                    if reason
                    in (
                        "cropped",
                        "unsuitable_pose",
                        "unsuitable_perspective",
                        "tiny_roi",
                    )
                    else "measurement_impossible",
                    warnings=[reason],
                    second_image_recommended=True,
                )
            except cv.error:
                result = Result(
                    warnings=["vision_failure"], second_image_recommended=True
                )
            except models.ModelError:
                if not candidates or candidates[0].level is None:
                    raise
                result = Result(warnings=["model_failure"])
            result.model_version = self.version
            candidates.append(result)
            if (
                result.status in ("success", "relative_success")
                and not result.manual_review_required
            ):
                break
        best = select(candidates)
        if require_review and best.status in ("success", "relative_success"):
            best.status = "manual_review_required"
            best.manual_review_required = True
            best.warnings.append("deployment_review_policy")
        if best._render_inputs is not None:
            best.diagnostics.update(
                diagnostics.render(*best._render_inputs, best.profile, best)
            )
            best._render_inputs = None
        return best

    def _pass(self, original, side, opt, accurate):
        rgb = prep.resize(original, accurate)
        model = (self.path, self.digest) if self.path else None
        mask, score, maps = self.segmenter(rgb, accurate, model)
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
        ood = bool(n / w.max() > 7 or n / w.max() < 1.25 or np.std(c) / n > 0.05)
        if ood:
            warnings.append("unusual_silhouette")
        side_width = None
        quality = 0.0
        if side is not None:
            try:
                m, _, _ = self.segmenter(prep.resize(side, accurate), accurate, model)
                _, sc, sw = silhouette(m)
                if abs(np.polyfit(np.arange(len(sc)), sc, 1)[0]) > 0.15:
                    raise Refusal()
                quality = view_quality(w, sw)
                if quality < 0.55 or np.array_equal(original, side):
                    raise Refusal()
                side_width = sw
            except Refusal:
                quality = 0.0
                warnings.append("second_view_rejected")
        height = opt.height_mm
        if not height and opt.marker_mm:
            height = prep.marker_height(rgb, n, opt.marker_mm)
        y, label, evidence, error = liquid.locate(rgb, t, c, w, maps, accurate)
        manual = opt.level is not None
        if manual:
            y = opt.level
        if not manual and score == 0 and not evidence.get("meniscus"):
            y, error = None, "unconfirmed_object"
        if not manual and ("dark" in warnings or "overexposed" in warnings):
            y, error = None, "poor_visibility"
        risk = min(
            1.0,
            0.22 * (1 - score)
            + 0.10 * (1 - evidence.get("support", 0))
            + 0.12 * len(warnings)
            + 0.2
            - 0.16 * quality
            + (0.18 if opt.shape in ("irregular", "flat_flask") else 0)
            + (0 if manual else evidence.get("disagreement", 0.4)),
        )
        if height and not 20 <= height <= 5000:
            raise Refusal("invalid_physical_scale")
        inner = inner_evidence(rgb, t, c, w, maps)
        profile = build(
            w,
            side_width,
            height,
            opt.shape,
            opt.full,
            risk,
            **inner,
            view_quality=quality,
        )
        profile.origin = self.version
        profile.perspective = min(1.0, abs(tilt) / 10 + taper)
        profile.sigma_level = (
            0.005
            if manual
            else min(
                0.1,
                evidence.get("sigma", 0.02) + 0.025 * evidence.get("disagreement", 0),
            )
        )
        if not manual and y is not None and y >= profile.heel:
            y, error = None, "below_floor"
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
                profile.capacity_sigma = 0.12
            if candidates:
                warnings.append("confirm_ocr")
        profile.assumptions = warnings.copy()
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
            result.provenance = "manual" if manual else "analysis"
            if (
                candidates
                or ood
                or result.reliability < opt.min_reliability
                or "blur" in warnings
                or "second_view_rejected" in warnings
            ):
                if result.reliability < opt.min_reliability:
                    warnings.append("low_reliability")
                result.status = "manual_review_required"
                result.manual_review_required = True
        if capacity:
            result.capacity_source = "user_input" if opt.nominal_capacity_ml else "ocr"
        result.capacity_candidates = candidates
        result.warnings += warnings
        result.metrics = dict(
            **metrics,
            inner=inner,
            ood=ood,
            view_quality=quality,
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
            # Render only the selected pass, including any final review decision.
            result._render_inputs = (rgb, mask, maps, label, t, c)
            if accurate and os.getenv("DEPTH_MODEL"):
                try:
                    depth = models.relative_depth(rgb, Path(os.environ["DEPTH_MODEL"]))
                except models.ModelError:
                    result.warnings.append("depth_unavailable")
                    return result
                result.diagnostics["relative_depth"] = diagnostics.encode(
                    ((depth - depth.min()) / max(np.ptp(depth), 1e-8) * 255).astype(
                        "uint8"
                    )
                )
        return result


def select(candidates: list[Result]) -> Result:
    """Rank useful candidates before refusals. Disagreement always blocks acceptance."""

    def cost(r):
        bounds = r.volume_interval_ml
        spread = (
            (bounds.upper - bounds.lower)
            / max(1, r.nominal_capacity_ml or bounds.upper)
            if bounds
            else 0
        )
        evidence = r.metrics.get("level_evidence", {})
        return (
            r.level is None,
            r.profile is None,
            spread
            + evidence.get("disagreement", 0)
            + 0.2 * (1 - evidence.get("support", 0))
            + 0.2 * (1 - r.reliability),
        )

    best = min(candidates, key=cost)
    best.metrics["passes"] = [
        {
            "mode": r.metrics.get("mode"),
            "level": r.level,
            "status": r.status,
            "warnings": r.warnings.copy(),
        }
        for r in candidates
    ]
    for r in candidates:
        if r is best or r.level is None or best.level is None:
            continue
        if (
            abs(r.level - best.level) > 0.04
            or abs(r.estimated_fill_percentage - best.estimated_fill_percentage) > 5
        ):
            best.manual_review_required = True
            best.status = "manual_review_required"
            best.confidence_level = "low"
            best.warnings.append("pass_disagreement")
            if r.volume_interval_ml and best.volume_interval_ml:
                best.volume_interval_ml.lower = min(
                    best.volume_interval_ml.lower, r.volume_interval_ml.lower
                )
                best.volume_interval_ml.upper = max(
                    best.volume_interval_ml.upper, r.volume_interval_ml.upper
                )
    return best
