"""Measure one model per process, including cold start. Export features separately."""

import argparse
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from bottle_volume.engine import Engine
from bottle_volume.models import run

from .dataset import load


def errors(values: list) -> dict:
    if len(values) == 0:
        return {}
    delta = np.asarray(values)
    e = np.abs(delta)
    return dict(
        n=len(e),
        mae=float(e.mean()),
        rmse=float(np.sqrt((e**2).mean())),
        bias=float(delta.mean()),
        median=float(np.median(e)),
        p90=float(np.percentile(e, 90)),
        p95=float(np.percentile(e, 95)),
        **{f"within_{i}": float((e <= i).mean()) for i in [10, 20, 30]},
    )


def summarize(records: list) -> dict:
    def column(key):
        return [r[key] for r in records if r.get(key) is not None]

    def mean(key):
        return float(np.mean(column(key))) if column(key) else None

    return dict(
        n=len(records),
        success=mean("ok"),
        manual=mean("review"),
        no_estimate=mean("missing"),
        false_accept_per_input=mean("wrong"),
        false_accept_given_accepted=sum(column("wrong")) / sum(column("ok"))
        if sum(column("ok"))
        else None,
        accepted_visible=sum(r["ok"] and bool(r["visible"]) for r in records)
        / sum(bool(r["visible"]) for r in records)
        if any(r["visible"] for r in records)
        else None,
        rejected=mean("rejected"),
        detected=mean("detected"),
        surface_mae_fraction=mean("level_error"),
        interval_coverage=mean("covered"),
        bottle_iou=mean("bottle"),
        liquid_iou=mean("liquid"),
        latency_ms_p50_p95=np.percentile(column("ms"), [50, 95]).tolist(),
        **{
            key: errors(column(key))
            for key in ["linear", "geometry", "corrected", "accepted"]
        },
    )


def evaluate(a):
    rows = load(a.manifest)
    engine = Engine()
    if a.sam:
        from .sam_teacher import CHECKSUM, Teacher

        engine = Engine(Teacher(a.sam))
        engine.digest = CHECKSUM
        engine.version = "0.2.0+SAM2-small"
    records = []
    for row in rows:
        if a.split != "all" and row["split"] != a.split:
            continue
        if (
            row.get("source") not in ("simulation", "measured")
            or row.get("actual_ml") is None
        ):
            continue
        cap = row["nominal_capacity_ml"]
        true = row["actual_ml"]
        if not (0 < cap <= 50000 and 0 <= true <= cap):
            raise ValueError("invalid measured volume")
        if row["source"] == "measured" and type(row.get("visible")) is not bool:
            raise ValueError("annotate surface visibility for measured evaluation")
        data = (a.manifest.parent / row["image"]).read_bytes()
        start = time.perf_counter()
        result = engine.analyze(
            data, nominal_capacity_ml=cap, mode=a.mode, diagnostics=a.masks
        )
        rec = dict(
            ms=1000 * (time.perf_counter() - start),
            ok=result.status == "success",
            rejected=result.status
            in ("measurement_impossible", "second_image_required"),
            review=result.status == "manual_review_required",
            missing=result.level is None,
            wrong=result.status == "success"
            and (
                abs(result.estimated_remaining_ml - true) > 20
                or row.get("visible") is False
            ),
            image_id=hashlib.sha256(data).hexdigest(),
            reason=result.warnings,
            group=row["group"],
            bottle_id=row["bottle_id"],
            detected=result.profile is not None,
            fill=int(4 * true / cap),
            **{
                k: row.get(k)
                for k in (
                    "shape",
                    "lighting",
                    "glass",
                    "transparency",
                    "visible",
                    "source",
                )
            },
        )
        records.append(rec)
        if a.masks and "annotation" in row:
            with np.load(a.manifest.parent / row["annotation"]) as f:
                for name, key, gt in zip(
                    ["bottle", "liquid"], ["bottle", "estimated_liquid"], f["masks"][:2]
                ):
                    if name not in row["classes"]:
                        continue
                    encoded = result.diagnostics.get("masks", {}).get(key)
                    pred = np.zeros_like(gt)
                    if encoded:
                        import base64

                        mask = cv.imdecode(
                            np.frombuffer(base64.b64decode(encoded), np.uint8), 0
                        )
                        pred = (
                            cv.resize(
                                mask, gt.shape[::-1], interpolation=cv.INTER_NEAREST
                            )
                            > 0
                        )
                    union = (pred | gt).sum()
                    if union:
                        rec[name] = float((pred & gt).sum() / union)
        row.pop("features", None)
        row.pop("extended_features", None)
        if result.level is None:
            continue
        y = result.level
        p = result.profile
        est = result.estimated_remaining_ml
        rec.update(
            geometry=est - true,
            linear=cap * (1 - y) - true,
            covered=result.volume_interval_ml.lower
            <= true
            <= result.volume_interval_ml.upper,
        )
        if rec["ok"]:
            rec["accepted"] = est - true
        if row.get("visible") and "level" in row:
            rec["level_error"] = abs(y - row["level"])
        row["features"] = [
            est / cap,
            y,
            p.risk,
            max(p.width) / (p.height_mm or 1),
            p.full,
            cap / 1000,
        ]
        widths = np.array(p.width)
        row["extended_features"] = row["features"] + [
            p.heel,
            float(np.median(p.wall) / widths.max()),
            p.sigma_level,
            p.perspective,
            p.view_quality,
            *np.interp(
                np.linspace(0.05, 0.95, 10),
                np.linspace(0, 1, len(widths)),
                widths / widths.max(),
            ).tolist(),
        ]
        if a.regressor:
            residual = float(run(a.regressor, np.array([row["features"]]))[0].item())
            rec["corrected"] = float(np.clip(est + cap * residual, 0, cap) - true)
    if not records:
        raise ValueError("No eligible measurements")
    if a.features:
        a.features.write_text("".join(json.dumps(r) + "\n" for r in rows))
    grouped = {
        k: {
            str(v): summarize([r for r in records if r[k] == v])
            for v in {r[k] for r in records}
        }
        for k in (
            "shape",
            "glass",
            "transparency",
            "fill",
            "lighting",
            "visible",
            "source",
        )
    }
    return {
        "version": engine.version,
        "model_sha": engine.digest,
        "samples": records,
        "machine": platform.machine(),
        "split": a.split,
        "mode": a.mode,
        "manifest_sha": hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "overall": summarize(records),
        "groups": grouped,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--split", choices=["all", "train", "test", "val"], default="test"
    )
    parser.add_argument("--mode", default="AUTO")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--masks", action="store_true")
    parser.add_argument("--sam", type=Path)
    parser.add_argument("--regressor", type=Path)
    print(json.dumps(evaluate(parser.parse_args()), indent=2))
