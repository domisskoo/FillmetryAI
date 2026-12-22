"""Fuse photometric and semantic evidence in a rectified interior strip."""

import cv2 as cv
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import find_peaks


def locate(
    rgb: np.ndarray, t: int, c: np.ndarray, w: np.ndarray, maps: dict, accurate: bool
) -> tuple:
    n = len(c)
    x = (c[:, None] + w[:, None] * np.linspace(-0.32, 0.32, 96)).astype("f")
    y = np.broadcast_to(np.arange(t, t + n, dtype="f")[:, None], x.shape)

    def strip(im):
        return cv.remap(im, x, y, cv.INTER_LINEAR)

    roi = strip(rgb)
    gray = cv.cvtColor(roi, cv.COLOR_RGB2GRAY)
    enhanced = cv.createCLAHE(1.6, (4, 8)).apply(gray)
    edges = cv.Canny(enhanced, 45, 115)
    k = max(3, n // 65)

    def change(a):
        v = uniform_filter1d(a.astype(float), k, axis=0)
        return np.abs(np.roll(v, k, 0) - np.roll(v, -k, 0))

    color = change(np.median(roi, axis=1)).mean(1)
    texture = gray.std(1)
    transmission = change(cv.cvtColor(roi, cv.COLOR_RGB2HSV)[:, :, 1].mean(1))
    grad = np.abs(cv.Sobel(enhanced, cv.CV_32F, 0, 1))

    def spread(v):
        return maximum_filter1d(v, 5)

    signals = {
        "color": np.clip(color / 38, 0, 1),
        "gradient": spread((grad > 40).mean(1)),
        "edge": spread((edges > 0).mean(1)),
        "texture": np.clip(change(texture) / 25, 0, 1),
        "chroma": np.clip(transmission / 40, 0, 1),
    }
    score = sum(
        signals[key] * weight
        for key, weight in zip(signals, [0.34, 0.27, 0.25, 0.06, 0.08])
    )
    label = (
        uniform_filter1d((np.abs(cv.Sobel(gray, cv.CV_32F, 1, 0)) > 60).mean(1), 2 * k)
        > 0.21
    )
    for key in ("label", "occluded"):
        if key in maps:
            label |= (strip(maps[key]) > 0.5).mean(1) > 0.25
    label = spread(label.astype("uint8")).astype(bool)
    if accurate:
        votes = np.zeros(n)
        lines = cv.HoughLinesP(
            edges, 1, np.pi / 180, 20, minLineLength=34, maxLineGap=8
        )
        for a, b, d, e in () if lines is None else lines[:, 0]:
            if abs(b - e) <= 5:
                votes[(b + e) // 2] = 1
        signals["line"] = spread(votes)
        score += 0.1 * signals["line"]
    if "liquid" in maps:
        fill = (strip(maps["liquid"]) > 0.5).mean(1)
        signals["mask"] = np.maximum(0, np.roll(fill, -k) - np.roll(fill, k))
        score += 0.28 * signals["mask"]
    if "surface" in maps:
        signals["surface"] = strip(maps["surface"]).mean(1)
        score += 0.22 * signals["surface"]
    score[: int(0.115 * n)] = 0
    score[int(0.89 * n) :] = 0
    peaks = find_peaks(score, distance=max(6, n // 20), height=0.28)[0]
    ranked = sorted(peaks, key=lambda i: -score[i])
    report = {
        "candidates": [[float(i / n), float(score[i])] for i in ranked[:5]],
        "methods": {
            key: float(np.argmax(v * (score > 0)) / n)
            for key, v in signals.items()
            if np.any(v * (score > 0))
        },
    }
    if not ranked or score[ranked[0]] < 0.48:
        return None, label, report, "surface_not_visible"
    i = ranked[0]
    if label[max(i - k, 0) : i + k].any():
        return None, label, report, "occluded"
    if len(ranked) > 1 and score[ranked[1]] > 0.76 * score[i]:
        return None, label, report, "conflicting_edges"
    if color[i] < 8 and signals.get("mask", np.zeros(n))[i] < 0.4:
        return None, label, report, "weak_interface"
    # Robust line support with RANSAC and optional quadratic meniscus fit.
    ys, xs = np.where(edges > 0)
    near = np.abs(ys - i) <= max(4, k)
    xs, ys = xs[near], ys[near]
    if len(xs) < 20:
        return None, label, report, "weak_edges"
    rng = np.random.default_rng(42)
    best = np.zeros(len(xs), bool)
    for a, b in rng.integers(len(xs), size=(64, 2)):
        if abs(xs[a] - xs[b]) < 24:
            continue
        slope = (ys[a] - ys[b]) / (xs[a] - xs[b])
        support = np.abs(ys - ys[a] - slope * (xs - xs[a])) < 2.5
        if abs(slope) < 0.12 and support.sum() > best.sum():
            best = support
    if len(np.unique(xs[best])) < 32:
        return None, label, report, "weak_consensus"
    fit = np.polyfit(xs[best] - 48, ys[best], 2 if accurate else 1)
    report["fit"] = fit.tolist()
    level = float(fit[-1] / n)
    report["disagreement"] = float(
        np.mean([abs(v - level) for v in report["methods"].values()])
    )
    if (
        "mask" in signals
        and signals["mask"].max() > 0.5
        and abs(report["methods"].get("mask", level) - level) > 0.08
    ):
        return None, label, report, "mask_conflict"
    if np.median(gray) < 28:
        return None, label, report, "possibly_opaque"
    return level, label, report, None
