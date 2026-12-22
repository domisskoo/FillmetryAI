"""Bottle localization with an optional learned semantic replacement."""

import cv2 as cv
import numpy as np

from . import models


class Refusal(Exception):
    pass


def segment(rgb: np.ndarray, accurate: bool, path=None) -> tuple:
    h, w = rgb.shape[:2]
    maps = {}
    if path:
        maps = models.semantic(rgb, path, accurate)
        m = maps["bottle"] > 0.5
        score = float(maps["bottle"][m].mean()) if m.any() else 0
    else:
        boxes = models.detect(rgb)
        if accurate:
            flip = [
                ([w - x - a, y, a, b], s)
                for (x, y, a, b), s in models.detect(rgb[:, ::-1])
            ]
            if len(flip) > 1 or len(boxes) > 1:
                raise Refusal("multiple_bottles")
            if not boxes or (flip and flip[0][1] > boxes[0][1]):
                boxes = flip
        if len(boxes) > 1:
            raise Refusal("multiple_bottles")
        if not boxes:
            raise Refusal("bottle_not_detected")
        (x, y, a, b), score = boxes[0]
        if x + a <= 0 or y + b <= 0 or x >= w or y >= h:
            raise Refusal("box_outside_frame")
        # GrabCut within a padded ROI, retain enclosed transparent regions.
        x0, y0 = max(0, x - a // 4), max(0, y - b // 10)
        crop = rgb[y0 : y + b + b // 10, x0 : x + a + a // 4]
        H, W = crop.shape[:2]
        rect = (max(1, x - x0), max(1, y - y0), min(W - 2, a), min(H - 2, b))
        labels = np.zeros((H, W), np.uint8)
        if min(rect[2:]) < 5:
            raise Refusal("tiny_roi")
        cv.grabCut(
            crop, labels, rect, None, None, 3 if accurate else 1, cv.GC_INIT_WITH_RECT
        )
        m = np.zeros((h, w), np.uint8)
        m[y0 : y0 + H, x0 : x0 + W] = cv.morphologyEx(
            labels % 2, cv.MORPH_CLOSE, np.ones((7, 5), np.uint8)
        )
    contours = cv.findContours(
        m.astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )[0]
    contours = sorted(contours, key=cv.contourArea, reverse=True)
    if not contours or cv.contourArea(contours[0]) < 0.008 * h * w:
        raise Refusal("weak_contour")
    if len(contours) > 1 and cv.contourArea(contours[1]) > 0.35 * cv.contourArea(
        contours[0]
    ):
        raise Refusal("ambiguous_contours")
    x, y, a, b = cv.boundingRect(contours[0])
    if min(x, y, w - x - a, h - y - b) <= 1:
        raise Refusal("cropped")
    if b < 90 or a < 20 or b < a:
        raise Refusal("unsuitable_pose")
    mask = cv.drawContours(np.zeros((h, w), np.uint8), contours, 0, 1, -1).astype(bool)
    return mask, score, maps
