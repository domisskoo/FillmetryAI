"""Standardized ridge residual baseline selected only on validation groups."""

import argparse
import json
from pathlib import Path

import numpy as np

from .dataset import load
from .evaluate import errors


def compare(dev: Path, holdout: Path):
    rows = load(dev)
    test = load(holdout)
    for key in ["group", "bottle_id", "image_sha"]:
        if {r[key] for r in rows} & {r[key] for r in test}:
            raise ValueError("holdout leakage")

    def extract(data):
        data = [
            r
            for r in data
            if r.get("extended_features")
            and r["source"] in ("measured", "simulation")
            and r.get("actual_ml") is not None
        ]
        x = np.array([r["extended_features"] for r in data])
        cap = np.array([r["nominal_capacity_ml"] for r in data])
        truth = np.array([r["actual_ml"] for r in data])
        if not len(data):
            raise ValueError("no measurements")
        return x, cap, truth

    train, cap, truth = extract([r for r in rows if r["split"] == "train"])
    mu = train.mean(0)
    std = train.std(0).clip(0.01)

    def design(x):
        return np.c_[(x - mu) / std, np.ones(len(x))]

    z = design(train)
    # Fit absolute residuals to align the objective with ml reporting.
    resid = truth - cap * train[:, 0]

    def delta(data, w):
        x, c, y = data
        return np.clip(c * x[:, 0] + design(x) @ w, 0, c) - y

    val = extract([r for r in rows if r["split"] == "val"])
    weights = {
        a: np.linalg.solve(z.T @ z + np.eye(z.shape[1]) * a, z.T @ resid)
        for a in (1, 10, 100, 1000)
    }
    alpha = min(weights, key=lambda a: abs(delta(val, weights[a])).mean())
    hold = extract(test)
    return {
        "train": len(train),
        "val": len(val[0]),
        "alpha": alpha,
        "geometry": errors(delta(hold, weights[alpha] * 0)),
        "ridge": errors(delta(hold, weights[alpha])),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dev", type=Path)
    parser.add_argument("holdout", type=Path)
    a = parser.parse_args()
    print(json.dumps(compare(a.dev, a.holdout), indent=2))
