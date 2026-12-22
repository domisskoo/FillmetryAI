"""MobileNet transfer or bounded residual MLP. Run from repository root."""

import argparse
import hashlib
import random
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from bottle_volume.models import CLASSES, run

from .dataset import load


class Net(nn.Module):
    def __init__(self, pretrained: bool):
        super().__init__()
        self.backbone = mobilenet_v3_small(
            weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        ).features[:9]
        self.head = nn.Sequential(
            nn.Conv2d(48, 64, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear"),
            nn.Conv2d(64, len(CLASSES), 1),
            nn.Upsample(size=(256, 256), mode="bilinear"),
        )
        for name, values in [
            ("mean", [0.485, 0.456, 0.406]),
            ("std", [0.229, 0.224, 0.225]),
        ]:
            self.register_buffer(name, torch.tensor(values)[None, :, None, None])

    def forward(self, x):
        return self.head(self.backbone((x - self.mean) / self.std))


class Samples(Dataset):
    def __init__(self, rows, root, split, reg):
        self.rows = [
            r
            for r in rows
            if r["split"] == split
            and (reg or "annotation" in r)
            and (
                not reg
                or (
                    r.get("features")
                    and r.get("source") in ("simulation", "measured")
                    and r.get("actual_ml") is not None
                )
            )
        ]
        self.root, self.augment, self.reg = root, split == "train", reg
        if not self.rows:
            raise ValueError("No eligible " + split + " data")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        if self.reg:
            x = torch.tensor(r["features"], dtype=torch.float32)
            return (
                x,
                torch.tensor(
                    [r["actual_ml"] / r["nominal_capacity_ml"] - x[0]],
                    dtype=torch.float32,
                ),
                torch.ones(1),
            )
        im = cv.resize(cv.imread(str(self.root / r["image"])), (256, 256))[:, :, ::-1]
        with np.load(self.root / r["annotation"]) as f:
            m = np.stack(
                [
                    cv.resize(v, (256, 256), interpolation=cv.INTER_NEAREST)
                    for v in f["masks"]
                ]
            )
        if self.augment and random.random() < 0.5:
            im, m = im[:, ::-1], m[:, :, ::-1]
        x = torch.from_numpy(im.copy()).permute(2, 0, 1).float() / 255
        if self.augment:
            x = (x * random.uniform(0.75, 1.25)).clamp(0, 1)
        valid = torch.tensor([k in r["classes"] for k in CLASSES])[:, None, None]
        return x, torch.from_numpy(m.copy()).float(), valid


def train(a):
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    rows = load(a.manifest)
    digest = hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=amp)
    reg = a.regression
    loaders = [
        DataLoader(
            Samples(rows, a.manifest.parent, s, reg),
            batch_size=a.batch,
            shuffle=s == "train",
        )
        for s in ("train", "val")
    ]
    net = (
        nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 1), nn.Tanh())
        if reg
        else Net(not (a.resume or a.scratch))
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    a.out.mkdir(parents=True, exist_ok=True)
    start, best, stale = 0, float("inf"), 0
    if a.resume:
        state = torch.load(a.out / "last.pt", map_location="cpu", weights_only=True)
        if state["dataset"] != digest:
            raise ValueError("manifest changed")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        scaler.load_state_dict(state["scaler"])
        start, best, stale = state["epoch"] + 1, state["best"], state["stale"]
        torch.set_rng_state(state["rng"])
        random.setstate(state["python_rng"])
    for epoch in range(start, a.epochs):
        for training, loader in zip((True, False), loaders):
            net.train(training)
            if not reg:
                net.backbone.requires_grad_(epoch >= a.freeze)
                if epoch < a.freeze:
                    net.backbone.eval()
            total = 0.0
            for x, y, valid in loader:
                x, y, valid = [v.to(device) for v in (x, y, valid)]
                opt.zero_grad(set_to_none=True)
                with (
                    torch.set_grad_enabled(training),
                    torch.autocast(device, enabled=amp),
                ):
                    pred = net(x)
                    loss = (
                        nn.functional.smooth_l1_loss(pred, y)
                        if reg
                        else (
                            nn.functional.binary_cross_entropy_with_logits(
                                pred, y, reduction="none"
                            )
                            * valid
                        ).sum()
                        / valid.expand_as(y).sum()
                    )
                if training:
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                total += loss.item() * len(x)
            value = total / len(loader.dataset)
            print(epoch, "train" if training else "val", value, flush=True)
        if not np.isfinite(value):
            raise RuntimeError("nonfinite loss")
        improved = value < best
        stale = 0 if improved else stale + 1
        best = min(best, value)
        state = {
            "model": net.state_dict(),
            "opt": opt.state_dict(),
            "epoch": epoch,
            "best": best,
            "stale": stale,
            "dataset": digest,
            "scaler": scaler.state_dict(),
            "rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            "version": a.out.name,
        }
        torch.save(state, a.out / "last.pt")
        if improved:
            torch.save(state, a.out / "best.pt")
        if stale >= a.patience:
            break
    net.load_state_dict(
        torch.load(a.out / "best.pt", map_location="cpu", weights_only=True)["model"]
    )
    net.cpu().eval()
    sample = next(iter(loaders[1]))[0][:1]
    path = a.out / (a.out.name + ".onnx")
    torch.onnx.export(
        net,
        sample,
        str(path),
        opset_version=17,
        input_names=["input"],
        output_names=["prediction"],
        dynamo=False,
    )
    ref = net(sample).detach().numpy()
    out = run(path, sample.numpy())[0]
    np.testing.assert_allclose(out, ref, atol=2e-4, rtol=1e-4)
    print("max_abs_diff", np.max(abs(out - ref)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["manifest", "out"]:
        p.add_argument(key, type=Path)
    for key, v in {
        "lr": 0.001,
        "freeze": 1,
        "epochs": 20,
        "seed": 42,
        "batch": 4,
        "patience": 5,
    }.items():
        p.add_argument("--" + key, type=type(v), default=v)
    for key in ["resume", "scratch", "regression"]:
        p.add_argument("--" + key, action="store_true")
    train(p.parse_args())
