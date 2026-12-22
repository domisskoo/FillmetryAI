"""MobileNet transfer or bounded residual MLP. Run from repository root."""

import argparse
import hashlib
import json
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
    def __init__(self, rows, root, split, reg, cache=None):
        self.cache = cache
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
        if not set(r["classes"]).intersection(CLASSES):
            raise ValueError("no supervised labels")
        if self.cache and self.augment:
            file = self.cache / (r["image_sha"] + ".npz")
            if file.is_file():
                with np.load(file) as teacher:
                    m = m.astype("f")
                    for label in ("bottle", "transparent", "liquid"):
                        if label not in r["classes"]:
                            continue
                        if label == "liquid" and not (
                            r.get("liquid_only") or r["source"] == "simulation"
                        ):
                            continue
                        k = CLASSES.index(label)
                        m[k] = (
                            0.8 * m[k]
                            + 0.2 * teacher["filled" if label == "liquid" else label]
                        )
        if self.augment and random.random() < 0.5:
            im, m = im[:, ::-1], m[:, :, ::-1]
        x = torch.from_numpy(im.copy()).permute(2, 0, 1).float() / 255
        if self.augment:
            x = (x * random.uniform(0.75, 1.25)).clamp(0, 1)
        valid = torch.tensor([k in r["classes"] for k in CLASSES])[:, None, None]
        return x, torch.from_numpy(m.copy()).float(), valid


def segmentation_loss(logits, y, valid, kind):
    """Class-balanced Dice and focal BCE, with extra weight on thin surfaces."""
    z = logits.float()
    bce = nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")
    keep = valid[:, :, 0, 0].float()
    if kind == "bce":
        return (bce.mean((2, 3)) * keep).sum() / keep.sum()
    p = z.sigmoid()
    dice = 1 - (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)
    weights = keep.clone()
    weights[:, CLASSES.index("surface")] *= 3
    focal = (bce * (p - y).square()).mean((2, 3))
    return ((dice + focal + bce.mean((2, 3)) * 0.4) * weights).sum() / weights.sum()


def save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def teacher_predictions(path, x):
    return torch.from_numpy(
        np.concatenate([run(path, item[None])[0] for item in x.detach().cpu().numpy()])
    ).to(x.device)


def train(a):
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    rows = load(a.manifest)
    digest = hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    content = hashlib.sha256()
    for r in rows:
        content.update(r["image_sha"].encode())
        if "annotation" in r:
            with (a.manifest.parent / r["annotation"]).open("rb") as f:
                content.update(hashlib.file_digest(f, "sha256").digest())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=amp)
    reg = a.regression
    loaders = [
        DataLoader(
            Samples(rows, a.manifest.parent, s, reg, a.teacher_cache),
            batch_size=a.batch,
            shuffle=s == "train",
        )
        for s in ("train", "val")
    ]
    if a.resume and a.init_checkpoint:
        raise ValueError("use resume or init-checkpoint")
    if not a.resume and any((a.out / name).exists() for name in ("best.pt", "last.pt")):
        raise ValueError("choose a new run directory")
    if a.teacher and reg:
        raise ValueError("teacher needs segmentation")
    if a.teacher:
        from bottle_volume.models import validate_seg

        validate_seg(a.teacher, a.teacher_sha)
    net = (
        nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 1), nn.Tanh())
        if reg
        else Net(not (a.resume or a.scratch or a.init_checkpoint))
    ).to(device)
    lineage = []
    exposure = {
        key: {r[key] for r in rows if r["split"] != "test"}
        for key in ("group", "bottle_id", "image_sha")
    }

    def inherit(parent):
        if not parent.get("exposure"):
            # Earlier checkpoints can be fine-tuned, but require a lineage audit.
            exposure["group"].add("__unknown_parent__")
        for key, values in parent.get("exposure", {}).items():
            exposure[key].update(values)

    if a.init_checkpoint:
        old = torch.load(a.init_checkpoint, map_location="cpu", weights_only=True)
        inherit(old)
        net.load_state_dict(old["model"])
        lineage = old.get("lineage", []) + [
            {
                "version": old["version"],
                "dataset": old["dataset"],
                "sha256": hashlib.sha256(a.init_checkpoint.read_bytes()).hexdigest(),
            }
        ]
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.5)
    a.out.mkdir(parents=True, exist_ok=True)
    start, best, stale = 0, float("inf"), 0
    if a.resume:
        state = torch.load(a.out / "last.pt", map_location="cpu", weights_only=True)
        if (
            state["dataset"] != digest
            or state.get("content", content.hexdigest()) != content.hexdigest()
        ):
            raise ValueError("manifest changed")
        inherit(state)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        lineage = state.get("lineage", [])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        if amp and state.get("cuda_rng"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])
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
            counts = torch.zeros((3, len(CLASSES)), device=device, dtype=torch.float64)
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
                        else segmentation_loss(pred, y, valid, a.loss)
                    )
                    if training and a.teacher:
                        target = teacher_predictions(a.teacher, x)
                        loss = (
                            0.75 * loss
                            + 0.25
                            * nn.functional.binary_cross_entropy_with_logits(
                                pred.float(), target.sigmoid()
                            )
                        )
                if not training and not reg:
                    detected = (pred > 0) & valid
                    truth = (y > 0) & valid
                    counts += torch.stack(
                        [f.sum((0, 2, 3)) for f in (detected & truth, detected, truth)]
                    )
                if training:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(net.parameters(), a.clip)
                    scaler.step(opt)
                    scaler.update()
                total += loss.item() * len(x)
            value = total / len(loader.dataset)
            print(epoch, "train" if training else "val", value, flush=True)
        if not np.isfinite(value):
            raise RuntimeError("nonfinite loss")
        scheduler.step(value)
        metrics = {"epoch": epoch, "validation": value, "lr": opt.param_groups[0]["lr"]}
        if not reg:
            metrics["iou"] = {
                k: (tp / (pos + gt - tp) if pos + gt else None)
                for k, (tp, pos, gt) in zip(CLASSES, counts.T.cpu().tolist())
            }
        with (a.out / "metrics.jsonl").open("a") as f:
            print(json.dumps(metrics), file=f)
        improved = value < best
        stale = 0 if improved else stale + 1
        best = min(best, value)
        state = {
            "model": net.state_dict(),
            "exposure": {k: sorted(v) for k, v in exposure.items()},
            "lineage": lineage,
            "scheduler": scheduler.state_dict(),
            "loss": a.loss,
            "cuda_rng": torch.cuda.get_rng_state_all() if amp else None,
            "opt": opt.state_dict(),
            "epoch": epoch,
            "best": best,
            "stale": stale,
            "dataset": digest,
            "content": content.hexdigest(),
            "groups": sorted({r["group"] for r in rows if r["split"] != "test"}),
            "scaler": scaler.state_dict(),
            "rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            "version": a.out.name,
        }
        save(state, a.out / "last.pt")
        if improved:
            save(state, a.out / "best.pt")
        if stale >= a.patience:
            break
    net.load_state_dict(
        torch.load(a.out / "best.pt", map_location="cpu", weights_only=True)["model"]
    )
    net.cpu().eval()
    sample = next(iter(loaders[1]))[0][:1]
    final = a.out / (a.out.name + ".onnx")
    path = a.out / "candidate.tmp"
    torch.onnx.export(
        net,
        sample,
        str(path),
        opset_version=17,
        input_names=["input"],
        output_names=["prediction"],
        dynamo=False,
    )
    from bottle_volume.models import session

    session.cache_clear()
    diffs = []
    with torch.inference_mode():
        for item, _, _ in torch.utils.data.Subset(
            loaders[1].dataset, range(min(5, len(loaders[1].dataset)))
        ):
            ref = net(item[None]).numpy()
            out = run(path, item[None].numpy())[0]
            np.testing.assert_allclose(out, ref, atol=2e-4, rtol=1e-4, equal_nan=False)
            diffs.append(float(np.max(abs(out - ref))))
    path.replace(final)
    final.with_suffix(".exposure.json").write_text(
        json.dumps(
            {
                "sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
                "exposure": {k: sorted(v) for k, v in exposure.items()},
                "lineage": lineage,
            }
        )
    )
    print(
        "max_abs_diff",
        max(diffs),
        "sha256",
        hashlib.sha256(final.read_bytes()).hexdigest(),
    )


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
    p.add_argument("--init-checkpoint", type=Path)
    p.add_argument("--clip", type=float, default=2.0)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--teacher-sha")
    p.add_argument("--teacher-cache", type=Path)
    p.add_argument("--loss", choices=["bce", "hybrid"], default="hybrid")
    train(p.parse_args())
