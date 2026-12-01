"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 128
INFER_BATCH = 128
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)
_NORM_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _preprocess(x: torch.Tensor) -> torch.Tensor:
    if x.dtype == torch.uint8:
        x = x.to(dtype=torch.float32).div_(255.0)
    if x.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    key = (x.device, x.dtype)
    stats = _NORM_CACHE.get(key)
    if stats is None:
        mean = torch.tensor(MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor(STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        stats = (mean, std)
        _NORM_CACHE[key] = stats
    mean, std = stats
    return (x - mean) / std


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"].transpose(0, 3, 1, 2).copy())
        self.y = torch.from_numpy(d[f"y_{split}"].astype(np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def build_model() -> torch.nn.Module:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    ds = ParcelImages("train")
    sampler = torch.utils.data.BatchSampler(
        torch.utils.data.RandomSampler(ds), batch_size=BATCH_SIZE, drop_last=False
    )
    return torch.utils.data.DataLoader(
        ds, batch_size=None, sampler=sampler, num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available()
    )


def infer_loader():
    ds = ParcelImages("test")
    sampler = torch.utils.data.BatchSampler(
        torch.utils.data.SequentialSampler(ds), batch_size=INFER_BATCH, drop_last=False
    )
    return torch.utils.data.DataLoader(
        ds, batch_size=None, sampler=sampler, num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available()
    )


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    raw_losses = []
    for step, (x, y) in enumerate(loader):
        x = _preprocess(x.to(device, non_blocking=True))
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        raw_losses.append(loss.detach())
    losses = torch.stack(raw_losses).cpu().tolist()
    print(f"  step {len(losses) - 1:4d}  loss {np.mean(losses[-100:]):.3f}")
    return losses


def prepare_for_inference(model, device):
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    return model.to(device).eval()


@torch.no_grad()
def infer_step(model, x):
    return model(_preprocess(x))
