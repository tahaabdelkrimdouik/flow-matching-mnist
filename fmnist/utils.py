from __future__ import annotations

import copy
import math
import os
import random

import numpy as np
import torch
from PIL import Image

from .data import to_unit_range
from .unet import UNet


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class EMA:
    """Exponential moving average of the weights (sampling uses the EMA model)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.lerp_(p.detach(), 1 - self.decay)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)


def model_kwargs(cfg: dict) -> dict:
    return dict(
        base=cfg["base"],
        mults=tuple(cfg["mults"]),
        num_res=cfg["num_res"],
        dropout=cfg["dropout"],
        num_classes=10 if cfg["cond"] else None,
    )


def load_checkpoint(path: str, device: torch.device, ema: bool = True) -> tuple[UNet, dict]:
    ck = torch.load(path, map_location="cpu")
    cfg = ck["config"]
    model = UNet(**model_kwargs(cfg))
    model.load_state_dict(ck["ema" if ema else "model"])
    return model.to(device).eval(), cfg


def save_grid(x: torch.Tensor, path: str, nrow: int | None = None, pad: int = 2) -> None:
    """Save a batch [B,1,H,W] in [-1,1] as a PNG grid (no torchvision needed)."""
    x = to_unit_range(x.detach().float().cpu())
    b, _, h, w = x.shape
    nrow = nrow or int(math.ceil(math.sqrt(b)))
    ncol = int(math.ceil(b / nrow))
    canvas = torch.ones(ncol * (h + pad) + pad, nrow * (w + pad) + pad)
    for i in range(b):
        r, c = divmod(i, nrow)
        canvas[pad + r * (h + pad) : pad + r * (h + pad) + h, pad + c * (w + pad) : pad + c * (w + pad) + w] = x[i, 0]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    Image.fromarray((canvas.numpy() * 255).round().astype(np.uint8)).save(path)
