"""MNIST loading from the Hugging Face Hub (dataset `ylecun/mnist`).

The 60k / 10k images are small (28x28 grayscale), so we convert the whole split
once to a uint8 tensor, cache it under `data/`, and keep it in memory (or on the
GPU) during training. Pixels are mapped to [-1, 1], which matches the scale of
the Gaussian noise x_0 ~ N(0, I) the flow starts from.
"""
from __future__ import annotations

import os

import numpy as np
import torch

HF_DATASET = "ylecun/mnist"


def load_mnist(split: str = "train", data_dir: str = "data") -> tuple[torch.Tensor, torch.Tensor]:
    """Return (images uint8 [N,1,28,28], labels int64 [N])."""
    os.makedirs(data_dir, exist_ok=True)
    cache = os.path.join(data_dir, f"mnist_{split}.pt")
    if os.path.exists(cache):
        d = torch.load(cache)
        return d["images"], d["labels"]

    from datasets import load_dataset  # imported lazily: only needed once

    ds = load_dataset(HF_DATASET, split=split)
    images = np.stack([np.asarray(im, dtype=np.uint8) for im in ds["image"]])
    labels = np.asarray(ds["label"], dtype=np.int64)
    images = torch.from_numpy(images).unsqueeze(1)  # [N,1,28,28]
    labels = torch.from_numpy(labels)
    torch.save({"images": images, "labels": labels}, cache)
    return images, labels


def to_model_range(x_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 [0,255] -> float [-1,1]."""
    return x_uint8.float().div(127.5).sub(1.0)


def to_unit_range(x: torch.Tensor) -> torch.Tensor:
    """float [-1,1] -> float [0,1] (clamped), for saving / classifying."""
    return x.add(1.0).div(2.0).clamp(0.0, 1.0)


class InfiniteBatches:
    """Shuffled mini-batches over an in-memory tensor dataset, forever."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, batch_size: int, device: torch.device):
        self.images = images.to(device)
        self.labels = labels.to(device)
        self.bs = batch_size
        self.device = device
        self.epoch = 0
        self._perm = None
        self._pos = 0

    def __iter__(self):
        return self

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.images.shape[0]
        if self._perm is None or self._pos + self.bs > n:
            self._perm = torch.randperm(n, device=self.device)
            self._pos = 0
            self.epoch += 1
        idx = self._perm[self._pos : self._pos + self.bs]
        self._pos += self.bs
        return to_model_range(self.images[idx]), self.labels[idx]
