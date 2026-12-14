"""Sample-quality metrics for MNIST.

ImageNet-Inception FID is meaningless on 28x28 digits, so (as is common for
MNIST) we use a small CNN classifier trained on MNIST as the feature extractor:

* FID      : Frechet distance between Gaussians fitted to the classifier's
             penultimate features of real test images vs. generated images.
* IS       : "Inception score" computed with the MNIST classifier, exp E[KL(p(y|x) || p(y))].
             Max is 10 (confident and all classes equally represented).
* conf     : mean max-softmax probability (are the digits recognisable?).
* acc      : for conditional models, fraction of samples classified as the requested digit.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg

from .data import to_unit_range


class MnistClassifier(nn.Module):
    def __init__(self, feat_dim: int = 128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, feat_dim), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(feat_dim, 10))

    def forward(self, x_unit: torch.Tensor, return_features: bool = False):
        """x_unit: images in [0,1]."""
        f = self.body((x_unit - 0.1307) / 0.3081)
        logits = self.head(f)
        return (logits, f) if return_features else logits


def load_classifier(path: str, device) -> MnistClassifier:
    clf = MnistClassifier()
    clf.load_state_dict(torch.load(path, map_location="cpu"))
    return clf.to(device).eval()


@torch.no_grad()
def classifier_outputs(clf: MnistClassifier, x_model_range: torch.Tensor, batch: int = 1000):
    """Return (probs [N,10], features [N,D]) as float64 numpy arrays."""
    probs, feats = [], []
    dev = next(clf.parameters()).device
    for i in range(0, x_model_range.shape[0], batch):
        xb = to_unit_range(x_model_range[i : i + batch].to(dev))
        logits, f = clf(xb, return_features=True)
        probs.append(F.softmax(logits, -1).cpu().double())  # .cpu() first: MPS has no float64
        feats.append(f.cpu().double())
    return torch.cat(probs).numpy(), torch.cat(feats).numpy()


def gaussian_stats(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return feats.mean(0), np.cov(feats, rowvar=False)


def frechet_distance(mu1, s1, mu2, s2, eps: float = 1e-6) -> float:
    diff = mu1 - mu2
    covmean = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off) @ (s2 + off))
    covmean = covmean.real
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def inception_score(probs: np.ndarray, eps: float = 1e-12) -> float:
    py = probs.mean(0, keepdims=True)
    kl = (probs * (np.log(probs + eps) - np.log(py + eps))).sum(1)
    return float(np.exp(kl.mean()))


def evaluate_samples(clf, x_gen, real_stats, y_target=None) -> dict:
    probs, feats = classifier_outputs(clf, x_gen)
    mu, sig = gaussian_stats(feats)
    pred = probs.argmax(1)
    freq = np.bincount(pred, minlength=10) / len(pred)
    out = {
        "fid": frechet_distance(mu, sig, *real_stats),
        "is": inception_score(probs),
        "conf": float(probs.max(1).mean()),
        # how evenly the 10 digits are produced (1.0 = perfectly uniform)
        "class_entropy": float(-(freq * np.log(freq + 1e-12)).sum() / np.log(10)),
    }
    if y_target is not None:
        out["acc"] = float((pred == y_target.cpu().numpy()).mean())
    return out
