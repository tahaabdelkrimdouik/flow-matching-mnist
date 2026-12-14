"""Train the small MNIST CNN used as feature extractor for FID / accuracy metrics.

    python train_classifier.py            # ~99.4% test accuracy in a few minutes
"""
from __future__ import annotations

import argparse
import os

import torch
import torch.nn.functional as F

from fmnist.data import InfiniteBatches, load_mnist, to_model_range, to_unit_range
from fmnist.metrics import MnistClassifier
from fmnist.utils import get_device, set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="checkpoints/mnist_classifier.pt")
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    set_seed(0)
    dev = get_device(args.device)

    xtr, ytr = load_mnist("train")
    xte, yte = load_mnist("test")
    batches = InfiniteBatches(xtr, ytr, args.batch, dev)
    clf = MnistClassifier().to(dev)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters)

    clf.train()
    for it in range(1, args.iters + 1):
        x, y = next(batches)  # in [-1,1]
        x = to_unit_range(x)
        # light augmentation: random shifts of up to 2 px
        dx, dy = torch.randint(-2, 3, (2,)).tolist()
        x = torch.roll(x, shifts=(dx, dy), dims=(2, 3))
        loss = F.cross_entropy(clf(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 500 == 0:
            print(f"iter {it} loss {loss.item():.4f}")

    clf.eval()
    with torch.no_grad():
        correct = 0
        for i in range(0, len(xte), 1000):
            xb = to_unit_range(to_model_range(xte[i : i + 1000]).to(dev))
            correct += (clf(xb).argmax(1).cpu() == yte[i : i + 1000]).sum().item()
    print(f"test accuracy: {correct / len(xte):.4f}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(clf.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
