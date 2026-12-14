"""Flow Matching in 2D, to build intuition (runs on CPU in ~1 minute).

Learns to transport a 2D Gaussian onto a "two moons" distribution, then plots
  (1) the learned trajectories x_0 -> x_1,
  (2) samples obtained with 1, 2, 4, 8, 32 Euler steps.
Exactly the same algorithm as the MNIST model, only the data and the network change.

    python toy_2d.py
"""
from __future__ import annotations

import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from fmnist.flow import build_path, fm_loss, sample  # noqa: E402


def two_moons(n: int, noise: float = 0.06) -> torch.Tensor:
    a = torch.rand(n) * math.pi
    top = torch.rand(n) < 0.5
    x = torch.where(top, torch.cos(a), 1 - torch.cos(a))
    y = torch.where(top, torch.sin(a), 0.5 - torch.sin(a))
    pts = torch.stack([x - 0.5, y - 0.25], 1) * 2.0
    return pts + noise * torch.randn_like(pts)


class MLP(nn.Module):
    num_classes = None

    def __init__(self, h: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2)
        )

    def forward(self, x, t, y=None):
        t = t.expand(x.shape[0]) if t.ndim == 0 else t
        return self.net(torch.cat([x, t[:, None]], 1))


def main(out_dir: str = "results/toy_2d"):
    torch.manual_seed(0)
    os.makedirs(out_dir, exist_ok=True)
    model, path = MLP(), build_path("cond_ot")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for it in range(1, 5001):
        loss = fm_loss(model, path, two_moons(512))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 1000 == 0:
            print(f"iter {it} loss {loss.item():.4f}")
    model.eval()

    x0 = torch.randn(2000, 2)
    traj, _ = sample(model, x0[:300], steps=100, method="midpoint", return_intermediates=True)
    step_list = [1, 2, 4, 8, 32]
    fig, axes = plt.subplots(1, 2 + len(step_list), figsize=(3.2 * (2 + len(step_list)), 3.2))
    data = two_moons(2000)
    axes[0].scatter(data[:, 0], data[:, 1], s=2, c="tab:blue")
    axes[0].set_title("data q(x_1)")
    axes[1].scatter(traj[0, :, 0], traj[0, :, 1], s=2, c="gray")
    axes[1].plot(traj[:, :, 0], traj[:, :, 1], c="tab:orange", lw=0.4, alpha=0.5)
    axes[1].scatter(traj[-1, :, 0], traj[-1, :, 1], s=2, c="tab:blue")
    axes[1].set_title("learned trajectories")
    for ax, n in zip(axes[2:], step_list):
        x1, _ = sample(model, x0, steps=n, method="euler")
        ax.scatter(x1[:, 0], x1[:, 1], s=2, c="tab:green")
        ax.set_title(f"Euler, {n} step{'s' * (n > 1)}")
    for ax in axes:
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "toy_2d.png"), dpi=150)
    print(f"saved {out_dir}/toy_2d.png")


if __name__ == "__main__":
    main()
