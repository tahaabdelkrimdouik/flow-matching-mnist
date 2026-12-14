"""Look inside the ODE: how noise turns into a digit along t in [0,1].

For a few samples, shows
  row "x_t"      : the current point of the trajectory,
  row "x1_hat"   : the model's current guess of the final image,
                   x1_hat = a_t x_t + b_t v_theta(x_t, t)   (for OT: x_t + (1-t) v)
and prints the trajectory *straightness* = path length / ||x_1 - x_0||
(1.0 = perfectly straight line, which a single Euler step integrates exactly).

    python visualize_trajectories.py --ckpt runs/fm_ot/ckpt.pt
    python visualize_trajectories.py --ckpt runs/fm_vp/ckpt.pt   # compare: curvier paths
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from fmnist.data import to_unit_range  # noqa: E402
from fmnist.flow import build_path, sample  # noqa: E402
from fmnist.utils import get_device, load_checkpoint  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--fine-steps", type=int, default=200)
    p.add_argument("--show", type=int, default=11, help="number of time points displayed")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    dev = get_device(args.device)
    model, cfg = load_checkpoint(args.ckpt, dev)
    path = build_path(cfg["scheduler"])
    torch.manual_seed(args.seed)
    x0 = torch.randn(args.n, 1, 28, 28, device=dev)
    y = torch.arange(args.n, device=dev) % 10 if cfg["cond"] else None

    traj, _ = sample(model, x0, steps=args.fine_steps, method="midpoint", y=y, return_intermediates=True)
    # traj: [fine_steps+1, n, 1, 28, 28]
    seg = (traj[1:] - traj[:-1]).flatten(2).norm(dim=-1).sum(0)
    chord = (traj[-1] - traj[0]).flatten(1).norm(dim=-1)
    straightness = (seg / chord).cpu()
    print("straightness (path length / chord, 1 = straight):", [f"{s:.3f}" for s in straightness.tolist()])

    idx = torch.linspace(0, args.fine_steps, args.show).round().long()
    ts = idx.float() / args.fine_steps
    fig, axes = plt.subplots(2 * args.n, args.show, figsize=(1.1 * args.show, 2.3 * args.n))
    with torch.no_grad():
        for j, (k, t) in enumerate(zip(idx.tolist(), ts.tolist())):
            xt = traj[k]
            tt = torch.full((args.n,), min(t, 1 - 1e-4), device=dev)
            v = model(xt, tt, y)
            x1_hat = path.velocity_to_target(v, xt, tt.view(-1, 1, 1, 1))
            for i in range(args.n):
                for r, img in ((2 * i, xt[i]), (2 * i + 1, x1_hat[i])):
                    ax = axes[r, j]
                    ax.imshow(to_unit_range(img[0]).cpu().numpy(), cmap="gray", vmin=0, vmax=1)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if r == 0:
                        ax.set_title(f"t={t:.1f}", fontsize=8)
            if j == 0:
                for i in range(args.n):
                    axes[2 * i, 0].set_ylabel("x_t", fontsize=8)
                    axes[2 * i + 1, 0].set_ylabel("x1_hat", fontsize=8)
    fig.suptitle(f"{cfg['scheduler']} path - mean straightness {straightness.mean():.3f}", fontsize=10)
    fig.tight_layout()
    out = args.out or os.path.join(os.path.dirname(args.ckpt), "trajectories.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
