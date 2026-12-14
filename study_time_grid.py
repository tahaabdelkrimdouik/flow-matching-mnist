"""Where should the integration steps go?  Uniform vs. non-uniform time grids.

Same number of steps N, different placement of the time points:
    grid_power  p > 1 :  t_k = 1 - (1 - k/N)^p   (smaller steps near t = 1, the data end)
    grid_power  p = 1 :  t_k = k/N               (uniform)
    grid_power  p < 0 :  t_k = (k/N)^|p|         (smaller steps near t = 0, the noise end)
Reports the RMSE to a fine RK4 reference from the same noise.

    python study_time_grid.py --ckpt runs/fm_ot/ckpt.pt
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from fmnist.flow import sample
from fmnist.utils import get_device, load_checkpoint


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--steps", type=int, nargs="+", default=[4, 8, 16, 32])
    p.add_argument("--powers", type=float, nargs="+", default=[-3, -2, -1.5, 1, 1.5, 2, 3])
    p.add_argument("--methods", nargs="+", default=["euler", "midpoint"])
    p.add_argument("--ref-steps", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    dev = get_device(args.device)
    model, cfg = load_checkpoint(args.ckpt, dev)
    g = torch.Generator().manual_seed(args.seed)
    x0 = torch.randn(args.n, 1, 28, 28, generator=g).to(dev)
    ref, _ = sample(model, x0, steps=args.ref_steps, method="rk4")

    res = {"scheduler": cfg["scheduler"], "n": args.n, "reference": f"rk4 x {args.ref_steps}", "rows": []}
    lines = [f"Time-grid study ({cfg['scheduler']} model, RMSE to RK4-{args.ref_steps}, {args.n} samples)\n",
             "| method | grid power | " + " | ".join(f"N={n}" for n in args.steps) + " |",
             "|---|---|" + "---|" * len(args.steps)]
    for m in args.methods:
        for pw in args.powers:
            errs = []
            for n in args.steps:
                x, _ = sample(model, x0, steps=n, method=m, grid_power=pw)
                errs.append((x - ref).pow(2).mean().sqrt().item())
            res["rows"].append({"method": m, "grid_power": pw, "steps": args.steps, "rmse": errs})
            lines.append(f"| {m} | {pw:g} | " + " | ".join(f"{e:.4f}" for e in errs) + " |")
            print(lines[-1], flush=True)
    out = os.path.join(os.path.dirname(args.ckpt), "time_grid")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "time_grid.json"), "w") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(out, "time_grid.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {out}/time_grid.md")


if __name__ == "__main__":
    main()
