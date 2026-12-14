"""Diagnostics for the discretisation-error study.

1. Reference check: are several high-accuracy solutions consistent with each other?
   (if they disagree, "error to reference" has a floor that is not the solver's fault)
2. Observed order: error of Euler / Midpoint / RK4 against a very fine RK4 solution.
3. Where is the ODE hard?  ||dv/dt|| along trajectories as a function of t.
   Large values near t = 0 or t = 1 make low-step solvers inaccurate there.

    python diagnose_solver.py --ckpt runs/fm_ot/ckpt.pt
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from fmnist.flow import sample  # noqa: E402
from fmnist.utils import get_device, load_checkpoint  # noqa: E402


def rmse(a, b):
    return (a - b).pow(2).mean().sqrt().item()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    dev = get_device(args.device)
    model, cfg = load_checkpoint(args.ckpt, dev)
    out = args.out or os.path.join(os.path.dirname(args.ckpt), "diagnostics")
    os.makedirs(out, exist_ok=True)
    g = torch.Generator().manual_seed(args.seed)
    x0 = torch.randn(args.n, 1, 28, 28, generator=g).to(dev)
    res = {"ckpt": args.ckpt, "scheduler": cfg["scheduler"], "n": args.n}

    # 1. references
    refs = {}
    refs["rk4_512"], _ = sample(model, x0, steps=512, method="rk4")
    refs["rk4_1024"], _ = sample(model, x0, steps=1024, method="rk4")
    for tol in (1e-5, 1e-6):
        refs[f"dopri5_{tol:g}"], nfe = sample(model, x0, method="dopri5", atol=tol, rtol=tol)
        res[f"nfe_dopri5_{tol:g}"] = nfe
    names = list(refs)
    res["ref_pairwise_rmse"] = {f"{a} vs {b}": rmse(refs[a], refs[b]) for i, a in enumerate(names) for b in names[i + 1 :]}
    for k, v in res["ref_pairwise_rmse"].items():
        print(f"{k:28s} {v:.2e}")
    best = refs["rk4_1024"]

    # 2. observed order against the finest solution
    steps = [2, 4, 8, 16, 32, 64, 128, 256]
    res["errors"] = {}
    for m in ("euler", "midpoint", "rk4"):
        errs = []
        for n in steps:
            x1, _ = sample(model, x0, steps=n, method=m)
            errs.append(rmse(x1, best))
        slope = np.polyfit(np.log(steps[-4:]), np.log(errs[-4:]), 1)[0]
        res["errors"][m] = {"steps": steps, "rmse": errs, "observed_order_last4": -float(slope)}
        print(m, " ".join(f"{e:.1e}" for e in errs), f"| observed order (largest N) = {-slope:.2f}")

    # 3. how fast does the velocity change along the trajectory?
    traj, _ = sample(model, x0[:32], steps=1000, method="rk4", return_intermediates=True)  # [1001, 32, ...]
    ts = torch.linspace(0, 1, 1001)
    idx = list(range(0, 1001, 10))
    vs = []
    for k in idx:
        t = torch.full((32,), min(ts[k].item(), 1.0), device=dev)
        vs.append(model(traj[k], t))
    vs = torch.stack(vs)  # [T,32,...]
    dt = 10 / 1000
    dvdt = ((vs[1:] - vs[:-1]) / dt).flatten(2).norm(dim=-1).mean(1).cpu().numpy()
    vnorm = vs.flatten(2).norm(dim=-1).mean(1).cpu().numpy()
    tmid = ts[idx].numpy()
    res["dvdt"] = {"t": ((tmid[1:] + tmid[:-1]) / 2).tolist(), "norm_dvdt": dvdt.tolist(), "t_v": tmid.tolist(), "norm_v": vnorm.tolist()}

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m, c in zip(("euler", "midpoint", "rk4"), ("C0", "C1", "C2")):
        e = res["errors"][m]
        ax[0].loglog(e["steps"], e["rmse"], "o-", c=c, label=f"{m} (observed order {e['observed_order_last4']:.2f})")
    s = np.array(steps, float)
    for k, ls in ((1, "--"), (2, "-.")):
        ax[0].loglog(s, res["errors"]["euler"]["rmse"][0] * (s / s[0]) ** (-k), ls, c="gray", lw=0.8, label=f"slope -{k}")
    ax[0].set_ylim(min(min(v["rmse"]) for v in res["errors"].values()) / 3, 2)
    ax[0].set_xlabel("integration steps N")
    ax[0].set_ylabel("RMSE to RK4 with 1024 steps")
    ax[0].set_title("Convergence of the solvers")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, which="both")
    ax[1].semilogy(res["dvdt"]["t"], dvdt, c="C3")
    ax[1].set_xlabel("t")
    ax[1].set_ylabel("mean ||dv/dt|| along trajectories")
    ax[1].set_title("Where the ODE changes fastest")
    ax[1].grid(alpha=0.3, which="both")
    fig.suptitle(f"{cfg['scheduler']} model", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "solver_diagnostics.png"), dpi=150)
    with open(os.path.join(out, "diagnostics.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("dv/dt at t~0, 0.5, ~1:", f"{dvdt[0]:.1f}", f"{dvdt[len(dvdt)//2]:.1f}", f"{dvdt[-1]:.1f}")
    print(f"saved {out}/solver_diagnostics.png")


if __name__ == "__main__":
    main()
