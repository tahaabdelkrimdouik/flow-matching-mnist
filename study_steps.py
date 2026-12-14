"""Effect of the number of integration steps (and of the ODE solver) on generated samples.

For every (solver, N steps) pair we start from the *same* noise x_0, integrate the
learned ODE  dx/dt = v_theta(x,t)  from t=0 to t=1, and measure:

  * NFE           network evaluations per sample (= N x evals-per-step) -> compute cost
  * ms/sample     wall-clock time
  * FID           classifier-feature FID vs. the MNIST test set (lower = better)
  * IS, conf      recognisability / diversity of digits (classifier based)
  * acc           conditional models: generated digit == requested digit
  * err_ref       RMSE to a high-accuracy solution (RK4 with 512 steps) from the
                  same x_0 -> pure *discretisation* error of the solver.
                  (dopri5 is not used as reference: in float32 on Apple GPUs its
                  solutions at tol 1e-5 / 1e-6 disagree by ~1e-2, see diagnose_solver.py)

A method may carry a time-grid suffix:  "euler@-1.5"  ->  t_k = (k/N)^1.5
(smaller steps near t = 0); "euler@2" -> t_k = 1-(1-k/N)^2 (smaller steps near t = 1).

    python study_steps.py --ckpt runs/fm_ot/ckpt.pt
    python study_steps.py --ckpt runs/fm_ot/ckpt.pt --methods euler midpoint euler@-1.5 midpoint@-1.5
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from fmnist.data import load_mnist, to_model_range, to_unit_range  # noqa: E402
from fmnist.flow import EVALS_PER_STEP, sample  # noqa: E402
from fmnist.metrics import classifier_outputs, evaluate_samples, gaussian_stats, frechet_distance, load_classifier  # noqa: E402
from fmnist.utils import get_device, load_checkpoint, save_grid  # noqa: E402


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def parse_method(tok: str) -> tuple[str, float]:
    m, _, gp = tok.partition("@")
    return m, float(gp) if gp else 1.0


def generate(model, x0_all, y_all, steps, method, batch, cfg, dev, **kw):
    outs, nfe = [], 0
    sync(dev)
    t0 = time.time()
    for i in range(0, x0_all.shape[0], batch):
        x0 = x0_all[i : i + batch].to(dev)
        y = y_all[i : i + batch].to(dev) if y_all is not None else None
        x1, n = sample(model, x0, steps=steps, method=method, y=y, cfg_scale=cfg, **kw)
        outs.append(x1.cpu())
        nfe = max(nfe, n)  # NFE per trajectory (adaptive: worst batch)
    sync(dev)
    ms = 1000 * (time.time() - t0) / x0_all.shape[0]
    return torch.cat(outs), nfe, ms


def plot_metrics(rows, methods, fid_floor, ref_steps, out):
    """Three-panel figure: FID vs NFE, error vs NFE, FID vs N (re-drawable from results.json)."""
    fixed = [r for r in rows if r["method"] != "dopri5"]
    ref = rows[0]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    base_color = {"euler": "C0", "midpoint": "C1", "rk4": "C2", "heun3": "C4"}
    for method in methods:
        rs = [r for r in fixed if r["method"] == method]
        nfe = [r["nfe"] for r in rs]
        st = dict(c=base_color[parse_method(method)[0]], ls="--" if "@" in method else "-",
                  marker="s" if "@" in method else "o", label=method.replace("@", " grid "))
        axes[0].plot(nfe, [r["fid"] for r in rs], **st)
        axes[1].plot(nfe, [r["err_ref"] for r in rs], **st)
        axes[2].plot([r["steps"] for r in rs], [r["fid"] for r in rs], **st)
    axes[0].scatter([ref["nfe"]], [ref["fid"]], marker="*", s=200, c="k", zorder=5, label=f"dopri5 (NFE={ref['nfe']})")
    for ax in (axes[0], axes[2]):
        ax.axhline(fid_floor, ls=":", c="gray", label="real-data floor")
        ax.set_yscale("log")
        ax.set_ylabel("FID (MNIST-classifier features)")
    axes[0].set_xlabel("NFE (network evaluations per sample)")
    axes[0].set_title("Quality vs. compute")
    axes[1].set_xlabel("NFE")
    axes[1].set_ylabel(f"RMSE to RK4-{ref_steps} reference")
    axes[1].set_yscale("log")
    axes[1].set_title("Discretisation error vs. compute")
    # theoretical-order guides: from each uniform solver's point at N=4, the slope its order predicts over 4x NFE
    errs = [r["err_ref"] for r in fixed if r["err_ref"] > 0]
    lo, hi = min(errs), max(errs)
    for name, k in (("euler", 1), ("midpoint", 2), ("rk4", 4)):
        pts = [r for r in fixed if r["method"] == name and r["steps"] == 4]
        if pts:
            x0_, e0 = pts[0]["nfe"], pts[0]["err_ref"]
            xs = np.array([x0_, 4 * x0_], dtype=float)
            axes[1].plot(xs, e0 * (xs / x0_) ** (-k), ":", c=base_color[name], lw=1.2, alpha=0.8,
                         label=f"theory, order {k}")
    axes[1].set_ylim(lo / 3, hi * 2)
    axes[2].set_xlabel("integration steps N")
    axes[2].set_title("Quality vs. number of steps")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "metrics_vs_steps.png"), dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--classifier", default="checkpoints/mnist_classifier.pt")
    p.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    p.add_argument("--methods", nargs="+", default=["euler", "midpoint", "rk4"])
    p.add_argument("--n", type=int, default=5000, help="samples per configuration (FID)")
    p.add_argument("--batch", type=int, default=500)
    p.add_argument("--cfg", type=float, default=1.0)
    p.add_argument("--ref-steps", type=int, default=512, help="RK4 steps of the reference solution")
    p.add_argument("--ref-n", type=int, default=500, help="samples used for err_ref")
    p.add_argument("--dopri-tol", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--replot", action="store_true", help="only redraw metrics_vs_steps.png from results.json")
    args = p.parse_args()

    out = args.out or os.path.join(os.path.dirname(args.ckpt), "steps_study")
    if args.replot:
        with open(os.path.join(out, "results.json")) as f:
            saved = json.load(f)
        methods = list(dict.fromkeys(r["method"] for r in saved["rows"] if r["method"] != "dopri5"))
        ref_steps = int(saved["reference"].split()[2])
        plot_metrics(saved["rows"], methods, saved["fid_floor"], ref_steps, out)
        print(f"redrew {out}/metrics_vs_steps.png")
        return

    dev = get_device(args.device)
    model, cfg = load_checkpoint(args.ckpt, dev)
    clf = load_classifier(args.classifier, dev)
    os.makedirs(os.path.join(out, "grids"), exist_ok=True)

    # same noise (and labels) for every configuration -> differences come only from the solver
    g = torch.Generator().manual_seed(args.seed)
    x0_all = torch.randn(args.n, 1, 28, 28, generator=g)
    y_all = torch.arange(10).repeat(args.n // 10 + 1)[: args.n] if cfg["cond"] else None

    # real-data statistics (MNIST test set) and the "real vs real" FID floor
    xte, _ = load_mnist("test")
    _, f_test = classifier_outputs(clf, to_model_range(xte))
    real_stats = gaussian_stats(f_test)
    xtr, _ = load_mnist("train")
    _, f_tr = classifier_outputs(clf, to_model_range(xtr[: args.n]))
    fid_floor = frechet_distance(*gaussian_stats(f_tr), *real_stats)
    print(f"FID(train subset vs test) floor = {fid_floor:.3f}")

    # high-accuracy reference solution (first ref_n samples)
    rn = min(args.ref_n, args.n)
    print(f"reference: RK4 with {args.ref_steps} steps on {rn} samples ...")
    x_ref, _, _ = generate(model, x0_all[:rn], y_all[:rn] if y_all is not None else None,
                           args.ref_steps, "rk4", args.batch, args.cfg, dev)

    def err_to_ref(x1):
        return (x1[:rn] - x_ref).pow(2).mean().sqrt().item()

    rows = []
    print("adaptive solver: dopri5 ...")
    x_dp, nfe_dp, ms_dp = generate(model, x0_all, y_all, 0, "dopri5", args.batch, args.cfg, dev,
                                   atol=args.dopri_tol, rtol=args.dopri_tol)
    m = evaluate_samples(clf, x_dp, real_stats, y_all)
    rows.append(dict(method="dopri5", steps="adaptive", nfe=nfe_dp, ms_per_sample=ms_dp, err_ref=err_to_ref(x_dp), **m))
    save_grid(x_dp[:100], os.path.join(out, "grids", "dopri5.png"), nrow=10)
    print(rows[-1])

    finals = {}
    for tok in args.methods:
        method, gp = parse_method(tok)
        for n_steps in args.steps:
            x1, nfe, ms = generate(model, x0_all, y_all, n_steps, method, args.batch, args.cfg, dev, grid_power=gp)
            m = evaluate_samples(clf, x1, real_stats, y_all)
            err = err_to_ref(x1)
            rows.append(dict(method=tok, steps=n_steps, nfe=nfe, ms_per_sample=ms, err_ref=err, **m))
            save_grid(x1[:100], os.path.join(out, "grids", f"{tok.replace('@', '_grid')}_{n_steps:03d}.png"), nrow=10)
            finals[(tok, n_steps)] = x1[:10]
            r = rows[-1]
            print(f"{tok:14s} N={n_steps:4d} NFE={nfe:4d}  FID={r['fid']:8.3f}  IS={r['is']:.3f}  "
                  f"conf={r['conf']:.3f}  err_ref={err:.4f}  {ms:.2f} ms/sample")

    # ---- save tables
    keys = list(rows[0].keys())
    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump({"fid_floor": fid_floor, "ckpt": args.ckpt, "cfg_scale": args.cfg, "n": args.n,
                   "reference": f"rk4 x {args.ref_steps} steps on {rn} samples", "rows": rows}, f, indent=2)
    with open(os.path.join(out, "results.md"), "w") as f:
        cols = ["method", "steps", "nfe", "fid", "is", "conf"] + (["acc"] if cfg["cond"] else []) + ["err_ref", "ms_per_sample"]
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(f"{r[c]:.4g}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |\n")
        f.write(f"\nFID floor (real train subset vs test): {fid_floor:.3f}\n")

    # ---- plots
    plot_metrics(rows, args.methods, fid_floor, args.ref_steps, out)

    # visual comparison: same 10 noises, one row per N, one figure per solver
    for tok in args.methods:
        method, _ = parse_method(tok)
        fig, axes = plt.subplots(len(args.steps) + 1, 10, figsize=(10, 1.05 * (len(args.steps) + 1)))
        for i, n_steps in enumerate(args.steps + ["ref"]):
            imgs = x_ref[:10] if n_steps == "ref" else finals[(tok, n_steps)]
            for j in range(10):
                ax = axes[i, j]
                ax.imshow(to_unit_range(imgs[j, 0]).numpy(), cmap="gray", vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
            label = (f"RK4 x{args.ref_steps}\n(reference)" if n_steps == "ref"
                     else f"N={n_steps}\nNFE={n_steps * EVALS_PER_STEP[method]}")
            axes[i, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
        fig.suptitle(f"{tok}: same noise, increasing number of steps", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"compare_{tok.replace('@', '_grid')}.png"), dpi=150)
        plt.close(fig)

    print(f"\nresults -> {out}/results.md, metrics_vs_steps.png, compare_*.png, grids/")


if __name__ == "__main__":
    main()
