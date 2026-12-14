"""Main experiment: N = 10, 25, 50, 100 integration steps with one fixed solver.

Uses fmnist.flow.sample and fmnist.metrics. For fairness, every N uses
the same checkpoint, the same solver, the same noise x0 (seeded), the same conversion and the same machine.

Timing: generation runs in batches. Each batch is timed separately, so we get n/batch repeated
measurements per N (mean ± std). The time covers the ODE solve only (no metrics, no disk I/O).

Runs on the CPU (about 45 min on a laptop). The published results are in steps_10_25_50_100/;
new runs go to runs/steps_experiment/ so that they never overwrite them.

    python run_steps_experiment.py --ckpt checkpoints/fm_ot.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from fmnist.data import load_mnist, to_model_range, to_unit_range  # noqa: E402
from fmnist.flow import EVALS_PER_STEP, sample  # noqa: E402
from fmnist.metrics import classifier_outputs, evaluate_samples, frechet_distance, gaussian_stats, load_classifier  # noqa: E402
from fmnist.utils import get_device, load_checkpoint, save_grid  # noqa: E402


def generate(model, x0_all, steps, method, batch):
    outs, times = [], []
    for i in range(0, x0_all.shape[0], batch):
        t0 = time.perf_counter()
        x1, nfe = sample(model, x0_all[i : i + batch], steps=steps, method=method)
        times.append(time.perf_counter() - t0)
        outs.append(x1)
    return torch.cat(outs), nfe, times


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/fm_ot.pt")
    p.add_argument("--classifier", default="checkpoints/mnist_classifier.pt")
    p.add_argument("--steps", type=int, nargs="+", default=[10, 25, 50, 100])
    p.add_argument("--method", default="euler")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--ref-steps", type=int, default=128, help="RK4 steps of the reference solution")
    p.add_argument("--ref-n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/steps_experiment")
    args = p.parse_args()

    dev = get_device("cpu")
    torch.set_grad_enabled(False)
    os.makedirs(os.path.join(args.out, "grids"), exist_ok=True)
    model, cfg = load_checkpoint(args.ckpt, dev)
    clf = load_classifier(args.classifier, dev)
    assert not cfg["cond"], "this driver is for the unconditional model"

    g = torch.Generator().manual_seed(args.seed)  # same noise for every N
    x0_all = torch.randn(args.n, 1, 28, 28, generator=g)

    xte, _ = load_mnist("test")
    _, f_test = classifier_outputs(clf, to_model_range(xte))
    real_stats = gaussian_stats(f_test)
    xtr, _ = load_mnist("train")
    _, f_tr = classifier_outputs(clf, to_model_range(xtr[: args.n]))
    fid_floor = frechet_distance(*gaussian_stats(f_tr), *real_stats)
    print(f"FID floor (train subset vs test, n={args.n}) = {fid_floor:.2f}", flush=True)

    rn = min(args.ref_n, args.n)
    x_ref, _, _ = generate(model, x0_all[:rn], args.ref_steps, "rk4", args.batch)
    print(f"reference RK4 x {args.ref_steps} on {rn} samples done", flush=True)

    rows, finals = [], {}
    for n_steps in args.steps:
        x1, nfe, times = generate(model, x0_all, n_steps, args.method, args.batch)
        assert torch.isfinite(x1).all()
        ms = np.array(times) * 1000 / args.batch
        m = evaluate_samples(clf, x1, real_stats)
        err = (x1[:rn] - x_ref).pow(2).mean().sqrt().item()
        rows.append(dict(method=args.method, steps=n_steps, nfe=nfe, ms_per_sample_mean=ms.mean(),
                         ms_per_sample_std=ms.std(ddof=1) if len(ms) > 1 else 0.0, timing_repeats=len(ms),
                         fid=m["fid"], is_=m["is"], conf=m["conf"], class_entropy=m["class_entropy"], err_ref=err))
        save_grid(x1[:100], os.path.join(args.out, "grids", f"{args.method}_{n_steps:03d}.png"), nrow=10)
        finals[n_steps] = x1[:10]
        r = rows[-1]
        print(f"N={n_steps:3d} NFE={nfe:3d} FID={r['fid']:.2f} IS={r['is_']:.3f} conf={r['conf']:.4f} "
              f"err_ref={err:.4f} {r['ms_per_sample_mean']:.2f}±{r['ms_per_sample_std']:.2f} ms/sample", flush=True)

    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = dict(ckpt=args.ckpt, method=args.method, n=args.n, batch=args.batch, seed=args.seed, fid_floor=fid_floor,
                reference=f"rk4 x {args.ref_steps} steps on {rn} samples", device=str(dev),
                cpu=platform.processor(), torch=torch.__version__, threads=torch.get_num_threads(),
                timing="wall clock per batch (time.perf_counter), ODE solve only; mean/std over batches")
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({**meta, "rows": rows}, f, indent=2)

    # same 10 noises, one row per N, plus the reference
    labels = args.steps + ["ref"]
    fig, axes = plt.subplots(len(labels), 10, figsize=(10, 1.1 * len(labels)))
    for i, n_steps in enumerate(labels):
        imgs = x_ref[:10] if n_steps == "ref" else finals[n_steps]
        for j in range(10):
            axes[i, j].imshow(to_unit_range(imgs[j, 0]).numpy(), cmap="gray", vmin=0, vmax=1)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        lab = f"RK4 x{args.ref_steps}\n(ref)" if n_steps == "ref" else f"N={n_steps}\nNFE={n_steps * EVALS_PER_STEP[args.method]}"
        axes[i, 0].set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=8)
    fig.suptitle(f"{args.method}: same noise, N = {', '.join(map(str, args.steps))}", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"compare_{args.method}.png"), dpi=150)
    plt.close(fig)

    st = [r["steps"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(st, [r["fid"] for r in rows], "o-")
    ax[0].axhline(fid_floor, ls=":", c="gray", label="real-data floor")
    ax[0].set_ylabel("FID (MNIST-classifier features)")
    ax[0].legend()
    ax[1].plot(st, [r["err_ref"] for r in rows], "o-")
    ax[1].set_ylabel(f"RMSE to RK4-{args.ref_steps} reference")
    ax[2].errorbar(st, [r["ms_per_sample_mean"] for r in rows], yerr=[r["ms_per_sample_std"] for r in rows], fmt="o-", capsize=3)
    ax[2].set_ylabel("ms / sample (CPU)")
    for a in ax:
        a.set_xlabel("integration steps N")
        a.grid(alpha=0.3)
    fig.suptitle(f"{args.method}, {args.n} samples, same noise")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "quality_and_time_vs_steps.png"), dpi=150)
    plt.close(fig)
    print(f"done -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
