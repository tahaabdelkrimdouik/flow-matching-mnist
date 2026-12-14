"""Per-sample view of the discretisation error.

The study reports one RMSE over all samples. Here we look at its distribution:
median / 90th percentile / max of the per-sample RMSE to the RK4-512 reference,
and the "digit flip" rate: how often the classifier gives the N-step sample a
different digit than the reference sample from the same noise.
Also checks the 1-step prediction: with the OT path, v(x0, 0) = E[x1] - x0,
so one Euler step should land on the mean MNIST image for every noise.

    python analyze_errors.py --ckpt runs/fm_ot/ckpt.pt
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from fmnist.data import load_mnist, to_model_range, to_unit_range
from fmnist.flow import sample
from fmnist.metrics import load_classifier
from fmnist.utils import get_device, load_checkpoint

CONFIGS = [("euler", 1), ("euler", 8), ("euler", 32), ("euler", 64),
           ("midpoint", 1), ("midpoint", 8), ("midpoint", 32), ("midpoint", 64),
           ("rk4", 1), ("rk4", 8), ("rk4", 32), ("rk4", 64)]


@torch.no_grad()
def gen(model, x0, steps, method, batch, dev):
    return torch.cat([sample(model, x0[i:i + batch].to(dev), steps=steps, method=method)[0].cpu()
                      for i in range(0, len(x0), batch)])


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--classifier", default="checkpoints/mnist_classifier.pt")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    dev = get_device(args.device)
    model, cfg = load_checkpoint(args.ckpt, dev)
    clf = load_classifier(args.classifier, dev)
    # same noise as study_steps.py (seed 0, first n of 2000)
    x0 = torch.randn(2000, 1, 28, 28, generator=torch.Generator().manual_seed(0))[: args.n]
    ref = gen(model, x0, 512, "rk4", args.batch, dev)
    lab = lambda x: clf(to_unit_range(x.to(dev))).argmax(1).cpu()  # noqa: E731
    ref_lab = lab(ref)
    xtr, _ = load_mnist("train")
    mean_img = to_model_range(xtr).mean(0, keepdim=True)

    rows = []
    for m, n in CONFIGS:
        x = gen(model, x0, n, m, args.batch, dev)
        per = (x - ref).pow(2).flatten(1).mean(1).sqrt()
        q = torch.quantile(per, torch.tensor([0.5, 0.9]))
        flips = (lab(x) != ref_lab).float()
        row = {"method": m, "steps": n, "rmse_all": (x - ref).pow(2).mean().sqrt().item(),
               "median": q[0].item(), "p90": q[1].item(), "max": per.max().item(),
               "flip_rate": flips.mean().item(),
               "rmse_all_without_flips": (x - ref)[flips == 0].pow(2).mean().sqrt().item() if (flips == 0).any() else None}
        if n == 1:
            row["rmse_to_mean_image"] = (x - mean_img).pow(2).mean().sqrt().item()
            row["spread_between_samples"] = x.std(0).mean().item()
            row["majority_label"] = int(lab(x).mode().values)
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    out = os.path.join(os.path.dirname(args.ckpt), "error_analysis")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "error_analysis.json"), "w") as f:
        json.dump({"scheduler": cfg["scheduler"], "n": args.n, "reference": "rk4 x 512", "rows": rows}, f, indent=2)
    with open(os.path.join(out, "error_analysis.md"), "w") as f:
        f.write(f"Per-sample error vs RK4-512 ({cfg['scheduler']} model, {args.n} samples)\n\n")
        f.write("| method | N | RMSE (all) | median | 90th pct | max | digit flips | RMSE w/o flips |\n|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            wo = r["rmse_all_without_flips"]
            f.write(f"| {r['method']} | {r['steps']} | {r['rmse_all']:.4f} | {r['median']:.4f} | {r['p90']:.4f} | "
                    f"{r['max']:.3f} | {100 * r['flip_rate']:.1f}% | {wo if wo is None else f'{wo:.4f}'} |\n")
        for r in rows:
            if r["steps"] == 1:
                f.write(f"\n{r['method']} N=1: RMSE to the MNIST mean image {r['rmse_to_mean_image']:.4f}, "
                        f"pixel std between samples {r['spread_between_samples']:.4f}, majority digit {r['majority_label']}")
        f.write(f"\n\nFor scale: pixel std of the noise is 1.0; MNIST pixels span [-1, 1].\n")
    print(f"saved {out}/error_analysis.md")


if __name__ == "__main__":
    main()
