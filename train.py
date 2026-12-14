"""Train a Flow Matching model on MNIST.

    python train.py --out runs/fm_ot                 # unconditional, OT path
    python train.py --out runs/fm_ot_cond --cond     # class-conditional (+CFG)
    python train.py --out runs/fm_vp --scheduler vp  # diffusion (VP) path, for comparison
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import torch

from fmnist.data import InfiniteBatches, load_mnist
from fmnist.flow import SCHEDULERS, build_path, fm_loss, sample
from fmnist.unet import UNet
from fmnist.utils import EMA, get_device, model_kwargs, save_grid, set_seed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/fm_ot")
    p.add_argument("--scheduler", choices=list(SCHEDULERS), default="cond_ot")
    p.add_argument("--cond", action="store_true", help="condition on the digit label")
    p.add_argument("--p-uncond", type=float, default=0.1, help="label dropout prob. (enables CFG)")
    p.add_argument("--iters", type=int, default=12_000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--ema", type=float, default=0.9995)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--mults", type=int, nargs="+", default=[1, 2, 2])
    p.add_argument("--num-res", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--sample-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def save_ckpt(path, model, ema, opt, step, args):
    torch.save(
        {"model": model.state_dict(), "ema": ema.model.state_dict(), "opt": opt.state_dict(),
         "step": step, "config": vars(args)},
        path,
    )


def main():
    args = parse_args()
    set_seed(args.seed)
    dev = get_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    images, labels = load_mnist("train")
    batches = InfiniteBatches(images, labels, args.batch, dev)
    path = build_path(args.scheduler)
    # the VP scheduler has a singular derivative at t=1, keep t slightly below
    t_max = 1.0 - 1e-5 if args.scheduler == "vp" else 1.0

    model = UNet(**model_kwargs(vars(args))).to(dev)
    ema = EMA(model, args.ema)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    print(f"device={dev}  params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    step = 0
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(ck["model"])
        ema.model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        sched.last_epoch = step
        # fresh random stream (do not replay the step-0 noise/time draws) and approximate epoch counter
        set_seed(args.seed + step)
        batches.epoch = step * args.batch // images.shape[0]
        print(f"resumed from step {step}")

    # fixed noise / labels so the periodic sample grids are comparable over training
    g = torch.Generator().manual_seed(1234)
    fixed_x0 = torch.randn(100, 1, 28, 28, generator=g).to(dev)
    fixed_y = torch.arange(10).repeat_interleave(10).to(dev) if args.cond else None

    # new run: start a fresh log; resume: keep appending to the existing one
    log_f = open(os.path.join(args.out, "train_log.csv"), "w" if step == 0 else "a", newline="")
    log = csv.writer(log_f)
    if step == 0:
        log.writerow(["step", "loss", "lr", "epoch", "sec"])

    model.train()
    t0, run_loss = time.time(), 0.0
    while step < args.iters:
        x1, y = next(batches)
        if args.cond:
            drop = torch.rand(y.shape[0], device=dev) < args.p_uncond
            y = torch.where(drop, torch.full_like(y, 10), y)  # 10 = null label
        else:
            y = None
        loss = fm_loss(model, path, x1, y, t_max=t_max)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model)
        step += 1
        run_loss += loss.item()

        if step % args.log_every == 0:
            avg = run_loss / args.log_every
            el = time.time() - t0
            log.writerow([step, f"{avg:.5f}", f"{sched.get_last_lr()[0]:.2e}", batches.epoch, f"{el:.1f}"])
            log_f.flush()
            print(f"step {step:6d} | loss {avg:.4f} | epoch {batches.epoch} | {el:.0f}s")
            run_loss = 0.0

        if step % args.sample_every == 0 or step == args.iters:
            xs, _ = sample(ema.model, fixed_x0, steps=20, method="midpoint", y=fixed_y)
            save_grid(xs, os.path.join(args.out, "samples", f"step_{step:06d}.png"), nrow=10)

        if step % args.save_every == 0 or step == args.iters:
            save_ckpt(ckpt_path, model, ema, opt, step, args)

    log_f.close()
    print(f"done. checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
