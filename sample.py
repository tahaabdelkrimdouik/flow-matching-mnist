"""Generate digits with a trained model.

    python sample.py --ckpt runs/fm_ot/ckpt.pt --steps 20 --method midpoint
    python sample.py --ckpt runs/fm_ot_cond/ckpt.pt --digit 7 --cfg 2.0
    python sample.py --ckpt runs/fm_ot/ckpt.pt --method dopri5          # adaptive solver
"""
from __future__ import annotations

import argparse
import os

import torch

from fmnist.flow import ADAPTIVE_METHODS, FIXED_METHODS, sample
from fmnist.utils import get_device, load_checkpoint, save_grid, set_seed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--method", choices=FIXED_METHODS + ADAPTIVE_METHODS, default="midpoint")
    p.add_argument("--digit", type=int, default=None, help="conditional models: generate only this digit")
    p.add_argument("--cfg", type=float, default=1.0, help="classifier-free guidance scale (cond. models)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    dev = get_device(args.device)
    set_seed(args.seed)
    model, cfg = load_checkpoint(args.ckpt, dev)
    x0 = torch.randn(args.n, 1, 28, 28, device=dev)
    y = None
    if cfg["cond"]:
        y = (torch.full((args.n,), args.digit) if args.digit is not None
             else torch.arange(10).repeat(args.n // 10 + 1)[: args.n]).to(dev)  # each grid row = digits 0..9

    x1, nfe = sample(model, x0, steps=args.steps, method=args.method, y=y, cfg_scale=args.cfg)
    out = args.out or os.path.join(
        os.path.dirname(args.ckpt), f"sample_{args.method}_{args.steps if args.method in FIXED_METHODS else 'adaptive'}.png"
    )
    save_grid(x1, out, nrow=10)
    print(f"saved {out}  (NFE = {nfe})")


if __name__ == "__main__":
    main()
