"""Write a light checkpoint (EMA weights + config only) for sharing.

    python export_weights.py runs/fm_ot/ckpt.pt checkpoints/fm_ot.pt

The result loads with fmnist.utils.load_checkpoint like a full checkpoint,
so every evaluation script accepts it via --ckpt.
"""
import os
import sys

import torch


def main(src: str, dst: str) -> None:
    ck = torch.load(src, map_location="cpu")
    light = {"ema": ck["ema"], "config": ck["config"], "step": ck["step"]}
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    torch.save(light, dst)
    print(f"{dst}: {os.path.getsize(dst) / 1e6:.1f} MB (step {ck['step']})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
