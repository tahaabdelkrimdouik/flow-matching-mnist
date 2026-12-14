"""A compact time-conditioned U-Net that parameterises the velocity field v_theta(x, t [, y]).

Input : x_t  [B,1,28,28]   (a point on the path between noise and data)
        t    [B] or scalar  (time in [0,1])
        y    [B] optional   (digit label, index `num_classes` = "no label" for CFG)
Output: v    [B,1,28,28]   (predicted velocity dx/dt at (x_t, t))

Resolutions: 28 -> 14 -> 7 (self-attention at 7x7 and in the bottleneck).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(32 if c % 32 == 0 else 8, c)


def _zero(m: nn.Module) -> nn.Module:
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int, scale: float = 1000.0):
        super().__init__()
        self.dim, self.scale = dim, scale

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = self.scale * t.float()[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class SelfAttention(nn.Module):
    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.norm = _norm(c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = _zero(nn.Conv2d(c, c, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).unbind(1)
        out = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, emb_dim: int, dropout: float, attn: bool = False):
        super().__init__()
        self.n1 = _norm(cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * cout)  # scale & shift (FiLM)
        self.n2 = _norm(cout)
        self.drop = nn.Dropout(dropout)
        self.c2 = _zero(nn.Conv2d(cout, cout, 3, padding=1))
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.attn = SelfAttention(cout) if attn else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + scale) + shift
        h = self.c2(self.drop(F.silu(h)))
        return self.attn(h + self.skip(x))


class Downsample(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(
        self,
        in_ch: int = 1,
        base: int = 64,
        mults: tuple[int, ...] = (1, 2, 2),
        num_res: int = 2,
        attn_res: tuple[int, ...] = (7,),
        dropout: float = 0.1,
        num_classes: int | None = None,
        img_size: int = 28,
    ):
        super().__init__()
        emb_dim = 4 * base
        self.num_classes = num_classes
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(base), nn.Linear(base, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim)
        )
        # +1 entry: the "null" label used for classifier-free guidance
        self.class_emb = nn.Embedding(num_classes + 1, emb_dim) if num_classes else None

        self.inc = nn.Conv2d(in_ch, base, 3, padding=1)
        self.down = nn.ModuleList()
        skips, ch, res = [base], base, img_size
        for i, m in enumerate(mults):
            for _ in range(num_res):
                self.down.append(ResBlock(ch, base * m, emb_dim, dropout, attn=res in attn_res))
                ch = base * m
                skips.append(ch)
            if i != len(mults) - 1:
                self.down.append(Downsample(ch))
                skips.append(ch)
                res //= 2

        self.mid = nn.ModuleList(
            [ResBlock(ch, ch, emb_dim, dropout, attn=True), ResBlock(ch, ch, emb_dim, dropout)]
        )

        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(num_res + 1):
                self.up.append(ResBlock(ch + skips.pop(), base * m, emb_dim, dropout, attn=res in attn_res))
                ch = base * m
            if i != 0:
                self.up.append(Upsample(ch))
                res *= 2

        self.out = nn.Sequential(_norm(ch), nn.SiLU(), _zero(nn.Conv2d(ch, in_ch, 3, padding=1)))

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        if not torch.is_tensor(t):
            t = torch.tensor(t, device=x.device)
        if t.ndim == 0:
            t = t.expand(x.shape[0])
        emb = self.time_mlp(t)
        if self.class_emb is not None:
            if y is None:  # unconditional call on a conditional model -> null label
                y = torch.full((x.shape[0],), self.num_classes, device=x.device, dtype=torch.long)
            emb = emb + self.class_emb(y)

        h = self.inc(x)
        hs = [h]
        for blk in self.down:
            h = blk(h) if isinstance(blk, Downsample) else blk(h, emb)
            hs.append(h)
        for blk in self.mid:
            h = blk(h, emb)
        for blk in self.up:
            if isinstance(blk, Upsample):
                h = blk(h)
            else:
                h = blk(torch.cat([h, hs.pop()], dim=1), emb)
        return self.out(h)
