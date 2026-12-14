"""Flow Matching core: probability path, training loss and ODE sampling.

Convention (same as the paper and `facebookresearch/flow_matching`):
    t = 0  ->  x_0 ~ N(0, I)          (noise)
    t = 1  ->  x_1 ~ q(x)             (data)

Conditional OT path (paper eq. 20-23, with sigma_min = 0):
    x_t        = t * x_1 + (1 - t) * x_0
    u_t(x|x_1) = d x_t / dt = x_1 - x_0

CFM loss (paper eq. 9):
    L(theta) = E_{t, x_0, x_1} || v_theta(x_t, t) - (x_1 - x_0) ||^2

Sampling: integrate dx/dt = v_theta(x, t) from t=0 to t=1 with an ODE solver.
The number of integration steps N (and the solver order) is what
`study_steps.py` varies.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from flow_matching.path import AffineProbPath
from flow_matching.path.scheduler import CondOTScheduler, CosineScheduler, VPScheduler
from flow_matching.solver import ODESolver
from flow_matching.utils import ModelWrapper

# network evaluations per integration step for each fixed-step torchdiffeq method
EVALS_PER_STEP = {"euler": 1, "midpoint": 2, "heun3": 3, "rk4": 4}
FIXED_METHODS = tuple(EVALS_PER_STEP)
ADAPTIVE_METHODS = ("dopri5", "dopri8", "bosh3")

SCHEDULERS = {
    "cond_ot": CondOTScheduler,  # FM-OT: straight lines (the paper's main proposal)
    "vp": VPScheduler,  # FM w/ diffusion (variance preserving) path
    "cosine": CosineScheduler,
}


def build_path(scheduler: str = "cond_ot") -> AffineProbPath:
    return AffineProbPath(scheduler=SCHEDULERS[scheduler]())


def fm_loss(
    model: nn.Module,
    path: AffineProbPath,
    x1: torch.Tensor,
    y: torch.Tensor | None = None,
    t_max: float = 1.0,
) -> torch.Tensor:
    """Conditional Flow Matching loss for one batch of data x1."""
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], device=x1.device) * t_max
    ps = path.sample(x_0=x0, x_1=x1, t=t)  # ps.x_t, ps.dx_t (= target velocity)
    v = model(ps.x_t, ps.t, y)
    return (v - ps.dx_t).pow(2).mean()


class VelocityField(ModelWrapper):
    """Wraps the U-Net for the ODE solver.

    * counts network function evaluations (NFE),
    * optionally applies classifier-free guidance (CFG):
          v = v_uncond + w * (v_cond - v_uncond)      (w = 1 -> plain conditional)
      The two branches are computed in one batched forward pass (counted as 1 NFE).
    """

    def __init__(self, model: nn.Module, y: torch.Tensor | None = None, cfg_scale: float = 1.0):
        super().__init__(model)
        self.y = y
        self.cfg_scale = cfg_scale
        self.nfe = 0

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        self.nfe += 1
        t = t.expand(x.shape[0]) if t.ndim == 0 else t
        if self.y is None or self.cfg_scale == 1.0:
            return self.model(x, t, self.y)
        null = torch.full_like(self.y, self.model.num_classes)
        v_c, v_u = self.model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([self.y, null])).chunk(2)
        return v_u + self.cfg_scale * (v_c - v_u)


@torch.no_grad()
def sample(
    model: nn.Module,
    x0: torch.Tensor,
    steps: int = 50,
    method: str = "midpoint",
    y: torch.Tensor | None = None,
    cfg_scale: float = 1.0,
    return_intermediates: bool = False,
    t_eval: torch.Tensor | None = None,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    grid_power: float = 1.0,
) -> tuple[torch.Tensor, int]:
    """Integrate the learned ODE from noise x0 (t=0) to data (t=1).

    Fixed-step methods use exactly `steps` steps on the time grid
        t_k = 1 - (1 - k/N) ** grid_power,   k = 0..N
    grid_power = 1 gives uniform steps; grid_power > 1 makes the steps smaller
    near t = 1, where the learned velocity changes fastest (see diagnose_solver.py).
    (step_size=None so torchdiffeq steps exactly on that grid.)
    Adaptive methods ignore `steps` and pick their own step sizes (atol/rtol).

    Returns (x_1 or trajectory [T,B,...], NFE).
    """
    vf = VelocityField(model, y=y, cfg_scale=cfg_scale)
    solver = ODESolver(velocity_model=vf)
    dev = x0.device
    if method in FIXED_METHODS:
        u = torch.linspace(0.0, 1.0, steps + 1, device=dev)
        if grid_power == 1.0:
            grid = u
        elif grid_power > 0.0:  # p > 1: smaller steps near t = 1 (p in (0,1): larger)
            grid = 1.0 - (1.0 - u) ** grid_power
        elif grid_power < 0.0:  # smaller steps near t = 0: t_k = (k/N) ** |grid_power|
            grid = u ** (-grid_power)
        else:
            raise ValueError("grid_power must be nonzero")
        if not bool((grid[1:] > grid[:-1]).all()):
            raise ValueError(f"time grid (steps={steps}, grid_power={grid_power}) is not strictly increasing "
                             "in float32; use fewer steps or a milder grid_power")
        out = solver.sample(
            x_init=x0, step_size=None, method=method, time_grid=grid,
            return_intermediates=return_intermediates,
        )
    elif method in ADAPTIVE_METHODS:
        # called through torchdiffeq directly so we can force float32
        # (Apple-GPU "mps" tensors do not support float64, torchdiffeq's default for adaptive solvers)
        from torchdiffeq import odeint

        grid = t_eval.to(dev) if t_eval is not None else torch.tensor([0.0, 1.0], device=dev)
        sol = odeint(lambda t, x: vf(x=x, t=t), x0, grid, method=method, atol=atol, rtol=rtol,
                     options={"dtype": torch.float32})
        out = sol if return_intermediates else sol[-1]
    else:
        raise ValueError(f"unknown method {method!r}")
    return out, vf.nfe
