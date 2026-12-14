"""Build the comparison figures used in the report from saved results (no GPU needed).

Reads runs/fm_ot and runs/fm_vp: train_log.csv, steps_study/results.json,
time_grid/time_grid.json, diagnostics/diagnostics.json. Writes results/figures/*.png.

    python make_report_figures.py
"""
from __future__ import annotations

import csv
import json
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RUNS = {"fm_ot": "OT path (FM-OT)", "fm_vp": "Diffusion path (FM-VP)"}
LS = {"fm_ot": "-", "fm_vp": "--"}
SOLVER_C = {"euler": "C0", "midpoint": "C1", "rk4": "C2"}
OUT = "results/figures"


def load(path):
    with open(path) as f:
        return json.load(f)


def loss_curves():
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for r, name in RUNS.items():
        with open(f"runs/{r}/train_log.csv") as f:
            rows = list(csv.DictReader(f))
        s = np.array([int(x["step"]) for x in rows])
        l = np.array([float(x["loss"]) for x in rows])
        k = 10  # moving average over 10 log points (1000 iterations)
        sm = np.convolve(l, np.ones(k) / k, mode="valid")
        ax.plot(s, l, c="C0" if r == "fm_ot" else "C3", alpha=0.25, lw=0.8)
        ax.plot(s[k - 1:], sm, c="C0" if r == "fm_ot" else "C3", lw=1.8, label=name)
    ax.set_xlabel("training iteration")
    ax.set_ylabel("CFM loss (MSE on velocity)")
    ax.set_title("Training loss (light: every 100 it., dark: moving average)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/training_loss.png", dpi=150)
    plt.close(fig)


def ot_vs_vp():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    floor = None
    for r, name in RUNS.items():
        res = load(f"runs/{r}/steps_study/results.json")
        floor = res["fid_floor"]
        for m, c in SOLVER_C.items():
            rs = [x for x in res["rows"] if x["method"] == m]
            axes[0].plot([x["nfe"] for x in rs], [x["fid"] for x in rs], ls=LS[r], marker="o" if r == "fm_ot" else "s",
                         c=c, label=f"{m}, {name.split(' (')[0]}")
            axes[1].plot([x["nfe"] for x in rs], [x["err_ref"] for x in rs], ls=LS[r], marker="o" if r == "fm_ot" else "s",
                         c=c, label=f"{m}, {name.split(' (')[0]}")
        dp = [x for x in res["rows"] if x["method"] == "dopri5"][0]
        axes[0].scatter([dp["nfe"]], [dp["fid"]], marker="*", s=220, c="k" if r == "fm_ot" else "C3", zorder=5,
                        label=f"dopri5 {name.split(' (')[0]} (NFE {dp['nfe']})")
    axes[0].axhline(floor, ls=":", c="gray", label="real-data floor")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("FID (MNIST-classifier features, lower = better)")
    axes[0].set_title("Sample quality vs. compute")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("RMSE to RK4-512 reference")
    axes[1].set_title("Discretisation error vs. compute")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("NFE (network evaluations per sample)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("Solid = optimal-transport path, dashed = diffusion path (same network, same training budget)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/ot_vs_vp.png", dpi=150)
    plt.close(fig)


def stiffness():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for r, name in RUNS.items():
        d = load(f"runs/{r}/diagnostics/diagnostics.json")
        c = "C0" if r == "fm_ot" else "C3"
        axes[0].semilogy(d["dvdt"]["t"], d["dvdt"]["norm_dvdt"], c=c, label=name)
        axes[1].plot(d["dvdt"]["t_v"], d["dvdt"]["norm_v"], c=c, label=name)
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("mean ||dv/dt|| along trajectories")
    axes[0].set_title("How fast the velocity changes")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("mean ||v(x_t, t)||")
    axes[1].set_title("Speed along the trajectory")
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/velocity_along_t.png", dpi=150)
    plt.close(fig)


def time_grid():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    for ax, r in zip(axes, RUNS):
        d = load(f"runs/{r}/time_grid/time_grid.json")
        for m, mk in (("euler", "o"), ("midpoint", "s")):
            rows = [x for x in d["rows"] if x["method"] == m]
            ps = [x["grid_power"] for x in rows]
            for N_i, N in enumerate(rows[0]["steps"]):
                if N not in (8, 32):
                    continue
                ax.plot(range(len(ps)), [x["rmse"][N_i] for x in rows], marker=mk, c=SOLVER_C[m],
                        ls="-" if N == 8 else "--", label=f"{m}, N={N}")
        ax.set_xticks(range(len(ps)))
        ax.set_xticklabels([f"{p:g}" for p in ps])
        ax.axvline(ps.index(1.0), c="gray", lw=0.8)
        ax.set_yscale("log")
        ax.set_xlabel("grid power p   (<0: finer near t=0 (noise) · 1: uniform · >1: finer near t=1 (data))")
        ax.set_ylabel("RMSE to RK4-512")
        ax.set_title(RUNS[r])
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/time_grid.png", dpi=150)
    plt.close(fig)


def copy_existing():
    pairs = {
        "results/fm_ot_samples.png": "samples_ot.png",
        "results/fm_vp_samples.png": "samples_vp.png",
        "runs/fm_ot/steps_study/compare_euler.png": "steps_grid_euler_ot.png",
        "runs/fm_ot/steps_study/compare_midpoint.png": "steps_grid_midpoint_ot.png",
        "runs/fm_ot/steps_study/compare_rk4.png": "steps_grid_rk4_ot.png",
        "runs/fm_vp/steps_study/compare_euler.png": "steps_grid_euler_vp.png",
        "runs/fm_ot/steps_study/metrics_vs_steps.png": "metrics_vs_steps_ot.png",
        "runs/fm_vp/steps_study/metrics_vs_steps.png": "metrics_vs_steps_vp.png",
        "runs/fm_ot/trajectories.png": "trajectories_ot.png",
        "runs/fm_vp/trajectories.png": "trajectories_vp.png",
        "runs/fm_ot/diagnostics/solver_diagnostics.png": "solver_diagnostics_ot.png",
        "results/toy_2d/toy_2d.png": "toy_2d.png",
    }
    for src, dst in pairs.items():
        if os.path.exists(src):
            shutil.copy(src, f"{OUT}/{dst}")
        else:
            print("missing", src)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    loss_curves()
    ot_vs_vp()
    stiffness()
    time_grid()
    copy_existing()
    print(f"figures in {OUT}/:", sorted(os.listdir(OUT)))
