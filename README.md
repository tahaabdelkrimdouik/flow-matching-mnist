# Flow Matching on MNIST: digit generation and the number of integration steps

This project reproduces the central idea of **Flow Matching for Generative Modeling**
(Lipman, Chen, Ben-Hamu, Nickel, Le, ICLR 2023, [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)) on the
[MNIST](https://huggingface.co/datasets/ylecun/mnist) dataset. It uses Meta's
[`flow_matching`](https://github.com/facebookresearch/flow_matching) library for the probability paths and the ODE solver.

**Objectives (supervisor: D. Fourer):**
1. Generate handwritten digits.
2. Generate samples and study the effect of the number of integration steps.

The full write-up is in [REPORT_FINAL.pdf](REPORT_FINAL.pdf). A beginner-friendly visual explanation of the paper is in [docs/flow-matching-explained.html](docs/flow-matching-explained.html) (open it in a browser).

![samples](results/figures/samples_ot.png)

## The idea in four lines

* Start from pure noise `x0 ~ N(0, I)` and end at a real digit `x1`.
* Choose a simple path between the two. The OT path used here is a straight line, `x_t = (1 - t) x0 + t x1`, whose velocity is `x1 - x0`.
* Train a U-Net `v_θ(x_t, t)` to predict that velocity. This is the Conditional Flow Matching loss, a plain regression with no simulation during training.
* To generate, solve the ODE `dx/dt = v_θ(x, t)` from t = 0 to t = 1 with a numerical solver. **The number of integration steps N** sets the cost (network evaluations, NFE) and the quality of the result. Studying that trade-off is the second objective.

## Main experiment: 10, 25, 50 and 100 steps

Same OT model, same solver (Euler, one network evaluation per step), same 2000 noise images, same machine (Intel laptop CPU). Only the number of steps N changes.

| N | FID (lower is better) | IS (max 10) | error vs. fine reference | time per image (ms) |
|---:|---:|---:|---:|---:|
| 10 | 50.3 | 8.92 | 0.158 | 68 ± 3 |
| 25 | 28.6 | 9.17 | 0.093 | 197 ± 10 |
| 50 | 24.8 | 9.26 | 0.064 | 394 ± 47 |
| 100 | 23.4 | 9.25 | 0.031 | 760 ± 122 |

Time grows in proportion to N, while quality improves quickly and then levels off: **25 to 50 Euler steps is the best compromise** for this model. Times are the mean ± standard deviation over 8 batches of 250 images; the machine was not fully idle. Raw results are in [steps_10_25_50_100/](steps_10_25_50_100/).

![quality and time](steps_10_25_50_100/quality_and_time_vs_steps.png)

```bash
python run_steps_experiment.py --ckpt checkpoints/fm_ot.pt    # about 45 min on a laptop CPU
```

**Three trainings, same pattern.** The OT model was retrained with two other seeds. Mean FID ± standard deviation over the three models: 49.1 ± 4.4 (N = 10), 27.1 ± 2.9 (25), 22.9 ± 2.5 (50) and 21.4 ± 2.5 (100). The raw results are in the `seed-study` branch. The VP model was trained once.

## Key results: solvers and paths

The table below uses 2000 samples per setting, with the same noise for every setting.

| solver | NFE | FID, OT path | FID, diffusion (VP) path |
|---|---|---|---|
| Euler, 1 step | 1 | 5666 (every sample is the "mean digit") | 24350 |
| Euler, 8 steps | 8 | 66.3 | 265.1 |
| Midpoint, 4 steps | 8 | **37.3** | 134.4 |
| Midpoint, 8 steps | 16 | 24.8 | 32.5 |
| RK4, 8 steps | 32 | 26.0 | 27.2 |
| dopri5 (adaptive, tol 1e-5) | 188 / 308 | 22.5 | 22.8 |

The FID is computed on features from an MNIST classifier, so it is **not** comparable to the paper's Inception FID. Real training images score about 6 on average (4 to 10 over 40 random subsets of 2000). The dotted line in the figures is one such subset (7.8).

* Quality saturates at about 16–32 NFE. Past that point, extra steps change the images but not their statistics.
* With the OT path, the adaptive solver needs **61 % of the NFE** of the diffusion path (188 vs 308). The paper reports "roughly 60 %".
* OT trajectories are almost straight (mean path length / chord = 1.02 vs 1.12 for VP). This is why few steps work well.
* With one Euler step, every noise maps to the same blurry average digit. The OT velocity at t = 0 is `E[x1] - x0`, which explains this exactly.
* Measured over all images, convergence orders fall below textbook values (Euler 0.83, midpoint 1.47, RK4 2.28). A few samples that change digit dominate this average: for the median image, Euler has order 0.98, as theory predicts, and midpoint 1.4. The learned velocity also changes very fast near t = 1 (‖dv/dt‖ is about 50× its mid-path value), which may explain part of the remaining gap.
* With few steps the solver changes *which* digit a given noise becomes: at 8 steps, 18 % of Euler samples end on a different digit than the reference solution (RK4, 512 steps). The occasional bump in the error curves at high N comes from 1–2 such samples out of 500; the median error falls monotonically.
* Packing the steps near t = 0 (noise side, grid power p = −1.5) cuts the OT error by 5–47 % at equal cost, depending on the solver and N. Packing them near t = 1 makes it worse.

![metrics](results/figures/metrics_vs_steps_ot.png)

## Setup

```bash
python -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\python.exe` in place of `.venv/bin/python` in every command. `run_all.sh` needs Git Bash there.

The code runs on CUDA, Apple MPS or CPU, and picks the device automatically. On first use, MNIST is downloaded from Hugging Face and cached in `data/`.

## Reproduce everything

```bash
PYTHON=.venv/bin/python bash run_all.sh
```

This runs the following, in order:
1. The MNIST classifier used for the metrics.
2. Training of the two flow models (OT and VP path).
3. For each model: samples, the step study, the time-grid study, solver diagnostics, trajectory plots and the per-sample error analysis.
4. The 2-D toy example, then collection of the figures into `results/figures/`.

It takes about 3.5 h on an Apple M-series laptop (each model trains in about 61 min). On a CUDA GPU it should be much faster.

To skip training and re-run only the evaluation:

```bash
PYTHON=.venv/bin/python bash run_all.sh eval
```

The trained weights (EMA, 7 MB each) are in `checkpoints/`. To sample from them without training:

```bash
.venv/bin/python sample.py --ckpt checkpoints/fm_ot.pt --steps 20 --method midpoint --out my_samples.png
```

## Repository layout

| path | content |
|---|---|
| `fmnist/data.py` | MNIST loading from Hugging Face, scaling to [-1, 1], infinite shuffled batches |
| `fmnist/unet.py` | small U-Net (1.74 M parameters) with sinusoidal time embedding and attention at 7×7 |
| `fmnist/flow.py` | probability paths (`AffineProbPath` with OT / VP / cosine schedulers), the CFM loss, the sampler with NFE counting and non-uniform time grids |
| `fmnist/metrics.py` | MNIST classifier, classifier-feature FID, Inception-style score |
| `fmnist/utils.py` | device choice, EMA, checkpoints, image grids |
| `train.py` | trains a flow model (`--scheduler cond_ot` or `vp`) |
| `train_classifier.py` | trains the evaluation classifier (99.55 % test accuracy) |
| `sample.py` | draws a grid of samples |
| `run_steps_experiment.py` | **main experiment**: quality, error and time for N = 10, 25, 50, 100 (Euler) |
| `steps_10_25_50_100/` | published results of the main experiment |
| `study_steps.py` | second study: quality and error vs. number of steps (1 to 64), for several solvers |
| `study_time_grid.py` | uniform vs. non-uniform placement of the steps |
| `diagnose_solver.py` | reference-solution check, observed convergence order, ‖dv/dt‖ along t |
| `analyze_errors.py` | per-sample error distribution and "digit flips" |
| `visualize_trajectories.py` | x_t along the ODE and trajectory straightness |
| `toy_2d.py` | the same method on a 2-D "two moons" dataset |
| `make_report_figures.py` | gathers the figures used by the report |
| `runs/` | per-model outputs (logs, tables, figures) |
| `results/figures/` | figures used in the report |

## Use of AI

We used Claude Code (Anthropic) as an assistant. It helped us to organise the steps of the work, to understand the paper, some of its mathematical formulas and Meta's `flow_matching` repository, and to find solutions when we were blocked. It did not write the whole code, but it contributed to parts of it, including `run_steps_experiment.py`. It also helped to check the implementation and to draft the documentation, the report and the slides.

## References

* Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le. *Flow Matching for Generative Modeling.* ICLR 2023. https://arxiv.org/abs/2210.02747
* Y. Lipman et al. *Flow Matching Guide and Code.* 2024. https://arxiv.org/abs/2412.06264, library: https://github.com/facebookresearch/flow_matching
* Y. LeCun, C. Cortes, C. J. C. Burges. The MNIST database. https://huggingface.co/datasets/ylecun/mnist
