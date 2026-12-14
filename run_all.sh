#!/usr/bin/env bash
# Reproduces every result of the report, in order.
# ~3.5 h on an Apple M-series laptop GPU, well under 1 h on a CUDA GPU.
#   PYTHON=.venv/bin/python bash run_all.sh            # everything
#   PYTHON=.venv/bin/python bash run_all.sh eval       # skip training, re-run evaluation only
set -euo pipefail
PY=${PYTHON:-python}
STEPS="1 2 4 8 16 32 64"
MODE=${1:-all}

if [ "$MODE" = "all" ]; then
  echo "== 1. MNIST classifier (feature extractor for FID / accuracy)"
  $PY train_classifier.py
  echo "== 2. train Flow Matching models: OT path (paper's proposal) and diffusion/VP path"
  $PY train.py --out runs/fm_ot --scheduler cond_ot
  $PY train.py --out runs/fm_vp --scheduler vp
fi

for RUN in fm_ot fm_vp; do
  echo "== evaluate $RUN"
  if [ ! -f runs/$RUN/ckpt.pt ]; then
    # fresh clone: start from the released EMA weights in checkpoints/
    mkdir -p runs/$RUN && cp checkpoints/$RUN.pt runs/$RUN/ckpt.pt
  fi
  $PY sample.py --ckpt runs/$RUN/ckpt.pt --steps 20 --method midpoint --out results/${RUN}_samples.png
  if [ "$RUN" = "fm_ot" ]; then
    METHODS="euler midpoint rk4 euler@-1.5 midpoint@-1.5"
  else
    METHODS="euler midpoint rk4"
  fi
  $PY study_steps.py --ckpt runs/$RUN/ckpt.pt --n 2000 --steps $STEPS --methods $METHODS
  $PY study_time_grid.py --ckpt runs/$RUN/ckpt.pt
  $PY diagnose_solver.py --ckpt runs/$RUN/ckpt.pt
  $PY visualize_trajectories.py --ckpt runs/$RUN/ckpt.pt
  $PY analyze_errors.py --ckpt runs/$RUN/ckpt.pt
done

echo "== 2D toy example"
$PY toy_2d.py

echo "== collect report figures into results/figures"
$PY make_report_figures.py

echo "== done"
