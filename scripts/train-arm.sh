#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CPU_THREADS=2
python -m training.train "$@" --batch 2 --clip 2 --loss hybrid
