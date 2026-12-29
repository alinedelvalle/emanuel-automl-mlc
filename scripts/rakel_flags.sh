#!/bin/bash

# =========================================
# LIMIT INTERNAL THREADS (ESSENTIAL)
# =========================================
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0

# =========================================
# Configuration
# =========================================
run=1
n_labels=7
dataset='flags'
k_folds=3

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# =========================================
# Execution
# =========================================
echo "Run $run - Dataset: $dataset (RAkELo)"
python "$project/baseline_rakelo.py" \
  --run "$run" \
  --n_labels "$n_labels" \
  --dataset "$dataset" \
  --k_folds "$k_folds" \
  --project "$project"