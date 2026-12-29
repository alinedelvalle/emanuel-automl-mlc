#!/bin/bash

# =========================================
# CONFIGURAÇÃO DE CPUs (alinhar com taskset)
# =========================================
n_cpus=10

export CUDA_VISIBLE_DEVICES="-1"
export OMP_NUM_THREADS=$n_cpus
export OPENBLAS_NUM_THREADS=$n_cpus
export MKL_NUM_THREADS=$n_cpus
export NUMEXPR_NUM_THREADS=$n_cpus
export TF_NUM_INTRAOP_THREADS=$n_cpus
export TF_NUM_INTEROP_THREADS=$((n_cpus / 2))
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=${n_cpus}"
export PYTHONHASHSEED=0

# =========================================
# Parâmetros do experimento
# =========================================
k_folds=3
n_labels=7
dataset='flags'
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
max_trials=50
epochs=50
limit_time=86400   # Tempo total em segundos (ex: 86400 = 24h total -> 8h por fold)

# =========================================
# Executa (10 cores: 0 a 9)
# =========================================
for run in 1; do
  systemd-run --user --scope -p MemoryMax=32G taskset -c 0-9 \
    python "${project}/automl_autokeras.py" \
    --run "$run" \
    --k_folds "$k_folds" \
    --n_labels "$n_labels" \
    --dataset "$dataset" \
    --project "$project" \
    --max_trials "$max_trials" \
    --epochs "$epochs" \
    --limit_time "$limit_time"
done