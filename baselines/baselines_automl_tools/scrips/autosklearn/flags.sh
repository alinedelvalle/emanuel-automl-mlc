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
export PYTHONHASHSEED=0

# =========================================
# Parâmetros do experimento
# =========================================
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
k_folds=3
n_labels=7
dataset='flags'
limit_time=86400              # 24 horas totais (dividido pelos 3 folds = 8h/fold)
limit_time_classifier=900     # 15 minutos por modelo individual
n_cpu=10                      # 10 workers paralelos
memory_limit=4500             # 4500 MB POR WORKER (5 * 4.5GB = 22.5GB + ~9.5GB margem = 32GB)

# =========================================
# Executa (10 cores: 0 a 9)
# =========================================
for run in 1; do
  systemd-run --user --scope -p MemoryMax=32G taskset -c 0-9 \
    python "${project}/automl_autosklearn.py" \
    --run "$run" \
    --k_folds "$k_folds" \
    --n_labels "$n_labels" \
    --limit_time "$limit_time" \
    --limit_time_classifier "$limit_time_classifier" \
    --memory_limit "$memory_limit" \
    --n_cpu "$n_cpu" \
    --dataset "$dataset" \
    --project "$project"
done