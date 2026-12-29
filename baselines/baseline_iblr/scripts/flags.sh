#!/bin/bash

# =========================================
# LIMITAR THREADS INTERNAS (ESSENCIAL)
# =========================================
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1"
export PYTHONHASHSEED=0

# =========================================
# Configuration
# =========================================
run=1
n_labels=7
dataset='flags'
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
jar_path="$project/baseline_iblr.jar"

# Garante que as pastas de saída existam
mkdir -p "$project/results/predictions"

# =========================================
# Execution
# =========================================
echo "Run $run - Dataset: $dataset"
java -jar "$jar_path" "$run" "$n_labels" "$dataset" "$project"
