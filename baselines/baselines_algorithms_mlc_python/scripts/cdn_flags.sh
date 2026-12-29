#!/bin/bash

# =========================================
# LIMIT INTERNAL THREADS (ESSENTIAL)
# =========================================
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1 -Xmx8g"
export PYTHONHASHSEED=0

# =========================================
# Configuration
# =========================================
run=1
n_labels=7
dataset='flags'
k_folds=3

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
meka_classpath="$project/meu-meka-1.9.8/lib/"
java_command="$(command -v java)"

# =========================================
# Execution
# =========================================
echo "Run $run - Dataset: $dataset (CDN)"
python "$project/baseline_cdn.py" \
  --run "$run" \
  --n_labels "$n_labels" \
  --dataset "$dataset" \
  --k_folds "$k_folds" \
  --meka_classpath "$meka_classpath" \
  --java_command "$java_command" \
  --project "$project"