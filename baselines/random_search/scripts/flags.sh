#!/bin/bash

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1"
export PYTHONHASHSEED=0

n_run=1
n_labels=7
n_features=19
# --is_dataset_sparse
name_dataset='flags'
meka_classpath='./meu-meka-1.9.8/lib/'
java_command='java'
k_folds=3
n_process=4
limit_mlc_time=900
n_samples=10000
total_time_limit=86400

python main.py \
  --n_run "$n_run" \
  --n_labels "$n_labels" \
  --n_features "$n_features" \
  --name_dataset "$name_dataset" \
  --meka_classpath "$meka_classpath" \
  --java_command "$java_command" \
  --k_folds "$k_folds" \
  --n_process "$n_process" \
  --limit_mlc_time "$limit_mlc_time" \
  --n_samples "$n_samples" \
  --total_time_limit "$total_time_limit"