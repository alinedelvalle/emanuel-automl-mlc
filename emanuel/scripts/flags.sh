#!/bin/bash

# Limit internal threading for reproducibility
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1"
export PYTHONHASHSEED=0

python main.py \
  --n_run 5 \
  --n_labels 7 \
  --n_features 19 \
  --name_dataset flags \
  --meka_classpath ./meu-meka-1.9.8/lib/ \
  --java_command java \
  --k_folds 3 \
  --n_process 10 \
  --limit_mlc_time 900 \
  --len_population 100 \
  --number_generation 100 \
  --max_time 86400