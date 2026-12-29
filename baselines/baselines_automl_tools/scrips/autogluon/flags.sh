#!/bin/bash
set -eE

# =========================================
# CONFIGURAÇÃO DE CPUs (alinhar com taskset)
# =========================================
n_cpus=10

export CUDA_VISIBLE_DEVICES="-1"
export OMP_NUM_THREADS=$n_cpus
export OPENBLAS_NUM_THREADS=$n_cpus
export MKL_NUM_THREADS=$n_cpus
export NUMEXPR_NUM_THREADS=$n_cpus
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1"
export PYTHONHASHSEED=0

# =========================================
# Parâmetros do experimento
# =========================================
project="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
script_py="${project}/automl_autogluon.py"
k_folds=3
n_labels=7
dataset='flags'
limit_time=86400
memory_limit_gb=30   # Ajustado para caber nos 32G de MemoryMax

# Pasta base de execução local
base_run="${project}/run_autogluon"

# =========================================
# Execução (10 cores: 0 a 9)
# =========================================
for run in 1; do
    tmp_job="${base_run}/tmp/job_${run}_$$"

    function clean_job(){
        echo "Limpando pasta temporária (run ${run})..."
        rm -rf "${tmp_job}"
    }
    trap clean_job EXIT HUP INT TERM ERR

    mkdir -p "${tmp_job}/ray" \
             "${tmp_job}/cache/torch" \
             "${tmp_job}/cache/huggingface" \
             "${tmp_job}/mpl"

    # Redireciona temporários do sistema/Ray/Joblib para dentro de run_autogluon/tmp/
    export TMPDIR="${tmp_job}"
    export TEMP="${tmp_job}"
    export TMP="${tmp_job}"
    export RAY_TMPDIR="${tmp_job}/ray"
    export XDG_CACHE_HOME="${tmp_job}/cache"
    export MPLCONFIGDIR="${tmp_job}/mpl"
    export TORCH_HOME="${tmp_job}/cache/torch"
    export HF_HOME="${tmp_job}/cache/huggingface"
    export JOBLIB_TEMP_FOLDER="${tmp_job}"

    echo "=== Executando AutoGluon | Dataset: ${dataset} | Run: ${run} ==="
    echo "=== Temp/Models em: ${base_run}/ ==="

    systemd-run --user --scope -p MemoryMax=32G taskset -c 0-9 \
        python -u "${script_py}" \
        --run "$run" \
        --k_folds "$k_folds" \
        --n_labels "$n_labels" \
        --dataset "$dataset" \
        --limit_time "$limit_time" \
        --n_cpus "$n_cpus" \
        --memory_limit_gb "$memory_limit_gb" \
        --project "$project"

    clean_job
    trap - EXIT HUP INT TERM ERR
done