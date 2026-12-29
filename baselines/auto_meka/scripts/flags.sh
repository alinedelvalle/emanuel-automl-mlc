#!/bin/bash

# =========================================
# Example execution script (Auto-MEKA)
# =========================================
run=1
k_fold=3
dataset='flags'
total_time=1440   # total time budget in minutes
mlc_time=900      # per-model time limit in seconds
n_cpus=10
java_mem='-Xmx2560m' # max heap size per Java process

time_por_fold=$((total_time / k_fold))
echo "Time per fold: ${time_por_fold} min"

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
automeka_dir="${project}/AutoMLC-master"
java_command='java'
path_res="${project}/results/${dataset}${run}"
mkdir -p "$path_res"

# Create isolated base temp dir in /tmp (avoids conflicts in parallel runs
# and avoids special characters like '@' that break Mulan's XML parser)
base_tmp=$(mktemp -d "/tmp/automeka_${dataset}_run${run}_XXXXXX")

clean_job() {
    echo "Cleaning temporary directory: $base_tmp"
    rm -rf "$base_tmp"
}
trap clean_job EXIT INT TERM

echo "RUN START $(date)"

for ((k=0; k<k_fold; k++)); do
    echo "======================"
    echo "FOLD $k"
    echo "Start: $(date)"

    # Isolated working and temp directory for this fold
    fold_tmp="${base_tmp}/fold_${k}"
    mkdir -p "$fold_tmp"

    cp -a "${automeka_dir}/." "$fold_tmp/"
    cd "$fold_tmp" || exit 1

    # Enforce isolated tmpdir for the main process and Java subprocesses
    export JAVA_TOOL_OPTIONS="${java_mem} -Djava.io.tmpdir=${fold_tmp}"

    output="${path_res}/${dataset}${k}.txt"

    "$java_command" \
        -Djava.io.tmpdir="$fold_tmp" \
        "$java_mem" -cp "${fold_tmp}/automeka.jar" \
        meka.classifiers.multilabel.meta.AutoMEKA_StdGGP \
        -t "${project}/datasets/${dataset}/evaluation/${dataset}_fold${k}_train.arff" \
        -T "${project}/datasets/${dataset}/evaluation/${dataset}_fold${k}_test.arff" \
        -P 100 \
        -G 100 \
        -R 5 \
        -E 5 \
        -M 0.2 \
        -X 0.8 \
        -O 1 \
        -L "$mlc_time" \
        -B "$time_por_fold" \
        -N "$n_cpus" \
        -D "$path_res" \
        2>&1 | tee "$output"

    echo "End fold $k: $(date)"

    cd "$project" || exit 1
    rm -rf "$fold_tmp"
done

echo "RUN END $(date)"