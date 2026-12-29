# Auto-MEKA Baseline

This directory contains the **Auto-MEKA** baseline (`AutoMEKA_StdGGP`) used in the experimental evaluation for the *DAMI* journal submission.

## Directory Structure

```text
auto_meka/
├── AutoMLC-master/     # Auto-MEKA source and automeka.jar
├── datasets/           # Multi-label datasets (ARFF format)
├── results/            # Output logs and results (created automatically)
├── scripts/            # Execution scripts (e.g., flags.sh)
└── README.md
```

## Setup

Download `AutoMLC-master.zip` from the official Auto-MEKA/AutoMLC repository (https://github.com/alexgcdev/AutoMLC) and extract it inside the `auto_meka/` directory so that the `AutoMLC-master/` folder sits alongside `datasets/`, `results/`, and `scripts/`:

```text
auto_meka/AutoMLC-master/
```

## Requirements

- **Java:** Java installed and accessible via `java` on your `PATH`
- **OS:** Linux/macOS (Bash shell with `mktemp`, `cp`, `tee`)

To verify your Java installation:

```bash
java -version
```

## Usage

Run the example script from the `auto_meka/` directory (or from inside `scripts/`):

```bash
bash scripts/flags.sh
```

By default, the script runs the `flags` dataset (`run=1`, `k_fold=3`) with a total time budget of **1440 minutes** (480 minutes per fold), **900 seconds** per model, and **10 CPU threads**, saving outputs to `results/<dataset><run>/`.

> **Note:** Execution scripts for the other datasets follow this same template.

### Direct Execution

If you prefer to invoke Java directly inside an isolated temporary directory (recommended when running multiple folds or datasets in parallel):

```bash
java -Djava.io.tmpdir="$fold_tmp" \
  -Xmx2g -cp "$fold_tmp/automeka.jar" \
  meka.classifiers.multilabel.meta.AutoMEKA_StdGGP \
  -t "./datasets/flags/evaluation/flags_fold0_train.arff" \
  -T "./datasets/flags/evaluation/flags_fold0_test.arff" \
  -P 100 \
  -G 100 \
  -R 5 \
  -E 5 \
  -M 0.2 \
  -X 0.8 \
  -O 1 \
  -L 900 \
  -B 480 \
  -N 10 \
  -D "./results/flags1"
```

### Main Parameters

| Flag | Description | Default in Example |
| :--- | :--- | :--- |
| `-t` / `-T` | Paths to train and test `.arff` files | `flags_fold0_*.arff` |
| `-P` | Population size | `100` |
| `-G` | Number of generations | `100` |
| `-R` | Number of repetitions/seed index | `5` |
| `-E` | Elitism size | `5` |
| `-M` | Mutation rate | `0.2` |
| `-X` | Crossover rate | `0.8` |
| `-O` | Objective / optimization setting | `1` |
| `-L` | Per-model time limit (seconds) | `900` |
| `-B` | Time budget per fold (minutes) | `480` (`1440 / 3`) |
| `-N` | Number of CPU threads | `10` |
| `-D` | Output directory for results | `results/<dataset><run>/` |

## Temporary Directory Isolation & Memory

- **Parallel safety:** `scripts/flags.sh` creates an isolated directory under `/tmp` using `mktemp -d` and copies `AutoMLC-master/` into it for each fold. This prevents file collisions when running jobs in parallel and avoids Mulan XML parser errors caused by special characters (such as `@`) in user paths. The directory is automatically removed on exit via `trap`.
- **Memory limit:** Adjust `java_mem` at the top of `scripts/flags.sh` according to your available RAM (e.g., `-Xmx8g`, `-Xmx4g`, or `-Xmx2560m` for 2.5 GB — Java does not accept decimal values like `-Xmx2.5g`). Because `JAVA_TOOL_OPTIONS` propagates this flag to Java subprocesses, keep `java_mem * n_cpus` within your machine's memory budget.

### Optional Hardware Limits (Linux)

To reproduce the exact resource constraints used in our experiments (e.g., 32 GB RAM and 10 dedicated CPU cores on a Linux host with `systemd`), wrap the execution command:

```bash
systemd-run --user --scope -p MemoryMax=32G taskset -c 0-9 bash scripts/flags.sh
```

*(Adjust the core range `0-9` according to your machine's available CPUs.)*
