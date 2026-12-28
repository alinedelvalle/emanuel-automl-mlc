# EMANUEL: Evolutionary Multi-objective Multi-label Classification

This directory contains the implementation of **EMANUEL**, a multi-objective evolutionary algorithm (based on NSGA-II) for optimizing multi-label classification pipelines using MEKA/WEKA. It balances predictive performance (Macro F-score) and model size.

---

## Directory Structure

```text
emanuel/
├── configuration/         # Search space and classifier hyperparameter definitions
├── meka/                  # Adapted Python wrapper for MEKA/WEKA
├── multiobjective/        # NSGA-II problem, sampling, mutation, and evaluation
├── utils/                 # Pareto front, hypervolume, plotting, and helper modules
├── scripts/flags.sh       # Example execution script
├── environment.yml        # Conda environment specification
├── requirements.txt       # Pip dependencies
└── main.py                # Main entry point   
```

> **Note:** Output directories (`results/`, `log/`, `cache/`) are created automatically during execution and are excluded from version control.

---

## Prerequisites & Installation

### Requirements
* **Python 3.9+** (tested with `3.9.21`)
* **Java** (OpenJDK 11 recommended/tested; required by MEKA/WEKA)
* **MEKA 1.9.8** (`lib/` directory containing the `.jar` files)

### Option 1: Conda (Recommended)

From inside the `emanuel/` directory:

```bash
conda env create -f environment.yml
conda activate emanuel
```

### Option 2: Pip

With Python 3.9+ and Java already installed:

```bash
pip install -r requirements.txt
```

### Verify `pymoo` Compiled Extensions

Ensure `numpy` is installed before `pymoo`, then verify that compiled extensions are active:

```bash
python -c "from pymoo.util.function_loader import is_compiled; print('Compiled Extensions:', is_compiled())"
```

Expected output:

```text
Compiled Extensions: True
```

---

## Datasets Setup

The partitioned **3-fold** datasets are stored as `.tar.gz` archives in the root [`../datasets/`](../datasets) directory.

Extract the desired dataset archive into `emanuel/datasets/` before running experiments:

```bash
mkdir -p datasets
tar -xzf ../datasets/flags.tar.gz -C datasets/
```

Each extracted dataset follows the standardized layout with separate `search/` (train/validation for optimization) and `evaluation/` (train/test for final evaluation) splits:

```text
emanuel/datasets/<dataset_name>/
├── search/
│   ├── <dataset_name>_fold0_train.arff
│   ├── <dataset_name>_fold0_val.arff
│   └── ...
└── evaluation/
    ├── <dataset_name>_fold0_train.arff
    ├── <dataset_name>_fold0_test.arff
    └── ...
```

---

## Usage

Run `main.py` from inside the `emanuel/` directory:

```bash
python main.py \
  --n_run 5 \
  --n_labels 7 \
  --n_features 19 \
  --name_dataset flags \
  --meka_classpath ./meu-meka-1.9.8/lib/ \
  --java_command java \
  --k_folds 3 \
  --n_process 4 \
  --limit_mlc_time 900 \
  --len_population 100 \
  --number_generation 100 \
  --max_time 86400
```

You can also run the provided example script:

```bash
bash flags.sh
```

To reproduce the exact resource constraints used in our experiments (e.g., 32 GB RAM and 10 dedicated CPU cores on a Linux host with `systemd`), you can wrap the execution command:

```bash
systemd-run --user --scope -p MemoryMax=32G taskset -c 0-9 bash flags.sh
```

*(Adjust the core range `0-9` according to your machine's available CPUs.)*


### Command-Line Arguments

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--n_run` | `1` | Number of independent runs |
| `--name_dataset` | `flags` | Dataset name (subdirectory inside `datasets/`) |
| `--n_labels` | `7` | Number of labels in the dataset |
| `--n_features` | `19` | Number of features in the dataset |
| `--is_dataset_sparse` | `False` | Enable if the dataset is in sparse format |
| `--meka_classpath` | `./meu-meka-1.9.8/lib/` | Path to MEKA/WEKA `.jar` libraries |
| `--java_command` | `java` | Path or command for the Java executable |
| `--project` | Project root | Root directory for `datasets/`, `results/`, `log/`, and `cache/` |
| `--k_folds` | `3` | Number of cross-validation folds |
| `--n_process` | `3` | Number of parallel processes |
| `--limit_mlc_time` | `15` | Time limit per classifier evaluation (seconds) |
| `--len_population` | `6` | NSGA-II population size |
| `--number_generation` | `2` | Maximum number of generations |
| `--max_time` | `120` | Maximum runtime per run (seconds) |

---

## Outputs

Results for each run are saved under `results/<dataset_name>/<dataset_name><run>/`:

* `ObjectiveSpace<k>.png` — Pareto front scatter plot (`- Macro F-score` vs. `Model Size`)
* `Hypervolume<k>.png` — Hypervolume convergence curve across generations
* `results<k>.txt` — Best solutions, MEKA/WEKA commands, objective values, and hypervolume history
* `results_selected_algorithms_in_test.csv` — Final test metrics for the selected solutions (`min`, `cent`, `max`)
* `predictions/pred_<alg>_fold<k>.csv` — Test predictions saved separately per selected algorithm (`min`, `cent`, `max`) and fold

Execution logs are saved in `log/`.

---

## License

This project is licensed under the MIT License.
