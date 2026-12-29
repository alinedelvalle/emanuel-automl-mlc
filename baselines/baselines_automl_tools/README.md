# AutoML Baselines for Multi-Label Classification (MLC)

Repository containing standardized scripts for running three AutoML tools as baselines for Multi-Label Classification (MLC) problems:

* **AutoGluon** (`automl_autogluon.py`)
* **AutoKeras** (`automl_autokeras.py`)
* **Auto-Sklearn** (`automl_autosklearn.py`)

## Project Structure

```text
baselines_automl_tools/
├── automl_autogluon.py
├── automl_autokeras.py
├── automl_autosklearn.py
├── utils.py
├── datasets/
│   └── <dataset>/
│       └── train_test/
│           ├── <dataset>-train-0.arff
│           ├── <dataset>-test-0.arff
│           └── ...
├── scripts/
│   ├── autogluon/
│   │   └── flags.sh
│   ├── autokeras/
│   │   └── flags.sh
│   └── autosklearn/
│       └── flags.sh
├── run_autogluon/          # Created automatically (models and temporary files)
├── run_autokeras/          # Created automatically (trials and temporary model)
├── run_autosklearn/        # Created automatically (temporary ensemble)
├── results_autogluon/      # Final CSV metrics
├── results_autokeras/      # Final CSV metrics
└── results_autosklearn/    # Final CSV metrics and TXT logs
```

## Dependencies

Each AutoML tool requires a separate Python environment due to incompatible Python versions:

* **AutoGluon** (`Python 3.12`): `autogluon.tabular`, `liac-arff`, `scikit-multilearn`, `pytictoc`
* **AutoKeras** (`Python 3.8`): `autokeras`, `keras-tuner`, `pandas`, `scikit-learn`, `scikit-multilearn`, `liac-arff`, `pytictoc`, `setuptools`, `wheel`
* **Auto-Sklearn** (`Python 3.9`): `auto-sklearn`, `scikit-multilearn`, `pytictoc`

## How to Run

Activate the Python environment corresponding to the tool you want to evaluate, then run its Bash script. All scripts use relative path resolution (`project="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"`) and can be executed from the project root or from their own subdirectory.

```bash
# AutoGluon
bash scripts/autogluon/flags.sh

# AutoKeras
bash scripts/autokeras/flags.sh

# Auto-Sklearn
bash scripts/autosklearn/flags.sh
```

Resource isolation is enforced by each script using `systemd-run` (RAM limit) and `taskset` (CPU affinity).

## Python Script Arguments

The scripts accept configuration via command-line arguments (already pre-configured in the `.sh` files):

| Argument | Description | AutoGluon | AutoKeras | Auto-Sklearn |
| :--- | :--- | :---: | :---: | :---: |
| `--run` | Execution ID / random seed | ✅ | ✅ | ✅ |
| `--k_folds` | Number of folds | ✅ | ✅ | ✅ |
| `--n_labels` | Number of labels in the dataset | ✅ | ✅ | ✅ |
| `--dataset` | Dataset folder name under `datasets/` | ✅ | ✅ | ✅ |
| `--project` | Project root directory | ✅ | ✅ | ✅ |
| `--limit_time` | Maximum total time in seconds (divided across folds) | ✅ | ✅ | ✅ |
| `--n_cpus` | Number of CPUs / workers | ✅ | *(via env/taskset)* | ✅ (`--n_cpu`) |
| `--memory_limit_gb` | Memory limit in GB | ✅ | *(via systemd-run)* | ✅ (`--memory_limit` in MB/worker) |
| `--max_trials` | Maximum number of trials per fold | — | ✅ | — |
| `--epochs` | Epochs per trial | — | ✅ | — |
| `--limit_time_classifier` | Maximum time per individual model (s) | — | — | ✅ |

## Technical Notes

* **NTFS/exFAT partitions (Auto-Sklearn):** Auto-Sklearn creates log files containing colons (`:`) in their filenames (`AutoML(1):<uuid>.log`), which raises `OSError [Errno 22]` on NTFS/exFAT filesystems. Therefore, only `tmp_folder` is redirected to the system temporary directory (`/tmp/autosklearn_temp`), while datasets, `run_autosklearn/`, and `results_autosklearn/` remain inside the project.
* **TensorFlow threads (AutoKeras):** The script sets `TF_NUM_INTRAOP_THREADS=$n_cpus` and `TF_NUM_INTEROP_THREADS=$((n_cpus / 2))` to avoid thread oversubscription across the CPU cores assigned by `taskset`.
* **Constant labels (AutoGluon):** Labels that contain only a single class in a fold's training set are handled separately (filled with the constant value during prediction) to prevent `TabularPredictor` failures.
* **Automatic cleanup:** The `run_*` directories are used during execution to store temporary artifacts and measure saved model sizes, and are cleaned up at the end of each fold.
