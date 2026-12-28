# Random Search Baseline

This directory contains the **Random Search** baseline implementation for multi-label classification using MEKA/WEKA. It randomly samples pipelines from the same search space used by **EMANUEL** and computes the Pareto front balancing predictive performance (Macro F-score) and model size.

---

## Directory Structure

```text
random_search/
├── configuration/         # Search space and classifier hyperparameter definitions
├── multiobjective/        # Sampling, decoding, evaluation, and Pareto front logic
├── utils/                 # Plotting, metrics logging, and MEKA evaluation helpers
├── scripts/flags.sh       # Example execution script (portable & reproducible flags)
├── main.py                # Main entry point
├── requirements.txt       # Pip dependencies (includes filelock and psutil)
├── environment.yml        # Conda environment specification (Python 3.9 + OpenJDK 11)
└── README.md
```

> **Note:** Output directories (`results/`, `cache/`) and Python bytecode (`__pycache__/`) are created automatically at runtime when needed and excluded from version control.

---

## Prerequisites & Installation

### Requirements
* **Python 3.9+**
* **Java** (OpenJDK 11 recommended/tested; required by MEKA/WEKA)
* **MEKA 1.9.8** (`meu-meka-1.9.8/lib/` directory containing the `.jar` files)

### Option 1: Using Conda (`environment.yml`)

```bash
conda env create -f environment.yml
conda activate random_search
```

### Option 2: Using `pip` (`requirements.txt`)

You can reuse the `emanuel` Conda environment (or any Python 3.9+ environment with OpenJDK 11) and install the baseline dependencies:

```bash
pip install -r requirements.txt
```

---

## Datasets Setup

The partitioned **3-fold** datasets are stored as `.tar.gz` archives in the root [`../../datasets/`](../../datasets) directory.

Extract the desired dataset archive into `baselines/random_search/datasets/` before running:

```bash
mkdir -p datasets
tar -xzf ../../datasets/flags.tar.gz -C datasets/
```

Each extracted dataset follows the standardized layout with separate `search/` (train/validation) and `evaluation/` (train/test) splits.

---

## Usage

From inside `baselines/random_search/`, you can run the baseline directly via `main.py`:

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
  --n_samples 10000 \
  --total_time_limit 86400
```

> **Tip:** For sparse datasets, add the `--is_dataset_sparse` flag.

Alternatively, you can use the provided [`flags.sh`](flags.sh) script, which pre-configures these arguments and sets single-threaded environment flags (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1"`, `PYTHONHASHSEED=0`) for reproducibility:

```bash
chmod +x rflags.sh
./flags.sh
```

### Main Arguments

| Argument | Description | Default |
| :--- | :--- | :--- |
| `--n_run` | Number of independent runs. | `1` |
| `--n_labels` | Number of labels in the dataset. | `7` |
| `--n_features` | Number of features in the dataset. | `19` |
| `--is_dataset_sparse` | Enable sparse dataset handling. | `False` |
| `--name_dataset` | Dataset folder name under `datasets/`. | `flags` |
| `--meka_classpath` | Path to the MEKA `lib/` directory containing `.jar` files. | `./meu-meka-1.9.8/lib/` |
| `--java_command` | Java executable command or path. | `java` |
| `--project` | Project root directory (auto-detected if omitted). | `Path(__file__).resolve().parent` |
| `--k_folds` | Number of cross-validation folds. | `3` |
| `--n_process` | Number of parallel worker processes. | `3` |
| `--limit_mlc_time` | Time limit (in seconds) per pipeline evaluation. | `15` |
| `--n_samples` | Maximum number of random samples per fold. | `10` |
| `--total_time_limit` | Total time budget (in seconds) divided across folds. | `120` |

### Optional Hardware Limits (Linux)

To reproduce the exact resource constraints used in our experiments (e.g., 32 GB RAM and 10 dedicated CPU cores on a Linux host with `systemd`), you can wrap the execution command:

```bash
systemd-run --user --scope -p MemoryMax=32G taskset -c 0-9 ./run_example.sh
```

*(Adjust the core range `0-9` according to your machine's available CPUs.)*

## Outputs

During execution, the baseline saves:

* Validation and test metrics per run and fold (including mono-objective and multi-objective CSV summaries)
* Pareto front scatter plots (`ObjectiveSpace<k>.png`)
* Hypervolume and runtime logs (`hv_runtime.csv`)
* Evaluation cache files stored under `cache/<dataset_name>/fold_<k>/` (protected with `filelock`)

## License

This project is licensed under the MIT License.
