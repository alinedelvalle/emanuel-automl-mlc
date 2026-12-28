# Random Search Baseline

This directory contains the **Random Search** baseline implementation for multi-label classification using MEKA/WEKA. It randomly samples pipelines from the same search space used by **EMANUEL** and computes the Pareto front balancing predictive performance (Macro F1-score) and model size.

---

## Directory Structure

```text
random_search/
├── configuration/         # Search space and classifier hyperparameter definitions
├── multiobjective/        # Sampling, decoding, evaluation, and Pareto front logic
├── utils/                 # Plotting, metrics logging, and MEKA evaluation helpers
├── main.py                # Main entry point
├── run_example.sh         # Example execution script (portable & reproducible flags)
├── requirements.txt       # Pip dependencies (includes filelock and psutil)
├── environment.yml        # Conda environment specification (Python 3.9 + OpenJDK 11)
└── README.md
```

> **Note:** Output directories (`results/`, `log/`, `cache/`) and Python bytecode (`__pycache__/`) are created automatically at runtime when needed and excluded from version control.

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

From inside `baselines/random_search/`, run the provided example script:

```bash
chmod +x run_example.sh
./run_example.sh
```

The script automatically limits internal threading (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1"`, `PYTHONHASHSEED=0`) for reproducibility and relies on relative paths detected by `main.py`.

---

## Outputs

During execution, the baseline saves:
* Validation and test metrics per run and fold (including mono-objective and multi-objective CSV summaries)
* Pareto front scatter plots (`ObjectiveSpace<k>.png`)
* Hypervolume and runtime logs (`hv_runtime.csv`)
* Evaluation cache files stored under `cache/<dataset_name>/fold_<k>/` (protected with `filelock`)

---

## License

This project is licensed under the MIT License.
