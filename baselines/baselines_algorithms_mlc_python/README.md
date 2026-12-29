# Multi-Label Classification Baselines (`CDN`, `ECC`, `RAkELo`)

Implementations of three multi-label classification (MLC) baselines used in our experiments:

- **CDN** (`meka.classifiers.multilabel.CDN -I 1000 -Ic 100` with `RandomForest -- -I 100`) via MEKA 1.9.8.
- **ECC** (`meka.classifiers.multilabel.MULAN -S ECC`) via MEKA 1.9.8 / Mulan.
- **RAkELo** (`RakelO` with `DecisionTreeClassifier`, `labelset_size=3`, and `model_count=2 * n_labels`) via `scikit-multilearn`.

## Directory Structure

```text
baselines_algorithms_mlc_python/
├── datasets/               # Input ARFF datasets organized by fold
│   └── <dataset>/
│       └── evaluation/
│           ├── <dataset>_fold0_train.arff
│           ├── <dataset>_fold0_test.arff
│           └── ...
├── meka/                   # Adapted Python wrapper for MEKA (meka_adapted4.py)
├── meu-meka-1.9.8/         # MEKA 1.9.8 binaries and libraries (lib/)
├── results_cdn/            # Output CSV metrics for CDN
├── results_ecc/            # Output CSV metrics for ECC
├── results_rakelo/         # Output CSV metrics for RAkELo (uses run/ for temp models)
├── scripts/                # Execution scripts for each baseline/dataset
├── baseline_cdn.py         # CDN runner
├── baseline_ecc.py         # ECC runner
├── baseline_rakelo.py      # RAkELo runner
├── utils.py                # ARFF loading, MLC metrics, and file helpers
└── README.md
```

## Requirements

- **Python 3.9+** with `pandas`, `pytictoc`, `scikit-learn`, `scikit-multilearn`, and `joblib`.
- **Java Runtime Environment (JRE)** in your `PATH` (required for **CDN** and **ECC** via MEKA 1.9.8).
- **Bash** (Linux/macOS, or WSL on Windows).

## Usage

Run any baseline script from inside `baselines_algorithms_mlc_python/`:

```bash
# CDN
bash scripts/cdn.sh

# ECC
bash scripts/ecc.sh

# RAkELo
bash scripts/rakelo.sh
```

Or invoke the Python runners directly:

```bash
# CDN (requires trailing slash on --meka_classpath)
python baseline_cdn.py --run 1 --n_labels 7 --dataset flags --k_folds 3 \
  --meka_classpath ./meu-meka-1.9.8/lib/ --java_command java

# ECC (requires trailing slash on --meka_classpath)
python baseline_ecc.py --run 1 --n_labels 446 --dataset NPInter --k_folds 3 \
  --meka_classpath ./meu-meka-1.9.8/lib/ --java_command java

# RAkELo (pure Python; no Java/MEKA required)
python baseline_rakelo.py --run 1 --n_labels 44 --dataset LncRNADisease --k_folds 3
```

### CLI Arguments

| Argument | Description | Applies to |
| :--- | :--- | :--- |
| `--run` | Run identifier (appended to output CSV filename) | All |
| `--n_labels` | Number of target labels at the end of the ARFF file | All |
| `--dataset` | Dataset folder and file prefix name | All |
| `--k_folds` | Number of cross-validation folds to run in parallel | All |
| `--is_sparse_dataset` | Flag for sparse ARFF files (default: `False`) | All |
| `--project` | Root directory path (defaults to script directory) | All |
| `--meka_classpath` | Path to MEKA `lib/` **with trailing slash** (`.../lib/`) | CDN, ECC |
| `--java_command` | Java executable (defaults to `java` in `PATH`) | CDN, ECC |

## Output & Evaluation Metrics

Each run produces a CSV file inside `results_<method>/<dataset><run>.csv` with one row per fold:

- `fold`
- `subset_accuracy` (Exact Match Ratio)
- `f1_score_macro`, `f1_score_micro`, `f1_score_weighted` (`zero_division=0`)
- `precision_macro`, `precision_micro` (`zero_division=0`)
- `recall_macro`, `recall_micro` (`zero_division=0`)
- `hamming_loss`
- `model_size` (bytes)
- `fit_predict_time` (seconds)

## Hardware Limits (Optional)

Internal library threads are restricted by default (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1 -Xmx2560m"`).

To enforce strict memory and CPU affinity limits on Linux:

```bash
systemd-run --user --scope -p MemoryMax=32G taskset -c 0-9 bash scripts/cdn.sh
```
