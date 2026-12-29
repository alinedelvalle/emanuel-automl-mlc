# Multi-label Classification Experiments

This repository contains the source code, partitioned datasets, and baseline methods developed for multi-label classification research (including **EMANUEL**, the proposed evolutionary multi-objective method, and experimental baselines inside `baselines/`).

---

## Repository Structure

| Directory | Description | Documentation |
| :--- | :--- | :--- |
| [`datasets/`](./datasets) | Partitioned 3-fold datasets compressed as `.tar.gz` archives | See folder `datasets/` |
| [`emanuel/`](./emanuel) | **EMANUEL**: Proposed evolutionary multi-objective method (NSGA-II + MEKA/WEKA) | [`emanuel/README.md`](./emanuel/README.md) |
| [`baselines/`](./baselines) | Baseline methods used for experimental comparison | See baselines below |

### Baselines

| Subdirectory | Description | Documentation |
| :--- | :--- | :--- |
| [`baselines/random_search/`](./baselines/random_search) | **Random Search**: Baseline random search implementation for multi-label classification | [`baselines/random_search/README.md`](./baselines/random_search/README.md) |
| [`baselines/auto_meka/`](./baselines/auto_meka) | **Auto-MEKA**: Auto-MEKA (`AutoMEKA_StdGGP`) baseline for multi-label classification | [`baselines/auto_meka/README.md`](./baselines/auto_meka/README.md) |
| [`baselines/baseline_iblr/`](./baselines/baseline_iblr) | **IBLR**: IBLR+ (`IBLR_ML`) baseline for multi-label classification | [`baselines/baseline_iblr/README.md`](./baselines/baseline_iblr/README.md) |
| [`baselines/baselines_algorithms_mlc_python/`](./baselines/baselines_algorithms_mlc_python) | **CDN / ECC / RAkELo**: Python wrappers (MEKA 1.9.8 & `scikit-multilearn`) for multi-label classification | [`baselines/baselines_algorithms_mlc_python/README.md`](./baselines/baselines_algorithms_mlc_python/README.md) |
| [`baselines/baselines_automl_tools/`](./baselines/baselines_automl_tools) | **AutoML Tools**: AutoGluon, AutoKeras, and Auto-Sklearn baselines for multi-label classification | [`baselines/baselines_automl_tools/README.md`](./baselines/baselines_automl_tools/README.md) |

---

## Datasets

All datasets partitioned into **3 folds** are stored in the [`datasets/`](./datasets) directory as `.tar.gz` archives.

Each archive contains standardized `search/` (train/validation splits used during optimization) and `evaluation/` (train/test splits used for final evaluation) subdirectories for each fold:

```text
<project>/datasets/<dataset_name>/
├── search/
│   ├── <dataset_name>_fold0_train.arff
│   ├── <dataset_name>_fold0_val.arff
│   └── ...
└── evaluation/
    ├── <dataset_name>_fold0_train.arff
    ├── <dataset_name>_fold0_test.arff
    └── ...
```

### Example Extraction

To extract a dataset archive into **EMANUEL** (from the repository root):

```bash
mkdir -p emanuel/datasets
tar -xzf datasets/flags.tar.gz -C emanuel/datasets/
```

If extracting from inside a baseline directory (`baselines/<method>/`), reference the root archive using `../../datasets/<dataset_name>.tar.gz`:

```bash
mkdir -p datasets
tar -xzf ../../datasets/flags.tar.gz -C datasets/
```

---

## Getting Started

1. Extract the desired dataset archive(s) from [`datasets/`](./datasets) into the corresponding project's `datasets/` folder.
2. Navigate to the desired project directory (e.g., `emanuel/` or `baselines/random_search/`).
3. Follow the environment setup and execution instructions in that project's individual `README.md`.

---

## License

This project is licensed under the MIT License.
