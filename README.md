# Multi-label Classification Experiments

This repository contains the source code, partitioned datasets, and related projects developed for multi-label classification research (including **EMANUEL**, baselines such as **Random Search**, and supporting experiments).

---

## Repository Structure

| Directory | Description | Documentation |
| :--- | :--- | :--- |
| [`datasets/`](./datasets) | Partitioned 3-fold datasets compressed as `.tar.gz` archives | See below |
| [`emanuel/`](./emanuel) | **EMANUEL**: Evolutionary Multi-objective Multi-label Classification (NSGA-II + MEKA/WEKA) | [`emanuel/README.md`](./emanuel/README.md) |
| [`random_search/`](./random_search) | **Random Search**: Baseline random search implementation for multi-label classification | [`random_search/README.md`](./random_search/README.md) |
| `[other_projects]/` | Additional related projects / baselines *(update or remove as needed)* | `[other_projects]/README.md` |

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

To extract a dataset archive into a project folder (for example, `emanuel/datasets/`):

```bash
mkdir -p emanuel/datasets
tar -xzf datasets/flags.tar.gz -C emanuel/datasets/
```

---

## Getting Started

1. Extract the desired dataset archive(s) from [`datasets/`](./datasets) into the corresponding project's `datasets/` folder.
2. Navigate to the desired project directory (e.g., `emanuel/` or `random_search/`).
3. Follow the environment setup and execution instructions in that project's individual `README.md`.

---

## License

This project is licensed under the MIT License.
