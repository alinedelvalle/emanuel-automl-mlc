# IBLR+ Baseline (`IBLR_ML`)

Implementation of the **IBLR+** (Instance-Based Learning and Logistic Regression) baseline for multi-label classification using the [Mulan](http://mulan.sourceforge.net/) library (`IBLR_ML` with `k = 10` nearest neighbors and logistic regression enabled).

## Directory Structure

```text
baseline_iblr/
├── datasets/               # Input ARFF datasets organized by fold
│   └── <dataset>/
│       └── evaluation/
│           ├── <dataset>_fold0_train.arff
│           ├── <dataset>_fold0_test.arff
│           └── ...
├── results/                # Output metrics CSVs and predictions
│   └── predictions/
├── scripts/                # Execution scripts (e.g., flags.sh)
│   └── flags.sh
├── src/                    # Java source code (iblr_algorithm.java)
├── baseline_iblr.jar       # Compiled runnable JAR
└── README.md
```

## Requirements

- **Java Runtime Environment (JRE) 17** (or compatible with the compiled `baseline_iblr.jar`).
  - *Note:* Check your active version with `java -version`. If you have multiple versions installed on Linux, switch with `sudo update-alternatives --config java`.
- **Bash** (Linux/macOS, or WSL on Windows).

## Usage

Run the experiment script for a specific dataset from inside the `baseline_iblr/` directory (or from inside `scripts/`):

```bash
bash scripts/flags.sh
```

The script automatically detects the project root, creates `results/predictions/` if missing, and runs the JAR with:

```bash
java -jar baseline_iblr.jar <run> <n_labels> <dataset> <project_path>
```

### Configuration

Inside `scripts/flags.sh`, you can adjust the following parameters for other datasets:

| Parameter | Description | Example (`flags`) |
| --- | --- | --- |
| `run` | Run identifier (appended to output filenames) | `1` |
| `n_labels` | Number of target labels in the ARFF dataset | `7` |
| `dataset` | Dataset folder and file prefix name | `flags` |

### Output Files

- **Metrics CSV:** `results/<dataset>-iblr<run>.csv` — contains `dataset`, `k`, `Model size` (bytes), `Macro F1-score`, `Macro F1-score (MULAN)`, `Hamming Loss`, `Hamming Loss (MULAN)`, `Train time` (s), and `Predict time` (s).
- **Predictions CSV:** `results/predictions/<dataset>-pred-run<run>-k<k>.csv` — binary label predictions for each test instance in fold `k`.

## Hardware Limits (Optional)

By default, the script limits internal library threading (`OMP_NUM_THREADS=1`, `JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=1"`) for fair comparison.

To enforce strict memory and CPU affinity limits on Linux (as used in our experiments):

```bash
systemd-run --user --scope -p MemoryMax=32G taskset -c 0-9 bash scripts/flags.sh
```
