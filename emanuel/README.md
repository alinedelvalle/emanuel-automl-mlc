Markdown# EMANUEL: Evolutionary Multi-objective Multi-label Classification

This repository contains the source code, datasets, and related projects for **EMANUEL** (Evolutionary Multi-objective Multi-label Classification), which uses NSGA-II to optimize multi-label classification pipelines (MEKA/WEKA) balancing predictive performance (Macro F1-score) and model size.

---

## Repository Structure

```text
.
├── datasets/                  # Partitioned 3-fold datasets compressed as .tar.gz archives
├── emanuel/                   # Main EMANUEL codebase
│   ├── configuration/         # Search space and classifier hyperparameter definitions
│   ├── meka/                  # Adapted MEKA wrapper
│   ├── multiobjective/        # NSGA-II problem, sampling, mutation, and evaluation
│   ├── utils/                 # Pareto front, hypervolume, plotting, and helper modules
│   ├── environment.yml        # Conda environment specification
│   ├── requirements.txt       # Pip dependencies
│   ├── main.py                # Main entry point
│   └── run_example.sh         # Example execution script
└── [other_projects]/          # Additional related projects / baselines
DatasetsThe datasets partitioned into 3 folds are located in the datasets/ directory as .tar.gz archives.Before running experiments, extract the desired dataset archive into emanuel/datasets/. Each extracted dataset follows the standardized structure with separate search/ (train/validation for optimization) and evaluation/ (train/test for final evaluation) splits:emanuel/datasets/<dataset_name>/
├── search/
│   ├── <dataset_name>_fold0_train.arff
│   ├── <dataset_name>_fold0_val.arff
│   └── ...
└── evaluation/
    ├── <dataset_name>_fold0_train.arff
    ├── <dataset_name>_fold0_test.arff
    └── ...
Example ExtractionBashmkdir -p emanuel/datasets
tar -xzf datasets/flags.tar.gz -C emanuel/datasets/
Prerequisites & InstallationRequirementsPython 3.9+ (tested with 3.9.21)Java (OpenJDK 11 recommended/tested) — required to run MEKA/WEKAMEKA 1.9.8 (meu-meka-1.9.8/lib/ classpath)Option 1: Conda (Recommended)Bashcd emanuel
conda env create -f environment.yml
conda activate emanuel
Option 2: PipWith Python 3.9+ and Java already installed:Bashcd emanuel
pip install -r requirements.txt
Verify pymoo Compiled ExtensionsEnsure numpy is installed before pymoo, then verify that compiled extensions are enabled:Bashpython -c "from pymoo.util.function_loader import is_compiled; print('Compiled Extensions:', is_compiled())"
Expected output: Compiled Extensions: True.UsageRun main.py from inside the emanuel/ directory:Bashpython main.py \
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
You can also use the provided example script:Bashbash run_example.sh
Main ArgumentsArgumentDefaultDescription--n_run1Number of independent runs--name_datasetflagsDataset name (folder under emanuel/datasets/)--n_labels7Number of labels in the dataset--n_features19Number of features in the dataset--is_dataset_sparseFalseFlag for sparse datasets (pass --is_dataset_sparse to enable)--meka_classpath./meu-meka-1.9.8/lib/Path to MEKA/WEKA .jar libraries--java_commandjavaPath or command for the Java executable--projectProject rootRoot directory containing datasets/, results/, log/, and cache/--k_folds3Number of folds--n_process3Number of parallel processes--limit_mlc_time15Time limit per classifier evaluation (seconds)--len_population6NSGA-II population size--number_generation2Maximum number of generations--max_time120Total maximum runtime per run (seconds)OutputsResults are saved under emanuel/results/<dataset_name>/<dataset_name><run>/:ObjectiveSpace<k>.png — Pareto front scatter plot (- Macro F-score vs. Model Size)Hypervolume<k>.png — Convergence hypervolume curveresults<k>.txt — Best solutions, MEKA/WEKA commands, objective values, and hypervolume historyresults_selected_algorithms_in_test.csv — Final test metrics for the selected solutions (min, cent, max)predictions/pred_<alg>_fold<k>.csv — Test predictions per selected algorithm and foldExecution logs are stored in emanuel/log/.LicenseThis project is licensed under the MIT License.
2. **No arquivo `.gitignore`** (também na raiz, separado do README): coloque apenas aquelas linhas que te passei na mensagem anterior para ignorar `emanuel/datasets/`, `__pycache__/`, `results/`, etc.
