import argparse
import os
import uuid
from multiprocessing import Pool

import joblib
import pandas as pd
from pytictoc import TicToc
from sklearn.tree import DecisionTreeClassifier
from skmultilearn.ensemble import RakelO

from utils import *


def get_eval(k, n_labels, is_sparse_dataset, dataset_train, dataset_test, path_run):
    X_train, y_train = get_dataset(dataset_train, is_sparse_dataset, n_labels)
    X_test, y_test = get_dataset(dataset_test, is_sparse_dataset, n_labels)

    # m (number of classifiers): 2q, where q is the number of labels
    # k (size of powerset): 3
    model = RakelO(
        base_classifier=DecisionTreeClassifier(),
        labelset_size=3,
        model_count=2 * n_labels
    )

    timer = TicToc()
    timer.tic()

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    fit_predict_time = timer.tocvalue()

    # Salva o modelo no disco, obtém o tamanho e remove o arquivo temporário
    uid = str(uuid.uuid4())[:8]
    model_file = os.path.join(path_run, f"model_{uid}")
    joblib.dump(model, model_file)
    model_size = os.stat(model_file).st_size
    os.remove(model_file)

    metrics = collect_and_persist_results(y_test, y_pred, model_size, fit_predict_time, k)
    return metrics


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=int, default=1)
    parser.add_argument('--n_labels', type=int, default=7)
    parser.add_argument('--dataset', type=str, default='flags')
    parser.add_argument('--is_sparse_dataset', action='store_true', default=False)
    parser.add_argument('--k_folds', type=int, default=3)
    parser.add_argument('--project', type=str, default=script_dir)
    args = parser.parse_args()

    # Prepara ambiente
    path_dataset = os.path.join(args.project, "datasets", args.dataset, "evaluation")
    dataset_prefix = os.path.join(path_dataset, f"{args.dataset}_fold")

    path_results = os.path.join(args.project, "results_rakelo")
    path_run = os.path.join(path_results, "run")
    os.makedirs(path_run, exist_ok=True)

    # Parâmetros do pool de processos
    params = [
        (
            k,
            args.n_labels,
            args.is_sparse_dataset,
            f"{dataset_prefix}{k}_train.arff",
            f"{dataset_prefix}{k}_test.arff",
            path_run
        )
        for k in range(args.k_folds)
    ]

    with Pool(processes=args.k_folds) as pool:
        M = pool.starmap(get_eval, params)

    df_metrics = pd.DataFrame(columns=METRICS)
    for metrics in M:
        df_metrics.loc[len(df_metrics)] = metrics

    output_csv = os.path.join(path_results, f"{args.dataset}{args.run}.csv")
    df_metrics.to_csv(output_csv, index=False)