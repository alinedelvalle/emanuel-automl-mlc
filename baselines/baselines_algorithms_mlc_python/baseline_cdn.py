import argparse
import os
from multiprocessing.pool import ThreadPool

import pandas as pd
from pytictoc import TicToc

from meka.meka_adapted import MekaAdapted
from utils import *


def get_eval(n_labels, is_sparse_dataset, k, dataset_train, dataset_test, meka_classpath, java_command):
    x_test, y_test = get_dataset(dataset_test, is_sparse_dataset, n_labels)
    n_example_test = x_test.shape[0]

    meka = MekaAdapted(
        meka_classifier='meka.classifiers.multilabel.CDN -I 1000 -Ic 100',
        weka_classifier='weka.classifiers.trees.RandomForest -- -I 100',
        meka_classpath=meka_classpath,
        java_command=java_command,
        timeout=None
    )

    timer = TicToc()
    timer.tic()

    y_pred = meka.fit_predict(n_example_test, n_labels, dataset_train, dataset_test)

    fit_predict_time = timer.tocvalue()
    model_size = meka.len_model_file

    print(meka.output_)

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
    parser.add_argument('--meka_classpath', type=str, default=os.path.join(script_dir, 'meu-meka-1.9.8', 'lib', ''))
    parser.add_argument('--java_command', type=str, default='java')
    parser.add_argument('--project', type=str, default=script_dir)
    args = parser.parse_args()

    # Prepara ambiente
    path_dataset = os.path.join(args.project, "datasets", args.dataset, "evaluation")
    dataset_prefix = os.path.join(path_dataset, f"{args.dataset}_fold")

    path_results = os.path.join(args.project, "results_cdn")
    os.makedirs(path_results, exist_ok=True)

    # Parâmetros do pool
    params = [
        (
            args.n_labels,
            args.is_sparse_dataset,
            k,
            f"{dataset_prefix}{k}_train.arff",
            f"{dataset_prefix}{k}_test.arff",
            args.meka_classpath,
            args.java_command
        )
        for k in range(args.k_folds)
    ]

    # Pool de threads
    with ThreadPool(args.k_folds) as pool:
        M = pool.starmap(get_eval, params)

    df_metrics = pd.DataFrame(columns=METRICS)
    for metrics in M:
        df_metrics.loc[len(df_metrics)] = metrics
    df_metrics.to_csv(os.path.join(path_results, f"{args.dataset}{args.run}.csv"), index=False)