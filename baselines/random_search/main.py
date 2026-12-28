import os
import argparse
from pathlib import Path
from pytictoc import TicToc

import pandas as pd
import numpy as np

from utils.graphic import Graphic
from utils.evaluate_points import EvaluateMLC
from utils.algorithms_hyperparameters import AlgorithmsHyperparameters

from pymoo.indicators.hv import HV

from configuration.configuration import Configuration

from multiobjective.pareto_front import Point, FNDS
from multiobjective.ml_problem import MLProblem


# ----------------
# File and dir
# ----------------
def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


# ------------------------
# Save Results Validation
# ------------------------
def get_result_mono_obj(run, k, dataset, best_algorithm, runtime, file):
    if os.path.exists(file):
        df_results = pd.read_csv(file, index_col=False)
    else:
        cols = ["run", "dataset", "k", "normalize", "meka", "weka", "macro_f_score", "model_size", "runtime"]
        df_results = pd.DataFrame(columns=cols, data=[])

    if best_algorithm is None:
        df_results.loc[len(df_results)] = [
            run, dataset, k, "NONE", "NONE", "NONE", np.nan, np.nan, runtime
        ]
    else:
        df_results.loc[len(df_results)] = [
            run, dataset, k, best_algorithm.norm, best_algorithm.meka, best_algorithm.weka,
            -best_algorithm.obj1, best_algorithm.obj2, runtime
        ]

    df_results.to_csv(file, index=False)


def get_results_multi_obj(run, k, dataset, pareto_front, runtime, file, path_res):
    if os.path.exists(file):
        df_results = pd.read_csv(file, index_col=False)
    else:
        cols = ["run", "dataset", "k", "normalize", "meka", "weka", "macro_f_score", "model_size"]
        df_results = pd.DataFrame(columns=cols, data=[])

    for pto in pareto_front:
        df_results.loc[len(df_results)] = [
            run, dataset, k, pto.norm, pto.meka, pto.weka, -pto.obj1, pto.obj2
        ]
    df_results.to_csv(file, index=False)

    df_fold = df_results[(df_results["run"] == run) & (df_results["k"] == k)].reset_index(drop=True)

    # Runtime and Hypervolume
    file_hv_runtime = os.path.join(path_res, "hv_runtime.csv")
    if os.path.exists(file_hv_runtime):
        df_hv_runtime = pd.read_csv(file_hv_runtime, index_col=False)
    else:
        cols = ["run", "dataset", "k", "runtime", "hypervolume"]
        df_hv_runtime = pd.DataFrame(columns=cols, data=[])

    if len(df_fold) == 0:
        print(f"[AVISO] Fronteira de Pareto vazia para {dataset} (Run {run}, Fold {k}). Registrando HV = 0.0.")
        hv = 0.0
    else:
        Graphic.plot_scatter(
            -df_fold["macro_f_score"],
            df_fold["model_size"],
            'Objective Space',
            '- Macro F-score',
            'Model Size',
            os.path.join(path_res, f'ObjectiveSpace{k}.png')
        )
        F = np.array([-df_fold["macro_f_score"], df_fold["model_size"]]).transpose()
        ind = HV(ref_point=np.array([0, 1e9]))
        hv = ind(F)

    df_hv_runtime.loc[len(df_hv_runtime)] = [run, dataset, k, runtime, hv]
    df_hv_runtime.to_csv(file_hv_runtime, index=False)


def save_results_test(k, dataset, list_points, file):
    algorithms_hyperparameters = AlgorithmsHyperparameters(dataset, file)

    for point in list_points:
        algorithms_hyperparameters.add_metrics(
            k, point.norm, point.meka, point.weka, point.statistics, point.obj2, "success"
        )

    algorithms_hyperparameters.to_file()


if __name__ == "__main__":
    default_project = str(Path(__file__).resolve().parent)

    parser = argparse.ArgumentParser()
    parser.add_argument('--n_run', type=int, default=1, help='Number of runs.')
    parser.add_argument('--n_labels', type=int, default=7)
    parser.add_argument('--n_features', type=int, default=19)
    parser.add_argument('--is_dataset_sparse', action='store_true', default=False)
    parser.add_argument('--name_dataset', type=str, default='flags')
    parser.add_argument('--meka_classpath', type=str, default='./meu-meka-1.9.8/lib/')
    parser.add_argument('--java_command', type=str, default='java')
    parser.add_argument('--project', type=str, default=default_project)
    parser.add_argument('--k_folds', type=int, default=3)
    parser.add_argument('--n_process', type=int, default=3)
    parser.add_argument('--limit_mlc_time', type=int, default=15)
    parser.add_argument('--n_samples', type=int, default=10)
    parser.add_argument('--total_time_limit', type=int, default=120)  # seconds
    args = parser.parse_args()

    # runtime
    timer = TicToc()

    # datasets
    path_dataset = os.path.join(args.project, "datasets", args.name_dataset)

    # cache
    path_cache = os.path.join(args.project, "cache")

    # configuration
    config = Configuration(args.n_features, args.n_labels)

    for run in range(args.n_run):

        print(f"\n\nRUN {run}")

        for k in range(args.k_folds):
            timer.tic()

            print(f"\nFOLD {k+1}")

            # results
            path_res = os.path.join(args.project, "results", args.name_dataset, f"{args.name_dataset}{run}")
            ensure_dir(path_res)

            # metrics
            metrics_file = os.path.join(path_res, "metrics.csv")

            p = MLProblem(
                config,
                args.java_command,
                args.meka_classpath,
                args.n_process,
                args.limit_mlc_time,
                args.total_time_limit // args.k_folds,
                k,
                args.name_dataset,
                path_dataset,
                args.is_dataset_sparse,
                args.n_labels,
                metrics_file,
                path_cache
            )

            best_algorithm, pareto_front = p.evaluate(args.n_samples)

            runtime = timer.tocvalue()  # fold runtime
            print(f"Runtime: {runtime}")

            # save results - validation
            get_result_mono_obj(
                run, k, args.name_dataset, best_algorithm, runtime,
                os.path.join(path_res, "results_mono_validation.csv")
            )
            get_results_multi_obj(
                run, k, args.name_dataset, pareto_front, runtime,
                os.path.join(path_res, "results_multi_validation.csv"),
                path_res
            )

            # test
            if best_algorithm is None or not pareto_front:
                print(f"[AVISO] Pulando avaliação de teste no Fold {k+1} pois nenhuma amostra válida foi encontrada.")
                continue

            evaluate_test = EvaluateMLC(
                args.java_command,
                args.meka_classpath,
                k,
                args.n_process,
                args.name_dataset,
                path_dataset,
                args.is_dataset_sparse,
                args.n_labels
            )

            # RS mono objective
            results_best_algorithm_test = evaluate_test.calc_points_test([best_algorithm])[0]
            save_results_test(
                k, args.name_dataset, [results_best_algorithm_test],
                os.path.join(path_res, "results_mono_test.csv")
            )

            # RS multi objective
            fnds = FNDS()
            fnds.execute(pareto_front)
            pto_min = fnds.choose_point_by_min_obj2()
            pto_cent = fnds.choose_point_by_frugality()
            pto_max = fnds.choose_point_by_max_obj2()
            selected_multi_objective_test = evaluate_test.calc_points_test([pto_min, pto_cent, pto_max])
            save_results_test(
                k, args.name_dataset, selected_multi_objective_test,
                os.path.join(path_res, "results_selected_multi_test.csv")
            )

            print(results_best_algorithm_test)

            for pt in selected_multi_objective_test:
                print(pt)