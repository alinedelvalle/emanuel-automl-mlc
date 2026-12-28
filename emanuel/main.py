import os
import pathlib
import argparse
from pytictoc import TicToc

import numpy as np
import pandas as pd

from configuration.configuration import Configuration
from multiobjective.ml_problem import MLProblem
from multiobjective.ml_sampling import MLSampling
from multiobjective.ml_mutation import MLMutation
from multiobjective.individual_utils import IndividualUtils

from utils.graphic import Graphic
from utils.pareto_front import Point, FNDS
from utils.manipulate_history import ManipulateHistory
from utils.evaluate_points import EvaluateMLC
from utils.algorithms_hyperparameters import AlgorithmsHyperparameters

from pymoo.optimize import minimize
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.core.duplicate import NoDuplicateElimination
from pymoo.core.termination import TerminateIfAny
from pymoo.termination.robust import RobustTermination
from pymoo.termination.ftol import MultiObjectiveSpaceTermination
from pymoo.termination.max_gen import MaximumGenerationTermination
from pymoo.termination.max_time import TimeBasedTermination


def ensure_dir(path) -> pathlib.Path:
    p = pathlib.Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def format_list(values) -> str:
    return "[" + ",".join(str(v) for v in values) + "]"


def save_validation_results_by_fold(config, res, k, path_res: pathlib.Path):
    # Gráfico - espaço de objetivos
    Graphic.plot_scatter(
        res.F[:, 0], res.F[:, 1],
        'Objective Space', '- Macro F-score', 'Model Size',
        str(path_res / f'ObjectiveSpace{k}.png')
    )

    # Gráfico - hipervolume
    ref_point = np.array([0, 1e9])
    n_evals, hist_F, hv = ManipulateHistory.get_hypervolume(res, ref_point)
    Graphic.plot_graphic(
        n_evals, hv,
        'Convergence-Hypervolume', 'Evaluations', 'Hypervolume',
        str(path_res / f'Hypervolume{k}.png')
    )

    lines = [
        f'Execution time: {res.exec_time}',
        'Best solution found:',
        *[str(ind) for ind in res.X],
        'Classifiers:',
    ]

    for individual in res.X:
        is_normalize, meka_command, weka_command = IndividualUtils.get_commands(config, individual)
        lines.append(f"Normalize: {is_normalize}\n{meka_command}\n{weka_command}")

    lines.append(f"Function value:\n{res.F}")
    lines.append("F1 (macro averaged by label)")
    lines.append(format_list([-row[0] for row in res.F]))
    lines.append("Model size")
    lines.append(format_list([row[1] for row in res.F]))
    lines.append("Evaluation:")
    lines.append(format_list(n_evals))
    lines.append("Hypervolume:")
    lines.append(format_list(hv))
    lines.append("History:")

    for array in hist_F:
        coords = [f"{row[0]}, {row[-1]}" for row in array]
        lines.append(", ".join(coords))

    output_path = path_res / f'results{k}.txt'
    output_path.write_text("\n".join(lines) + "\n")


def save_results_test(k, dataset, list_points, results_file, pred_dir: pathlib.Path):
    algorithms_hyperparameters = AlgorithmsHyperparameters(dataset, str(results_file))

    for alg, point in list_points:
        algorithms_hyperparameters.add_metrics(
            k, point.norm, point.meka, point.weka,
            point.statistics, point.obj2, "success"
        )
        df_predictions = pd.DataFrame(point.predictions)
        df_predictions.to_csv(pred_dir / f"pred_{alg}_fold{k}.csv", index=False)

        algorithms_hyperparameters.to_file_selected_alg(alg)


if __name__ == "__main__":
    project_root = pathlib.Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(description="EMANUEL: Evolutionary Multi-objective Multi-label Classification")
    parser.add_argument('--n_run', type=int, default=1, help='Number of independent runs')
    parser.add_argument('--n_labels', type=int, default=7)
    parser.add_argument('--n_features', type=int, default=19)
    parser.add_argument('--is_dataset_sparse', action='store_true', default=False)
    parser.add_argument('--name_dataset', type=str, default='flags')
    parser.add_argument('--meka_classpath', type=str, default='./meu-meka-1.9.8/lib/')
    parser.add_argument('--java_command', type=str, default='java', help='Path to Java executable')
    parser.add_argument('--project', type=str, default=str(project_root), help='Project root directory')
    parser.add_argument('--k_folds', type=int, default=3)
    parser.add_argument('--n_process', type=int, default=3)
    parser.add_argument('--limit_mlc_time', type=int, default=15)
    parser.add_argument('--len_population', type=int, default=6)
    parser.add_argument('--number_generation', type=int, default=2)
    parser.add_argument('--max_time', type=int, default=120, help='Total max time per run (seconds)')
    args = parser.parse_args()

    # Default NSGA-II / termination parameters
    n_gene = 28
    termination_period = 10
    termination_tol = 0.001
    skip = 0

    project_dir = pathlib.Path(args.project)
    path_dataset = project_dir / "datasets" / args.name_dataset
    path_cache = ensure_dir(project_dir / "cache")
    path_log = ensure_dir(project_dir / "log")

    config = Configuration(args.n_features, args.n_labels)
    timer = TicToc()

    for run in range(1, args.n_run + 1):
        print(f'\n\nRun: {run}\n')

        log_file = path_log / f"log_{args.name_dataset}_{run}.txt"
        path_res = ensure_dir(project_dir / "results" / args.name_dataset / f"{args.name_dataset}{run}")
        path_res_pred = ensure_dir(path_res / "predictions")
        metrics_file = path_res / "metrics.csv"

        for k in range(args.k_folds):
            print(f'Fold: {k + 1}')
            timer.tic()

            problem = MLProblem(
                config,
                args.java_command,
                args.meka_classpath,
                k,
                args.n_process,
                args.limit_mlc_time,
                args.name_dataset,
                str(path_dataset),
                args.n_labels,
                str(log_file),
                str(metrics_file),
                str(path_cache)
            )

            algorithm = NSGA2(
                pop_size=args.len_population,
                sampling=MLSampling(config, n_gene, args.is_dataset_sparse),
                crossover=UniformCrossover(prob=0.5),
                mutation=MLMutation(0.05, config, args.is_dataset_sparse),
                eliminate_duplicates=NoDuplicateElimination()
            )

            termination = TerminateIfAny(
                MaximumGenerationTermination(args.number_generation),
                RobustTermination(MultiObjectiveSpaceTermination(tol=termination_tol, n_skip=skip), period=termination_period),
                TimeBasedTermination(max_time=args.max_time // args.k_folds)
            )

            res = minimize(
                problem,
                algorithm,
                termination,
                save_history=True,
                verbose=True
            )

            runtime = timer.tocvalue()
            print(f"Runtime: {runtime:.2f}s")
            print(res.F)

            save_validation_results_by_fold(config, res, k, path_res)

            validation_pareto_front = []
            for i in range(len(res.F)):
                macro_f1, model_size = res.F[i]
                individual = res.X[i]
                is_normalize, meka_command, weka_command = IndividualUtils.get_commands(config, individual)
                validation_pareto_front.append(Point(macro_f1, model_size, is_normalize, meka_command, weka_command))

            fnds = FNDS()
            fnds.execute(validation_pareto_front)
            pto_min = fnds.choose_point_by_min_obj2()
            pto_cent = fnds.choose_point_by_frugality()
            pto_max = fnds.choose_point_by_max_obj2()

            evaluate_test = EvaluateMLC(
                args.java_command,
                args.meka_classpath,
                k,
                args.n_process,
                args.name_dataset,
                str(path_dataset),
                args.is_dataset_sparse,
                args.n_labels
            )

            dict_points = {}
            if pto_min.obj1 != 0 and pto_min.obj2 != 1e9:
                dict_points["min"] = pto_min
            if pto_cent.obj1 != 0 and pto_cent.obj2 != 1e9:
                dict_points["cent"] = pto_cent
            if pto_max.obj1 != 0 and pto_max.obj2 != 1e9:
                dict_points["max"] = pto_max

            selected_multi_objective_test = evaluate_test.calc_points_test(dict_points)
            save_results_test(
                k,
                args.name_dataset,
                selected_multi_objective_test,
                path_res / "results_selected_algorithms_in_test.csv",
                path_res_pred
            )