import os
import gc
import shutil
import pathlib
import joblib
import uuid
import argparse
import tempfile
import traceback

import pandas as pd

from autosklearn.classification import AutoSklearnClassifier
from autosklearn.metrics import f1_macro
from pytictoc import TicToc
from utils import *


# -----------------------------------------------------------------------------------------------
def get_metric_result(cv_results):
    results = pd.DataFrame.from_dict(cv_results)
    if results.empty or "status" not in results.columns:
        return pd.DataFrame()
    results = results[results["status"] == "Success"]
    if results.empty:
        return pd.DataFrame()
    cols = ["rank_test_scores", "param_classifier:__choice__", "mean_test_score"]
    cols.extend([key for key in cv_results.keys() if key.startswith("metric_")])
    return results[cols]


def get_automl_output(automl):
    output_data = '-' * 30 + '\n'
    output_data += automl.sprint_statistics() + '\n'
    output_data += 'Metric CV results:\n'

    metric_df = get_metric_result(automl.cv_results_)
    output_data += (metric_df.to_string(index=False) if not metric_df.empty else "No successful models") + '\n\n'

    lb = automl.leaderboard()
    if lb.empty:
        output_data += 'Leaderboard vazio (nenhum modelo válido encontrado no tempo limite).\n\n'
        return output_data

    macro_f1_automl = 1 - lb['cost'].values[0]
    type_automl = lb['type'].values[0]

    output_data += f'Macro F1 (train): {macro_f1_automl}\n'
    output_data += f'Classifier: {type_automl}\n\n'

    # Detalhes (algoritmos e hiperparâmetros) do melhor modelo do ensemble
    modelId = lb['cost'].index[0]
    for run_key in automl.automl_.runhistory_.data:
        if 'num_run' in automl.automl_.runhistory_.data[run_key].additional_info:
            num_run = automl.automl_.runhistory_.data[run_key].additional_info['num_run']
            if num_run == modelId:
                output_data += str(automl.automl_.runhistory_.ids_config[run_key.config_id]) + '\n'
                break

    return output_data
# -----------------------------------------------------------------------------------------------


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=int, required=False, default=1)
    parser.add_argument('--k_folds', type=int, required=False, default=3)
    parser.add_argument('--n_labels', type=int, required=False, default=7)
    parser.add_argument('--dataset', type=str, required=False, default='flags')
    parser.add_argument('--limit_time', type=int, required=False, default=120) # segundos totais
    parser.add_argument('--limit_time_classifier', type=int, required=False, default=30) # segundos por modelo
    parser.add_argument('--memory_limit', type=int, required=False, default=4500) # MB POR WORKER (ex: 4500 * 5 workers + margem <= 32GB)
    parser.add_argument('--n_cpu', type=int, required=False, default=3)
    parser.add_argument('--project', type=str, required=False, default=script_dir)

    args = parser.parse_args()

    # Caminhos locais (com os.sep no final para compatibilidade com utils.py)
    path_dataset = os.path.join(args.project, 'datasets', args.dataset, 'evaluation') + os.sep

    # Pasta run_autosklearn/ e subpasta temp/ locais no projeto
    path_run = os.path.join(args.project, 'run_autosklearn') + os.sep
    os.makedirs(path_run, exist_ok=True)

    temp_dir = os.path.join(tempfile.gettempdir(), 'autosklearn_temp')
    os.makedirs(temp_dir, exist_ok=True)

    # Pasta results_autosklearn/ no projeto
    path_results = os.path.join(args.project, 'results_autosklearn') + os.sep
    os.makedirs(path_results, exist_ok=True)

    list_f1 = []
    df_metrics = pd.DataFrame(columns=METRICS)
    output_data = f'Limit time: {args.limit_time}\n'

    for k in range(args.k_folds):
        uid = str(uuid.uuid4())[:8]
        tmp_run = os.path.join(temp_dir, f"tmp_{uid}")

        X_train, y_train, X_test, y_test = read_arff_dataset(path_dataset, args.dataset, args.n_labels, k)

        automl = None
        try:
            automl = AutoSklearnClassifier(
                metric=f1_macro,
                time_left_for_this_task=args.limit_time // args.k_folds,
                per_run_time_limit=args.limit_time_classifier,
                resampling_strategy='holdout',
                resampling_strategy_arguments={'train_size': 0.7},
                n_jobs=args.n_cpu,
                memory_limit=args.memory_limit,
                seed=args.run,
                tmp_folder=tmp_run,
                delete_tmp_folder_after_terminate=True,
            )

            # Treino
            timer = TicToc()
            timer.tic()
            automl.fit(X_train, y_train)
            training_time = timer.tocvalue()

            # Teste
            timer.tic()
            y_pred = automl.predict(X_test)
            test_time = timer.tocvalue()

            # Tamanho do modelo (ensemble)
            models_with_weights = automl.get_models_with_weights()
            path_file_classifier = os.path.join(path_run, f'model_autosklearn_{uuid.uuid4()}.pkl')
            joblib.dump(models_with_weights, path_file_classifier)
            model_size = os.stat(path_file_classifier).st_size
            remove_file(path_file_classifier)

            # Coleta de métricas
            all_metrics = collect_and_persist_results(
                y_test, y_pred, model_size, training_time, test_time, "autosklearn", k
            )
            df_metrics.loc[len(df_metrics)] = all_metrics

            f1 = all_metrics['f1_score_macro']
            list_f1.append(f1)

            output_data += get_automl_output(automl)

        except Exception as e:
            print(f'[Fold {k}] Erro ao executar autosklearn para {args.dataset} (run={args.run}): {str(e)}')
            traceback.print_exc()
            output_data += f'\n[Fold {k}] Falha na execução: {str(e)}\n'
            list_f1.append(0.0)

        finally:
            if os.path.exists(tmp_run):
                shutil.rmtree(tmp_run, ignore_errors=True)
            if automl is not None:
                del automl
            del X_train, y_train, X_test, y_test
            gc.collect()

    mean_f1 = sum(list_f1) / args.k_folds if args.k_folds > 0 else 0.0
    output_data = f'Macro F-score (test): {list_f1}\n' + output_data
    output_data = f'Mean values:\nMacro F1 (test): {mean_f1}\n' + output_data

    # Salva resultados finais
    output_path = pathlib.Path(os.path.join(path_results, f'{args.dataset}_output_{args.run}.txt'))
    output_path.write_text(output_data)
    df_metrics.to_csv(os.path.join(path_results, f'{args.dataset}_metrics_{args.run}.csv'), index=False)