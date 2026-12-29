import os
import uuid
import argparse
import pandas as pd

from autogluon.tabular import TabularDataset, TabularPredictor
from autogluon.common.utils.utils import setup_outputdir
from autogluon.core.utils.loaders import load_pkl
from autogluon.core.utils.savers import save_pkl
from pytictoc import TicToc

from utils import *


####################################################################################
# https://auto.gluon.ai/0.3.1/tutorials/tabular_prediction/tabular-multilabel.html #
####################################################################################

class MultilabelPredictor():
    """ Tabular Predictor for predicting multiple columns in table.
        Creates multiple TabularPredictor objects which you can also use individually.
        You can access the TabularPredictor for a particular label via: `multilabel_predictor.get_predictor(label_i)`
    """

    multi_predictor_file = 'multilabel_predictor.pkl'

    def __init__(self, labels, path, problem_types=None, eval_metrics=None, consider_labels_correlation=True, **kwargs):
        if len(labels) < 2:
            raise ValueError("MultilabelPredictor is only intended for predicting MULTIPLE labels (columns), use TabularPredictor for predicting one label (column).")
        self.path = setup_outputdir(path, warn_if_exist=False)
        self.labels = labels
        self.consider_labels_correlation = consider_labels_correlation
        self.predictors = {}
        if eval_metrics is None:
            self.eval_metrics = {}
        else:
            self.eval_metrics = {labels[i]: eval_metrics[i] for i in range(len(labels))}
        problem_type = None
        eval_metric = None
        for i in range(len(labels)):
            label = labels[i]
            path_i = os.path.join(self.path, "Predictor_" + label)
            if problem_types is not None:
                problem_type = problem_types[i]
            if eval_metrics is not None:
                eval_metric = self.eval_metrics[label]
            self.predictors[label] = TabularPredictor(label=label, problem_type=problem_type, eval_metric=eval_metric, path=path_i, **kwargs)

    def fit(self, train_data, tuning_data=None, **kwargs):
        if isinstance(train_data, str):
            train_data = TabularDataset(train_data)
        if tuning_data is not None and isinstance(tuning_data, str):
            tuning_data = TabularDataset(tuning_data)
        train_data_og = train_data.copy()
        if tuning_data is not None:
            tuning_data_og = tuning_data.copy()
        else:
            tuning_data_og = None
        save_metrics = len(self.eval_metrics) == 0
        for i in range(len(self.labels)):
            label = self.labels[i]
            predictor = self.get_predictor(label)
            if not self.consider_labels_correlation:
                labels_to_drop = [l for l in self.labels if l != label]
            else:
                labels_to_drop = [self.labels[j] for j in range(i + 1, len(self.labels))]
            train_data = train_data_og.drop(labels_to_drop, axis=1)
            if tuning_data is not None:
                tuning_data = tuning_data_og.drop(labels_to_drop, axis=1)
            print(f"Fitting TabularPredictor for label: {label} ...")
            predictor.fit(train_data=train_data, tuning_data=tuning_data, **kwargs)
            self.predictors[label] = predictor.path
            if save_metrics:
                self.eval_metrics[label] = predictor.eval_metric
        self.save()

    def predict(self, data, **kwargs):
        return self._predict(data, as_proba=False, **kwargs)

    def predict_proba(self, data, **kwargs):
        return self._predict(data, as_proba=True, **kwargs)

    def evaluate(self, data, **kwargs):
        data = self._get_data(data)
        eval_dict = {}
        for label in self.labels:
            print(f"Evaluating TabularPredictor for label: {label} ...")
            predictor = self.get_predictor(label)
            eval_dict[label] = predictor.evaluate(data, **kwargs)
            if self.consider_labels_correlation:
                data[label] = predictor.predict(data, **kwargs)
        return eval_dict

    def save(self):
        for label in self.labels:
            if not isinstance(self.predictors[label], str):
                self.predictors[label] = self.predictors[label].path
        save_pkl.save(path=os.path.join(self.path, self.multi_predictor_file), object=self)
        print(f"MultilabelPredictor saved to disk. Load with: MultilabelPredictor.load('{self.path}')")

    @classmethod
    def load(cls, path):
        path = os.path.expanduser(path)
        return load_pkl.load(path=os.path.join(path, cls.multi_predictor_file))

    def get_predictor(self, label):
        predictor = self.predictors[label]
        if isinstance(predictor, str):
            return TabularPredictor.load(path=predictor)
        return predictor

    def _get_data(self, data):
        if isinstance(data, str):
            return TabularDataset(data)
        return data.copy()

    def _predict(self, data, as_proba=False, **kwargs):
        data = self._get_data(data)
        if as_proba:
            predproba_dict = {}
        for label in self.labels:
            print(f"Predicting with TabularPredictor for label: {label} ...")
            predictor = self.get_predictor(label)
            if as_proba:
                predproba_dict[label] = predictor.predict_proba(data, as_multiclass=True, **kwargs)
            data[label] = predictor.predict(data, **kwargs)
        if not as_proba:
            return data[self.labels]
        else:
            return predproba_dict


if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=int, required=False, default=1)
    parser.add_argument('--k_folds', type=int, required=False, default=3)
    parser.add_argument('--n_labels', type=int, required=False, default=7)
    parser.add_argument('--dataset', type=str, required=False, default='flags')
    # segundos - limite máximo, pode terminar antes
    parser.add_argument('--limit_time', type=int, required=False, default=180)
    parser.add_argument('--n_cpus', type=int, required=False, default=4)
    parser.add_argument('--memory_limit_gb', type=int, required=False, default=9)
    parser.add_argument('--project', type=str, required=False, default=script_dir)

    args = parser.parse_args()

    # paths locais
    path_dataset = os.path.join(args.project, 'datasets', args.dataset, 'evaluation')
    path_run = os.path.join(args.project, 'run_autogluon', 'models')
    path_results = os.path.join(args.project, 'results_autogluon')
    os.makedirs(path_run, exist_ok=True)
    os.makedirs(path_results, exist_ok=True)

    df_metrics = pd.DataFrame(columns=METRICS)
    for k in range(args.k_folds):
        train_file = os.path.join(path_dataset, f'{args.dataset}_fold{k}_train.arff')
        test_file = os.path.join(path_dataset, f'{args.dataset}_fold{k}_test.arff')
        _, X_train, y_train = read_dataset(train_file, args.n_labels)
        _, X_test, y_test = read_dataset(test_file, args.n_labels)

        # garante tipos numéricos
        y_train = y_train.astype(int)
        y_test = y_test.astype(int)

        train_df = pd.concat([X_train, y_train], axis='columns')
        test_df = pd.concat([X_test, y_test], axis='columns')
        print(train_df.shape, test_df.shape, flush=True)

        # ordem determinística das colunas
        feature_cols = list(X_train.columns)
        list_labels = list(y_train.columns)

        # separa rótulos constantes (só 0 ou só 1 no treino) dos válidos
        valid_labels = [col for col in list_labels if y_train[col].nunique() >= 2]
        const_labels = [col for col in list_labels if y_train[col].nunique() < 2]

        if const_labels:
            print(f"[Fold {k}] Rótulos constantes ignorados no treino: {len(const_labels)} -> {const_labels}", flush=True)

        # DataFrame para guardar predições dos rótulos constantes
        y_pred_const = pd.DataFrame(index=test_df.index)
        for col in const_labels:
            # preenche com o único valor existente no treino (ex.: 0)
            y_pred_const[col] = int(y_train[col].iloc[0])

        training_time = 0.0
        test_time = 0.0
        size_bytes = 0

        if valid_labels:
            list_problem_types = ['binary'] * len(valid_labels)
            list_eval_metrics = ['f1_macro'] * len(valid_labels)
            path = os.path.join(path_run, f'Autogluon-{uuid.uuid4()}')
            exec_time_seconds_by_fold = args.limit_time // args.k_folds
            exec_time_seconds_actual = max(1, exec_time_seconds_by_fold // len(valid_labels))

            # mantém no train_df apenas features + rótulos válidos
            train_df_valid = train_df[feature_cols + valid_labels]

            clf = MultilabelPredictor(
                labels=valid_labels,
                problem_types=list_problem_types,
                eval_metrics=list_eval_metrics,
                path=path
            )

            # treino
            timer = TicToc()
            timer.tic()
            clf.fit(
                time_limit=exec_time_seconds_actual,
                train_data=train_df_valid,
                num_cpus=args.n_cpus,
                memory_limit=args.memory_limit_gb,
                keep_only_best=True,
                save_space=True
            )
            training_time = timer.tocvalue()

            # remove modelos, mantendo apenas os melhores
            for label in clf.labels:
                predictor = clf.get_predictor(label)
                predictor.delete_models(models_to_keep='best', dry_run=False)

            # test
            timer.tic()
            y_pred_valid = clf.predict(test_df[feature_cols])[valid_labels]
            test_time = timer.tocvalue()

            # tamanho do modelo
            size_bytes = get_dir_size(path_run)

            # junta predições válidas + constantes na ordem original
            y_pred = pd.concat([y_pred_valid, y_pred_const], axis='columns')[list_labels]
        else:
            # caso extremo em que todos os rótulos do fold são constantes
            y_pred = y_pred_const[list_labels]

        # garante tipos inteiros compatíveis com o y_test
        y_pred = y_pred.astype(int)

        # métricas
        all_metrics = collect_and_persist_results(
            y_test[list_labels], y_pred, size_bytes, training_time, test_time, "autogluon", k
        )
        df_metrics.loc[len(df_metrics)] = all_metrics

        remove_all_files_and_folders(path_run)

    # salva resultados
    output_csv = os.path.join(path_results, f'{args.dataset}_metrics_{args.run}.csv')
    df_metrics.to_csv(output_csv, index=False)