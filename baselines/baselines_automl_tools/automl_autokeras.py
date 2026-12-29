import os
import gc
import time
import uuid
import shutil
import argparse

import pandas as pd
import tensorflow as tf
import autokeras as ak
from tensorflow.keras.callbacks import EarlyStopping
from pytictoc import TicToc

from utils import *


class FoldTimeLimitCallback(tf.keras.callbacks.Callback):
    """Interrompe o treino do trial atual se o limite de tempo do fold for atingido."""
    def __init__(self, max_seconds, fold_start_time):
        super().__init__()
        self.max_seconds = max_seconds
        self.fold_start_time = fold_start_time

    def on_train_begin(self, logs=None):
        if (time.time() - self.fold_start_time) >= self.max_seconds:
            self.model.stop_training = True

    def on_epoch_end(self, epoch, logs=None):
        if (time.time() - self.fold_start_time) >= self.max_seconds:
            self.model.stop_training = True


if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=int, required=False, default=1)
    parser.add_argument('--k_folds', type=int, required=False, default=3)
    parser.add_argument('--n_labels', type=int, required=False, default=7)
    parser.add_argument('--dataset', type=str, required=False, default='flags')
    parser.add_argument('--project', type=str, required=False, default=script_dir)
    parser.add_argument('--max_trials', type=int, required=False, default=2)
    parser.add_argument('--epochs', type=int, required=False, default=3)
    parser.add_argument('--limit_time', type=int, required=False, default=None)

    args = parser.parse_args()

    # paths
    path_datasets = os.path.join(args.project, 'datasets', args.dataset, 'evaluation')
    path_results = os.path.join(args.project, 'results_autokeras')
    path_run = os.path.join(args.project, 'run_autokeras')
    os.makedirs(path_results, exist_ok=True)
    os.makedirs(path_run, exist_ok=True)

    exec_time_seconds_by_fold = (args.limit_time // args.k_folds) if args.limit_time else None

    df_metrics = pd.DataFrame(columns=METRICS)
    for k in range(args.k_folds):
        run_id = f"ak_{args.dataset}_run{args.run}_fold{k}_{uuid.uuid4()}"
        try:
            train_file = os.path.join(path_datasets, f'{args.dataset}_fold{k}_train.arff')
            test_file = os.path.join(path_datasets, f'{args.dataset}_fold{k}_test.arff')
            _, X_train, y_train = read_dataset(train_file, args.n_labels)
            _, X_test, y_test = read_dataset(test_file, args.n_labels)

            # Parada antecipada: se o val_loss não melhorar (1e-04) por 10 épocas consecutivas - para
            early_stop = EarlyStopping(
                monitor="val_loss",
                patience=10,
                min_delta=1e-4,
                restore_best_weights=True
            )

            callbacks = [early_stop]
            if exec_time_seconds_by_fold is not None:
                callbacks.append(
                    FoldTimeLimitCallback(
                        max_seconds=exec_time_seconds_by_fold,
                        fold_start_time=time.time()
                    )
                )

            autokeras = ak.StructuredDataClassifier(
                directory=path_run,
                project_name=run_id,
                multi_label=True,
                overwrite=True,
                max_trials=args.max_trials,
                # seed=k
            )

            # train
            timer = TicToc()
            timer.tic()
            try:
                autokeras.fit(
                    X_train,
                    y_train,
                    callbacks=callbacks,
                    epochs=args.epochs,
                )
            except StopIteration:
                print(f"[Fold {k}] Limite de tempo ({exec_time_seconds_by_fold}s) atingido.", flush=True)

            training_time = timer.tocvalue()

            # test (tratamento do limiar 0.5)
            timer.tic()
            raw_pred = autokeras.predict(X_test)
            y_pred = (raw_pred > 0.5).astype(int)
            test_time = timer.tocvalue()

            # model size
            model = autokeras.export_model()
            path_file_classifier = os.path.join(path_run, run_id, f'model_autokeras_{uuid.uuid4()}.keras')
            model.save(path_file_classifier)
            size_bytes = os.stat(path_file_classifier).st_size

            all_metrics = collect_and_persist_results(
                y_test, y_pred, size_bytes, training_time, test_time, "autokeras", k
            )
            df_metrics.loc[len(df_metrics)] = all_metrics

            # Salva resultados incrementalmente por fold
            output_csv = os.path.join(path_results, f'{args.dataset}_metrics_{args.run}.csv')
            df_metrics.to_csv(output_csv, index=False)

        except Exception as e:
            print(f"[ERRO Fold {k} - {args.dataset}] {type(e).__name__}: {e}", flush=True)

        finally:
            shutil.rmtree(os.path.join(path_run, run_id), ignore_errors=True)
            tf.keras.backend.clear_session()
            gc.collect()