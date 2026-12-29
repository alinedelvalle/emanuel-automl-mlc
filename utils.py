import os
import shutil
import tarfile

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from skmultilearn.dataset import load_from_arff


def get_dataset(dataset, is_sparse_dataset, n_labels):
    X, y = load_from_arff(
        dataset,
        label_count=n_labels,
        label_location='end',
        load_sparse=is_sparse_dataset,
        return_attribute_definitions=False
    )
    return X, y


METRICS = [
    "fold",
    "subset_accuracy",
    "f1_score_macro",
    "f1_score_micro",
    "f1_score_weighted",
    "precision_macro",
    "precision_micro",
    "recall_macro",
    "recall_micro",
    "hamming_loss",
    "model_size",
    "fit_predict_time",
]


def calculate_score(metric, y_true, y_pred, **kwargs):
    try:
        return metric(y_true, y_pred, **kwargs)
    except Exception:
        return -1.0


def collect_and_persist_results(y_test, y_pred, model_size, fit_predict_time, k):
    this_result = {
        "fold":              k,
        "subset_accuracy":   calculate_score(accuracy_score, y_test, y_pred),
        "f1_score_macro":    calculate_score(f1_score, y_test, y_pred, average="macro", zero_division=0),
        "f1_score_micro":    calculate_score(f1_score, y_test, y_pred, average="micro", zero_division=0),
        "f1_score_weighted": calculate_score(f1_score, y_test, y_pred, average="weighted", zero_division=0),
        "precision_macro":   calculate_score(precision_score, y_test, y_pred, average="macro", zero_division=0),
        "precision_micro":   calculate_score(precision_score, y_test, y_pred, average="micro", zero_division=0),
        "recall_macro":      calculate_score(recall_score, y_test, y_pred, average="macro", zero_division=0),
        "recall_micro":      calculate_score(recall_score, y_test, y_pred, average="micro", zero_division=0),
        "hamming_loss":      calculate_score(hamming_loss, y_test, y_pred),
        "model_size":        model_size,
        "fit_predict_time":  fit_predict_time,
    }
    return this_result


def get_dir_size(path):
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total


def create_dir(destination, name_dir):
    os.makedirs(os.path.join(destination, name_dir), exist_ok=True)


def copy_file(source_file, destination_file):
    shutil.copy2(source_file, destination_file)


def remove_file(file_path):
    if os.path.isfile(file_path) or os.path.islink(file_path):
        os.remove(file_path)


def remove_all_files_and_folders(folder_path):
    if not os.path.isdir(folder_path):
        raise ValueError(f"Caminho inválido: {folder_path}")

    for item in os.listdir(folder_path):
        item_path = os.path.join(folder_path, item)
        if os.path.isfile(item_path) or os.path.islink(item_path):
            os.remove(item_path)
        elif os.path.isdir(item_path):
            shutil.rmtree(item_path)


def descompress_file(file, destination):
    with tarfile.open(file) as tar:
        tar.extractall(destination)