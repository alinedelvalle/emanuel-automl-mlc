import arff

import os, shutil, tarfile

import numpy as np
import pandas as pd

from sklearn.metrics import *

import scipy
from skmultilearn.dataset import load_from_arff


METRICS = ["fold",
        "accuracy_score",
        "average_precision_score",
        "balanced_accuracy_score",
        "cohen_kappa_score",
        "f1_score_macro",
        "f1_score_micro",
        "f1_score_weighted",
        "matthews_corrcoef",
        "precision_score",
        "recall_score",
        "roc_auc_score",
        "coverage_error",
        "label_ranking_average_precision_score",
        "label_ranking_loss",
        "hamming_loss",
        "model_size",
        "training_time",
        "test_time"]


def read_dataset(path_dataset, n_labels):
    arff_frame = arff.load(
        open(path_dataset, 'r'), encode_nominal=False, return_type=arff.DENSE  
    )

    attributes_names_types = np.array(arff_frame['attributes'], dtype=object)
    attributes_names = [attr_name for attr_name, attr_type in attributes_names_types]
    values = np.array(arff_frame['data'], dtype=object)

    X = values[:, :-n_labels]
    y = values[:, -n_labels:]

    dfX = pd.DataFrame(X, columns=attributes_names[:-n_labels])
    dfy = pd.DataFrame(y, columns=attributes_names[-n_labels:])
    dfy = dfy.astype(int)

    return attributes_names_types, dfX, dfy 


def read_dataset_df(path_dataset, n_labels):
    arff_frame = arff.load(
        open(path_dataset, 'r'), encode_nominal=False, return_type=arff.DENSE  
    )

    attributes_names_types = np.array(arff_frame['attributes'], dtype=object)
    attributes_names = [attr_name for attr_name, attr_type in attributes_names_types]
    values = np.array(arff_frame['data'], dtype=object)

    df = pd.DataFrame(values, columns=attributes_names)
    df.iloc[:, -n_labels:] = df.iloc[:, -n_labels:].astype(int)

    return df


def read_arff_dataset(path_dataset, name_dataset, n_labels, k):
    X_train, y_train, _, _ = load_from_arff(
        path_dataset+'/'+name_dataset+'_fold'+str(k)+'_train.arff',
        label_count=n_labels,
        label_location='end',
        load_sparse=False,
        return_attribute_definitions=True
    )

    X_test, y_test, _, _ = load_from_arff(
        path_dataset+'/'+name_dataset+'_fold'+str(k)+'_test.arff',
        label_count=n_labels,
        label_location='end',
        load_sparse=False,
        return_attribute_definitions=True
    )

    return scipy.sparse.csr_matrix(X_train), scipy.sparse.csr_matrix(y_train), scipy.sparse.csr_matrix(X_test), scipy.sparse.csr_matrix(y_test)


def calculate_score(metric, y_true, y_pred, **kwargs):
    try:
        return metric(y_true, y_pred, **kwargs)
    except Exception as e:
        print(f"Erro ao calcular métrica {metric.__name__}: {e}")
        return -1.0
     

def collect_and_persist_results(y_test, y_pred, model_size, training_time, test_time, framework, k):
    if scipy.sparse.issparse(y_test):
        y_test = y_test.toarray()
    if scipy.sparse.issparse(y_pred):
        y_pred = y_pred.toarray()

    y_test = np.asarray(y_test)
    y_pred = np.asarray(y_pred)

    this_result = {
        "fold":                                     k,
        "accuracy_score":                           calculate_score(accuracy_score, y_test, y_pred),
        "average_precision_score":                  calculate_score(average_precision_score, y_test, y_pred),
        "balanced_accuracy_score":                  calculate_score(balanced_accuracy_score, y_test, y_pred),
        "cohen_kappa_score":                        calculate_score(cohen_kappa_score, y_test, y_pred),
        "f1_score_macro":                           calculate_score(f1_score, y_test, y_pred, average="macro"),
        "f1_score_micro":                           calculate_score(f1_score, y_test, y_pred, average="micro"),
        "f1_score_weighted":                        calculate_score(f1_score, y_test, y_pred, average="weighted"),
        "matthews_corrcoef":                        calculate_score(matthews_corrcoef, y_test, y_pred),
        "precision_score":                          calculate_score(precision_score, y_test, y_pred),
        "recall_score":                             calculate_score(recall_score, y_test, y_pred),
        "roc_auc_score":                            calculate_score(roc_auc_score, y_test, y_pred),
        "coverage_error":                           calculate_score(coverage_error, y_test, y_pred),
        "label_ranking_average_precision_score":    calculate_score(label_ranking_average_precision_score, y_test, y_pred),
        "label_ranking_loss":                       calculate_score(label_ranking_loss, y_test, y_pred),
        "hamming_loss":                             calculate_score(hamming_loss, y_test, y_pred),
        "model_size":                               model_size,
        "training_time":                            training_time,
        "test_time":                                test_time
    }
	
    print(f"\n\n{'*' * 80}\n{framework} => {this_result}\n{'*' * 80}\n\n")
	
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
    cmd = 'if [ ! -d '+destination+'/'+name_dir+' ]\nthen\n\tmkdir '+destination+'/'+name_dir+'\nfi'
    os.system(cmd)


def copy_file(source_folder, destination_folder):
    cmd = 'cp '+source_folder+' '+destination_folder
    os.system(cmd) 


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
    file = tarfile.open(file)
    file.extractall(destination)
    file.close()