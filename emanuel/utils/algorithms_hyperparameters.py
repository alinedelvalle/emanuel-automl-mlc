import os
import json
import numpy as np
import pandas as pd
from itertools import count


class AlgorithmsHyperparameters:

    METRIC_KEYS = [
        'Accuracy',
        'Jaccard index',
        'Hamming score',
        'Exact match',
        'Jaccard distance',
        'Hamming loss',
        'ZeroOne loss',
        'Harmonic score',
        'One error',
        'Rank loss',
        'Avg precision',
        'Log Loss (lim. L)',
        'Log Loss (lim. D)',
        'Micro Precision',
        'Micro Recall',
        'Macro Precision',
        'Macro Recall',
        'F1 (micro averaged)',
        'F1 (macro averaged by label)',
        'AUPRC (macro averaged)',
        'AUROC (macro averaged)',
        'Build Time',
        'Test Time',
        'Total Time',
        'Accuracy (per label)',
        'Harmonic (per label)',
        'Precision (per label)',
        'Recall (per label)',
        'avg. relevance (test set)',
        'avg. relevance (predicted)',
        'avg. relevance (difference)'
    ]

    def __init__(self, dataset_name, file_name):
        self.dataset_name = dataset_name
        self.file_name = file_name
        self._rows = []

        ultimo_id = self._get_last_id(file_name)
        self._header_written = ultimo_id > 0
        self._id_counter = count(start=ultimo_id + 1)


    @staticmethod
    def _get_last_id(file_name):
        """Retorna o último ID gravado no CSV sem carregar o arquivo inteiro na RAM."""
        if not os.path.exists(file_name) or os.path.getsize(file_name) == 0:
            return 0

        with open(file_name, "rb") as f:
            # Vai para o final do arquivo
            f.seek(0, os.SEEK_END)
            pos = f.tell() - 1

            # Ignora quebras de linha vazias no final do arquivo
            while pos > 0:
                f.seek(pos)
                if f.read(1) not in (b"\n", b"\r"):
                    break
                pos -= 1

            # Retrocede até encontrar a quebra de linha anterior (início da última linha)
            while pos > 0:
                f.seek(pos)
                if f.read(1) == b"\n":
                    break
                pos -= 1

            if pos == 0:
                f.seek(0)

            ultima_linha = f.readline().decode("utf-8", errors="ignore").strip()

        # Extrai a primeira coluna (id) separada por ';'
        primeiro_campo = ultima_linha.split(";")[0]
        if primeiro_campo.isdigit():
            return int(primeiro_campo)

        return 0


    def add_metrics(self, k, normalize, meka, weka, statistics, model_size, status):
        row = {
            "id": next(self._id_counter),
            "k": k,
            "normalize": normalize,
            "meka": meka,
            "weka": weka,
            "model size": model_size, 
            "status": status
        }

        for key in self.METRIC_KEYS:
            value = statistics.get(key)
            row[key] = self._normalize_value(value)

        self._rows.append(row)


    def to_file(self):
        if not self._rows:
            return

        df = pd.DataFrame(self._rows)
        df.insert(1, "Dataset", self.dataset_name)

        df.to_csv(
            self.file_name,
            sep=';',
            index=False,
            mode='a',
            header=not self._header_written
        )

        self._header_written = True
        self._rows.clear()

    def to_file_selected_alg(self, alg):
        if not self._rows:
            return

        df = pd.DataFrame(self._rows)
        df.insert(1, "Aalgorithm", alg)
        df.insert(1, "Dataset", self.dataset_name)

        df.to_csv(
            self.file_name,
            sep=';',
            index=False,
            mode='a',
            header=not self._header_written
        )

        self._header_written = True
        self._rows.clear()

    
    @staticmethod
    def _normalize_value(value):
        if value is None:
            return pd.NA

        # numpy scalar
        if isinstance(value, (np.floating, np.integer)):
            return float(value)

        # python scalar
        if isinstance(value, (int, float)):
            return float(value)

        # array / list → JSON
        if isinstance(value, (list, tuple, np.ndarray)):
            return json.dumps(list(value))

        # fallback (string, etc.)
        return str(value)