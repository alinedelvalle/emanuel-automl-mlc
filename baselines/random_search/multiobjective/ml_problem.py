import os
import numpy as np

from multiobjective.pareto_front import Point, FNDS
from multiobjective.ml_sampling import MLSampling
from multiobjective.individual_utils import IndividualUtils
from multiobjective.ml_evaluation import evaluate_individual

from utils.algorithms_hyperparameters import AlgorithmsHyperparameters

import time
from multiprocessing import Pool

# Caso precise matar processos filhos do Java (opcional, veja explicação abaixo)
# conda install psutil
import psutil 


class MLProblem():

    def __init__(
        self,
        config,
        java_command,
        meka_classpath,
        n_processes,
        limit_mlc_time,
        total_time_limit,
        kfold,
        name_dataset,
        path_dataset,
        is_dataset_sparse,
        n_labels,
        metrics_file,
        cache_root="cache"
    ):

        # para gerar os algoritmo MLC aleatoriamente
        self.n_gene = 28

        self.config = config
        self.java_command = java_command
        self.meka_classpath = meka_classpath
        self.n_processes = n_processes

        self.limit_mlc_time = limit_mlc_time
        self.total_time_limit = total_time_limit

        self.kfold = kfold
        self.name_dataset = name_dataset
        self.path_dataset = path_dataset
        self.is_dataset_sparse = is_dataset_sparse
        self.n_labels = n_labels

        self.metrics_file = metrics_file
        self.algorithms_hyperparameters = AlgorithmsHyperparameters(self.name_dataset, self.metrics_file)

        # cache/dataset/fold_k
        self.cache_dir = os.path.join(
            cache_root,
            name_dataset,
            f"fold_{kfold}"
        )


    def _salvar_lote(self, lote):
        for r in lote:
            self.algorithms_hyperparameters.add_metrics(
                r["fold"], 
                r["normalize"], 
                r["meka"], 
                r["weka"], 
                r["metrics"], 
                r["model_size"], 
                r["status"]
            )
        
        self.algorithms_hyperparameters.to_file()


    def __getSampling(self, n_samples):
        params = []
        ml_sampling = MLSampling(self.config, self.n_gene, self.is_dataset_sparse)

        for i in range(n_samples):
            sample = ml_sampling.do()

            is_norm, meka_cmd, weka_cmd = IndividualUtils.get_commands(
                self.config, sample
            )

            params.append((
                is_norm,
                meka_cmd,
                weka_cmd,
                self.java_command,
                self.meka_classpath,
                self.limit_mlc_time,
                self.kfold,
                self.name_dataset,
                self.path_dataset,
                self.n_labels,
                self.cache_dir
            ))

        return params


    def __getMax(self, best_algorithm, list_points):
        melhor_f1 = abs(best_algorithm.obj1) if best_algorithm is not None else -1 #0
        for pto in list_points:
            valor_f1 = abs(pto.obj1)
            if melhor_f1 < valor_f1:
                melhor_f1 = valor_f1
                best_algorithm = pto
        return best_algorithm
    

    def __run(self, params, n_samples):
        res_buffer = []
        tamanho_lote = 100  # Salva em disco a cada 100 amostras concluídas
        total_salvos = 0

        best_algorithm = None
        list_points = []

        # fronteira de pareto
        fnds = FNDS()
        pareto_froint = []

        inicio = time.time()

        # Criamos o Pool sem o 'with' para ter controle total sobre o terminate()
        pool = Pool(processes=self.n_processes)

        try:
            # Envia todas as tarefas de forma assíncrona
            tarefas = [pool.apply_async(evaluate_individual, args=(p,)) for p in params]
            pool.close()  # Não aceita novas tarefas, apenas executa as enviadas

            while tarefas:
                # 1. Verifica condição de parada por TEMPO
                if (time.time() - inicio) >= self.total_time_limit:
                    print(f"Tempo limite de {self.total_time_limit}s atingido! Encerrando pool...")
                    break

                # 2. Coleta os resultados das tarefas que já terminaram
                pendentes = []
                for t in tarefas:
                    if t.ready():
                        res = t.get()
                        res_buffer.append(res)
                        # ponto para calcular a fronteira de pareto
                        if res.get("status") == "success" and res.get("objectives"):
                            pto = Point(
                                res["objectives"][0], 
                                res["objectives"][1], 
                                res["normalize"], 
                                res["meka"], 
                                res["weka"]
                            )
                            list_points.append(pto)
                    else:
                        pendentes.append(t)

                tarefas = pendentes

                # 3. Salva lotes
                if len(res_buffer) >= tamanho_lote:
                    self._salvar_lote(res_buffer)
                    total_salvos += len(res_buffer)
                    print(f"Checkpoint: {total_salvos} amostras salvas até agora.")
                    res_buffer.clear()  # Libera a memória RAM imediatamente!

                    best_algorithm = self.__getMax(best_algorithm, list_points)
                    list_points.extend(pareto_froint)
                    pareto_froint = fnds.execute(list_points) 
                    list_points.clear()

                # 4. Verifica condição de parada por ITERAÇÕES (todas concluídas)
                if not tarefas:
                    print(f"Todas as {n_samples} amostras foram avaliadas!")
                    break

                time.sleep(0.1)  # Evita uso excessivo de CPU no loop de monitoramento

        finally:
            # Mata processos filhos do Java (MEKA/Weka) antes de matar os workers Python
            for worker in pool._pool:
                try:
                    proc_pai = psutil.Process(worker.pid)
                    for proc_filho in proc_pai.children(recursive=True):
                        proc_filho.kill()
                except psutil.NoSuchProcess:
                    pass

            # Encerra imediatamente os workers do Pool
            pool.terminate()
            pool.join()

            # Salva o restante que ficou no buffer (ex: se sobraram 12 itens no final ou deu timeout)
            if res_buffer:
                self._salvar_lote(res_buffer)
                total_salvos += len(res_buffer)
                res_buffer.clear()
                print(f"Finalizado. Total de {total_salvos} amostras salvas.")

                best_algorithm = self.__getMax(best_algorithm, list_points)
                list_points.extend(pareto_froint)
                pareto_froint = fnds.execute(list_points) 
                list_points.clear()

        return best_algorithm, pareto_froint
    

    def evaluate(self, n_samples):
        params = self.__getSampling(n_samples)

        best_algorithm, pareto_front = self.__run(params, n_samples)

        return best_algorithm, pareto_front