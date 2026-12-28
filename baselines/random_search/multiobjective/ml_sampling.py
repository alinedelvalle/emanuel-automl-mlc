import numpy as np

class MLSampling():
    
    def __init__(self, config, n_gene, is_dataset_sparse=False):
        super().__init__()
        self.config = config # configuração de hiperarâmetros
        self.n_gene = n_gene # número de genes
        self.is_dataset_sparse = is_dataset_sparse # se datset é esparso        
     
    # retorna um indivíduo preenchido aleatoriamente    
    # o indivíduo é decodificado em um algoritmo MLC
    def do(self):
        # seleciona normalização
        if self.is_dataset_sparse == False:
            norm = np.random.randint(2)
        else:
            # dataset esparso não normaliza
            norm = np.random.randint(1)
        
        # seleciona valores dos demais genes
        algs_hips = np.random.randint(self.config.get_seed(), size=(self.n_gene - 1))
        
        # une os algoritmos e os hiperparâmetros selecionados
        X = np.append(norm, algs_hips)
        
        return X