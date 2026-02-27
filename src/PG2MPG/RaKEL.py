
import numpy as np
import pandas as pd
import math

from PG.RHC import RHC
from Common import multilabelClassification
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

class RaKEL:
    """
      Transformación RaKEL + PG multiclase + dos modos de estudio (análogos a Plain2):

    - StudyII:  (RaKEL -> PG multiclase -> kNN multiclase -> decodificar -> votación/umbral)  [cls == 'LabelPowerset']
    - StudyIIb: (RaKEL -> PG multiclase -> volver a conjunto reducido multietiqueta -> clasificador multietiqueta) [cls in {'MLkNN','BRkNNaClassifier'}]

    Notas:
    - Internamente, RaKEL construye m subconjuntos de etiquetas de tamaño labelset_size.
    - Para cada subconjunto, codificamos el vector parcial de etiquetas en un identificador multiclase (LP sobre el subconjunto).
    - Aplicamos un método PG multiclase a (X, y_subset_multiclase).
    - Guardamos (X_red, y_red_subset_multiclase, y_red_full_multietiqueta) por modelo en disco.
    """
    
    @staticmethod
    def resolve_labelset_size(labelset_param, n_labels: int) -> int:
        """
        labelset_param puede venir como:
        - fracción en [0,1] (p.ej. 0.2)
        - porcentaje en [1,100] (p.ej. 20, 40, 60, 80)

        Devuelve k = ceil(p * n_labels), acotado a [1, n_labels].
        """
        p = float(labelset_param)
        if p > 1.0:
            p /= 100.0
        p = max(0.0, min(1.0, p))
        k = int(math.ceil(p * int(n_labels)))
        return max(1, min(int(n_labels), k))
    
    
    #def getFileName(param_dict):
    #    pg = param_dict['PG']
    #    return f"RaKEL_PG-{pg.getFileName(param_dict['PG_param'])}_k{param_dict['labelset_size']}_m{param_dict['model_count']}"

    @staticmethod
    def getFileName(param_dict):
        pg = param_dict['PG']

        ls = float(param_dict['labelset_size'])
        # si ls <= 1.0 interpretamos fracción (0.2 => 20%)
        # si ls > 1.0 interpretamos porcentaje (20 => 20%)
        p_int = int(round(ls * 100)) if ls <= 1.0 else int(round(ls))

        return f"RaKEL_PG-{pg.getFileName(param_dict['PG_param'])}_p{p_int}_m{param_dict['model_count']}"




    @staticmethod
    def getParameterDictionary():
        param_dict = dict()
        param_dict['PG'] = RHC
        param_dict['PG_param'] = param_dict['PG'].getParameterDictionary()
        # RaKEL params:  PArametros por defecto, pueden ser sobreescritos por argumentos de línea de comandos
        param_dict['labelset_size'] = 0.2
        param_dict['model_count'] = 10
        param_dict['threshold'] = 0.5
        param_dict['seed'] = 0
        return param_dict

    def processParameters(self, param_dict):
        self.PG = param_dict['PG']()
        self.PG_param = param_dict['PG_param']
        #self.labelset_size = int(param_dict['labelset_size'])
        self.labelset_size = float(param_dict['labelset_size'])  # porcentaje (0.2 o 20)
        self.model_count = int(param_dict['model_count'])
        self.threshold = float(param_dict['threshold'])
        self.seed = int(param_dict['seed'])
        return

    @staticmethod
    def _subset_pattern_to_class_id(sub_y_row: np.ndarray) -> int:
        # sub_y_row is binary vector length k
        # encode as integer from bits (little-endian)
        out = 0
        for j, b in enumerate(sub_y_row.astype(int).tolist()):
            out |= (b & 1) << j
        return out

    @staticmethod
    def _class_id_to_subset_pattern(class_id: int, k: int) -> np.ndarray:
        bits = [(class_id >> j) & 1 for j in range(k)]
        return np.array(bits, dtype=int)

    @staticmethod
    def _row_hash(x: np.ndarray) -> tuple:
        # Use tuple of floats for hashing. Assumes exact match after CSV roundtrip.
        return tuple(x.tolist())

    def _make_label_subsets(self, n_labels: int):
        rng = np.random.default_rng(self.seed)
        subsets = []
        for _ in range(self.model_count):
            #subsets.append(np.sort(rng.choice(n_labels, size=self.labelset_size, replace=False)).astype(int))
            subsets.append(np.sort(rng.choice(n_labels, size=self.labelset_size_resolved, replace=False)).astype(int))
        return subsets

    def reduceSet(self, X_train: np.ndarray, y_train: np.ndarray, param_dict: dict):
        """
        Returns:
            subsets: list[np.ndarray] of shape (labelset_size,)
            reduced: list of dicts with keys: X_red, y_red_mc, y_red_ml
        """
        self.processParameters(param_dict)

        X = np.asarray(X_train)
        Y = np.asarray(y_train)
        n_labels = Y.shape[1]
        self.labelset_size_resolved = self.resolve_labelset_size(self.labelset_size, n_labels)

        # Build mapping from X row -> original index (best effort)
        # NOTE: if there are duplicate rows, later duplicates will overwrite earlier ones.
        row_to_idx = {self._row_hash(X[i]): i for i in range(X.shape[0])}

        subsets = self._make_label_subsets(n_labels)
        reduced = []

        for s in subsets:
            #subY = Y[:, s]
            #y_mc = np.array([self._subset_pattern_to_class_id(subY[i]) for i in range(subY.shape[0])], dtype=int)
 
            # De aquí
#            subY = Y[:, s].astype(int)#

            # LP estándar: asigna IDs contiguos 0..C-1 SOLO a combinaciones observadas
#            pat_to_id = {}
#            inv_map = []  # inv_map[id] = tuple patrón (0/1) longitud |s|
#            y_mc = np.empty(subY.shape[0], dtype=int)

#            for i in range(subY.shape[0]):
#                pat = tuple(subY[i].tolist())
#                if pat not in pat_to_id:
#                    pat_to_id[pat] = len(inv_map)
#                    inv_map.append(pat)
#                y_mc[i] = pat_to_id[pat]#

#            inv_map = np.array(inv_map, dtype=int)  # (C, |s|)
            #hasta aquí

            #subY = Y[:, s].astype(int)
            subY = Y[:, s]   # sin astype(int), para que str(...) sea idéntico a Plain2
            # Construimos etiquetas LP exactamente como strings (como suele hacer Plain2)
            labels_str = [str(subY[i]) for i in range(subY.shape[0])]
            le = LabelEncoder()
            le.fit(labels_str)

            # IDs contiguos 0..C-1
            y_mc = le.transform(labels_str).astype(int)

            # inv_map en el mismo orden de le.classes_
            #inv_map = []
            #for cls in le.classes_:
            #    bits = np.fromstring(cls.strip("[]"), sep=" ", dtype=int)
            #    inv_map.append(bits)
            #inv_map = np.vstack(inv_map).astype(int)  # (C, |s|)

            inv_map = []
            for cls in le.classes_:
                # cls puede ser "[0. 1. 0.]" o "[0 1 0]"
                vals = np.fromstring(cls.strip("[]"), sep=" ", dtype=float)
                bits = np.rint(vals).astype(int)  # redondeo seguro a 0/1
                inv_map.append(bits)
            inv_map = np.vstack(inv_map).astype(int)
           
            X_red, y_red_mc = self.PG.reduceSet(X.copy(), y_mc.copy(), param_dict=self.PG_param)

            # Recover multilabel full y for reduced prototypes by matching X rows back to original
            idxs = []
            for i in range(X_red.shape[0]):
                idxs.append(row_to_idx.get(self._row_hash(X_red[i]), None))
            # If a row couldn't be matched, we fallback to zeros (should be rare)
            y_red_ml = np.zeros((X_red.shape[0], n_labels), dtype=int)
            for i, idx in enumerate(idxs):
                if idx is not None:
                    y_red_ml[i] = Y[idx]

            #reduced.append({"X_red": X_red, "y_red_mc": y_red_mc, "y_red_ml": y_red_ml})
            reduced.append({"X_red": X_red, "y_red_mc": y_red_mc, "y_red_ml": y_red_ml, "inv_map": inv_map})
        return subsets, reduced




    def classify(self, X_test: np.ndarray, reduced_files: dict, classifier: str, n_neigh: int,
                subsets: list, threshold: float = None):
        """
        reduced_files: dict with keys:
            'X_files': list[str], 'y_mc_files': list[str], 'y_ml_files': list[str]
        classifier:
            - 'LabelPowerset' => StudyII (multiclass kNN per model + vote/threshold)
            - otherwise       => StudyII(b) (multilabel kNN on union reduced set)
        """
        if threshold is None:
            threshold = self.threshold

        # Read reduced sets
        X_list = [np.array(pd.read_csv(f, sep=',', header=None, compression='gzip'))
                for f in reduced_files['X_files']]
        ymc_list = [np.array(pd.read_csv(f, sep=',', header=None, compression='gzip')).ravel()
                    for f in reduced_files['y_mc_files']]
        yml_list = [np.array(pd.read_csv(f, sep=',', header=None, compression='gzip'))
                    for f in reduced_files['y_ml_files']]

        inv_map_list = [np.load(f, allow_pickle=True) for f in reduced_files['map_files']]
        n_labels = yml_list[0].shape[1]

        # --- Size como en Plain1: promedio del tamaño de los conjuntos reducidos por subproblema ---
        sizes_per_model = [X.shape[0] for X in X_list]
        avg_size = float(np.mean(sizes_per_model))  # <-- esto es lo que reportaremos como "size"

        # Suitable k value (avoid too large for tiny reduced sets)
        # for StudyII we need per-model k
        if classifier == 'LabelPowerset':
            votes = np.zeros((X_test.shape[0], n_labels), dtype=float)
            counts = np.zeros(n_labels, dtype=float)

            for X_red, y_red_mc, inv_map, s in zip(X_list, ymc_list, inv_map_list, subsets):
                s = np.asarray(s, dtype=np.int64)
                #k = min(n_neigh, X_red.shape[0] // 2) if X_red.shape[0] // 2 >= 1 else 1
                k = min(n_neigh, X_red.shape[0])
                k = max(1, k)
                knn = KNeighborsClassifier(n_neighbors=k)
                knn.fit(X_red, y_red_mc)
                pred_mc = knn.predict(X_test)

                for i in range(X_test.shape[0]):
                    votes[i, s] += inv_map[int(pred_mc[i])]

                counts[s] += 1.0

            # Avoid division by zero (labels that never appear in subsets)
            counts[counts == 0] = 1.0
            frac = votes / counts[None, :]
            y_pred = (frac >= threshold).astype(int)

            # IMPORTANT: size reportado como promedio (Plain1-style)
            return y_pred, avg_size

        # StudyII(b): merge reduced sets back to one multilabel set and use multilabel classifier
        # Concatenate and drop duplicate X rows (best effort)
        X_all = np.vstack(X_list) if len(X_list) > 1 else X_list[0]
        Y_all = np.vstack(yml_list) if len(yml_list) > 1 else yml_list[0]

        # Deduplicate by hashing rows
        seen = {}
        keep_idx = []
        for i in range(X_all.shape[0]):
            h = self._row_hash(X_all[i])
            if h not in seen:
                seen[h] = i
                keep_idx.append(i)

        X_union = X_all[keep_idx]
        Y_union = Y_all[keep_idx]

        #k = min(n_neigh, X_union.shape[0] // 2) if X_union.shape[0] // 2 >= 1 else 1
        k = min(n_neigh, X_union.shape[0])
        k = max(1, k)
        y_pred = multilabelClassification(classifier, k, X_union, Y_union, X_test)

        # IMPORTANT: size reportado como promedio (Plain1-style)
        return y_pred, avg_size