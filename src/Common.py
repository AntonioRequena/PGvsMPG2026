import os
import re
import numpy as np
import pandas as pd
from pathlib import Path

from scipy.io import arff as scipy_arff
from Metrics import compute_metrics
from skmultilearn.dataset import load_from_arff
# Multilabel classifiers:
from skmultilearn.adapt import BRkNNaClassifier, MLkNN
from skmultilearn.problem_transform import LabelPowerset
from sklearn.neighbors import KNeighborsClassifier

DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"


# Params dict:
red_algos_param = {
    'ALL' : [1],
    'RHC' : [1],
    'MRHC' : [1],
    'RSP3' : [1],
    'MRSP3' : [1],
    'RSP1' : [10, 30, 50, 70, 90],
    'MRSP1' : [10, 30, 50, 70, 90],
    'RSP2' : [10, 30, 50, 70, 90],
    'MRSP2' : [10, 30, 50, 70, 90],
    'Chen' : [10, 30, 50, 70, 90],
    'MChen' : [10, 30, 50, 70, 90],
}

def _strip_spaces_in_data(arff_path: Path) -> Path:
    """
    Crea una copia del ARFF recortando espacios alrededor de los valores en @data.
    Arregla casos tipo ' NO' vs 'NO' en atributos nominales.
    """
    out_path = arff_path.with_suffix(arff_path.suffix + ".strip")

    in_data = False
    with arff_path.open("r", encoding="utf-8", errors="ignore") as fin, \
         out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not in_data:
                fout.write(line)
                if line.strip().lower().startswith("@data"):
                    in_data = True
                continue

            s = line.rstrip("\n")
            if not s.strip() or s.lstrip().startswith("%"):
                fout.write(line)
                continue

            # Si es sparse { ... } lo dejamos tal cual
            st = s.strip()
            if st.startswith("{") and st.endswith("}"):
                fout.write(s + "\n")
                continue

            # Formato denso CSV: recorta espacios alrededor de cada token
            parts = [p.strip() for p in s.split(",")]
            fout.write(",".join(parts) + "\n")

    return out_path

def _load_arff_with_scipy(arff_path, label_count, label_location="end"):
    """
    Fallback robusto para ARFF que liac-arff no puede leer (BadLayout).
    Además, limpia espacios en @data para nominales tipo YES/NO.
    Devuelve X, y como numpy arrays densos.
    """
    arff_path = Path(arff_path)
    cleaned = _strip_spaces_in_data(arff_path)

    data, meta = scipy_arff.loadarff(str(cleaned))
    df = pd.DataFrame(data)

    # Decodifica bytes -> str en columnas nominales
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].apply(lambda v: v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else v)

    if label_location != "end":
        raise ValueError("Este fallback asume labels al final (label_location='end').")

    X_df = df.iloc[:, :-label_count]
    y_df = df.iloc[:, -label_count:]

    X = X_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = y_df.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=int)

    return X, y


def _label_count_from_xml(xml_path: Path) -> int | None:
    if not xml_path.exists():
        return None
    txt = xml_path.read_text(encoding="utf-8", errors="ignore")
    n = len(re.findall(r"<label\b", txt))
    return n if n > 0 else None

def _infer_label_count_from_arff_header(arff_path: Path) -> int | None:
    """
    Heurística MULAN típica: labels al final y binarias {0,1}/{1,0}.
    """
    attrs = []
    with arff_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            low = s.lower()
            if low.startswith("@data"):
                break
            if low.startswith("@attribute"):
                attrs.append(s)

    flags = []
    for a in attrs:
        low = a.lower().replace(" ", "")
        flags.append(("{0,1}" in low) or ("{1,0}" in low))

    cnt = 0
    for b in reversed(flags):
        if b:
            cnt += 1
        else:
            break

    return cnt if cnt > 0 else None


def load_corpus(corpus_name: str):
    corpus_dir = DATASETS_DIR / corpus_name

    train_path = corpus_dir / f"{corpus_name}-train.arff"
    test_path  = corpus_dir / f"{corpus_name}-test.arff"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"No encuentro los ARFF esperados:\n"
            f"  - {train_path}\n"
            f"  - {test_path}\n"
            f"Tu estructura debería ser: {DATASETS_DIR}/{corpus_name}/{corpus_name}-train.arff y "
            f"{DATASETS_DIR}/{corpus_name}/{corpus_name}-test.arff"
        )

    # 1) Mejor: XML (si existe)
    label_count = _label_count_from_xml(corpus_dir / f"{corpus_name}.xml")

    # 2) Fallback: inferencia desde cabecera ARFF
    if label_count is None:
        label_count = _infer_label_count_from_arff_header(train_path)

    if label_count is None:
        raise ValueError(
            f"No pude determinar label_count para '{corpus_name}'.\n"
            f"Si no hay {corpus_name}.xml, necesito que el ARFF tenga labels binarias {{0,1}} al final "
            f"para poder inferirlas automáticamente."
        )

    def _as_dense(a):
        return a.toarray().copy() if hasattr(a, "toarray") else np.asarray(a).copy()

    try:
        X_train, y_train = load_from_arff(
            str(train_path),
            label_count=label_count,
            label_location="end",
            load_sparse=True,
            return_attribute_definitions=False
        )
        X_test, y_test = load_from_arff(
            str(test_path),
            label_count=label_count,
            label_location="end",
            load_sparse=True,
            return_attribute_definitions=False
        )

    except Exception as e:
        # fallback para BadLayout y similares
        if "BadLayout" in str(e) or "Invalid layout" in str(e):
            X_train, y_train = _load_arff_with_scipy(train_path, label_count, label_location="end")
            X_test, y_test = _load_arff_with_scipy(test_path, label_count, label_location="end")
        else:
            raise

    # Convertir UNA sola vez, al final, sea sparse o ndarray
    X_train = _as_dense(X_train)
    y_train = _as_dense(y_train)
    X_test  = _as_dense(X_test)
    y_test  = _as_dense(y_test)

    # --- Imputación simple de NaN/inf en X (por ejemplo para genbase) ---
    # (kNN/MLkNN no acepta NaN)
    X_train = np.asarray(X_train, dtype=float)
    X_test  = np.asarray(X_test, dtype=float)

    if np.isnan(X_train).any() or np.isinf(X_train).any():
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)

    if np.isnan(X_test).any() or np.isinf(X_test).any():
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)


    
    #ojo. Temporal para cortar la ejecución y comprobar que se carga bien el corpus. Luego se borra este bloque.
    #raise SystemExit(f"OK: {corpus_name} cargado. Parando aquí.")


    return X_train, y_train, X_test, y_test


""" Function for obtaining the reduced set using the specified method """
def obtainReducedSet(dst_path, reductionMethod, X_train, y_train, params_dict, res_dict):
    #print("Empieza...")

        #ARequena
    tipo_ruido = res_dict['noise']
    porcentaje='0'
    porcentaje = res_dict['percen']
    if tipo_ruido != 'swap':
        probabilidad = res_dict['prob']
    else:
        probabilidad = 'none'
    

    
    if not tipo_ruido:
        tipo_ruido = 'none'
        
    nombre_X = f"X_{tipo_ruido}_{porcentaje}_{probabilidad}.csv.gz"
    nombre_Y = f"Y_{tipo_ruido}_{porcentaje}_{probabilidad}.csv.gz"
    
    
    X_dst_file = os.path.join(dst_path, nombre_X)
    y_dst_file = os.path.join(dst_path, nombre_Y)

    #ARequena

    if os.path.isfile(X_dst_file) and os.path.isfile(y_dst_file):
        X_red = np.array(pd.read_csv(X_dst_file, sep=',', header=None,\
            compression='gzip'))
        y_red = np.array(pd.read_csv(y_dst_file, sep=',', header=None,\
            compression='gzip'))

    else:
        X_red, y_red = reductionMethod().reduceSet(X_train, y_train, params_dict)
        pd.DataFrame(X_red).to_csv(X_dst_file, header=None, index=None,\
            compression='gzip')
        pd.DataFrame(y_red).to_csv(y_dst_file, header=None, index=None,\
            compression='gzip')

    #print("Acaba...")
    return X_red, y_red



def _fix_nan(X):
    # Convierte a float y reemplaza NaN/inf por 0
    X = np.asarray(X, dtype=float)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def multilabelClassification(cls, k, X_red, y_red, X_test):

    # --- Limpieza NaN/inf (ya lo tienes) ---
    X_red  = _fix_nan(X_red)
    X_test = _fix_nan(X_test)

    # --- Capar k para evitar: n_neighbors > n_samples_fit ---
    n_fit = X_red.shape[0]
    k_eff = min(int(k), int(n_fit))
    if k_eff < 1:
        k_eff = 1

    # Instantiating classifier:
    if cls == 'LabelPowerset':  # LP-kNN
        kNN = KNeighborsClassifier(n_neighbors=k_eff)
        cls = LabelPowerset(classifier=kNN, require_dense=[False, False])
    else:  # BRkNN, ML-kNN
        cls = eval(cls + '(k=' + str(k_eff) + ')')

    # Fitting classifier:
    cls.fit(X_red, np.array(y_red))

    # Inference stage
    y_pred = cls.predict(X_test)
    y_pred = y_pred.toarray()

    return y_pred

""" Function for performing the ML classification process """
#def multilabelClassification(cls, k, X_red, y_red, X_test):
 
    # Instantiating classifier:
#    if cls == 'LabelPowerset': # LP-kNN
#        kNN = KNeighborsClassifier(n_neighbors = k)
#        cls = LabelPowerset(classifier = kNN, require_dense=[False, False])
#    else: # BRkNN, ML-kNN
#        cls = eval(cls + '(k=' + str(k) + ')')

# ...
#    X_red  = _fix_nan(X_red)
#    X_test = _fix_nan(X_test)


    # Fitting classifier:
#    cls.fit(X_red, np.array(y_red))
    
    # Inference stage
#    y_pred = cls.predict(X_test)
#    y_pred = y_pred.toarray()

#    return y_pred


""" Function for obtaining the performance metrics as well as the 
size-related ones, and storing the results in the corresponding file """
def obtainResults(res_dict, y_true, y_pred, X_red, X_train, dst_results_file):
    # Computing metrics:
    res_dict.update(compute_metrics(y_true = y_true, y_pred = y_pred))
    res_dict['Size'] = 100*X_red.shape[0]/X_train.shape[0]

    # Writing results:
    if os.path.isfile(dst_results_file):
        out_file = pd.read_csv(dst_results_file)
        out_file.loc[len(out_file)] = res_dict
    else:
        out_file = pd.DataFrame([res_dict])
    out_file.to_csv(dst_results_file, index=False)

    return