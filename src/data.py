"""Carga, deduplicacion y particion de los datos (identica a la Etapa 2).

La particion se hace por vector unico (hash de los 29 conteos), estratificada
con tres estratos: 0 normal, 1 anomalia, 2 contradictorio.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
EVENT_COLS = [f"E{i}" for i in range(1, 30)]
RAIZ = Path(__file__).resolve().parents[1]
RUTA_VECTORES = RAIZ / "data" / "vectores_unicos.csv"


def cargar_crudo(data_dir):
    """Lee los dos CSV grandes de Loghub. Devuelve X (E1..E29) y y (1 = anomalia)."""
    d = Path(data_dir)
    m = pd.read_csv(d / "Event_occurrence_matrix.csv")
    l = pd.read_csv(d / "anomaly_label.csv")
    assert m.BlockId.is_unique and (m.BlockId.values == l.BlockId.values).all()
    y = (l.Label == "Anomaly").astype(int).to_numpy()
    return m[EVENT_COLS], y


def deduplicar(X, y):
    """Una fila por (vector, etiqueta). Devuelve Xu, yu y la clave hash de cada fila."""
    clave = pd.util.hash_pandas_object(X, index=False)
    tabla = pd.DataFrame({"clave": clave, "y": y})
    idx = tabla.drop_duplicates(["clave", "y"]).index
    return X.loc[idx].reset_index(drop=True), y[idx], clave.to_numpy()[idx]


def particionar(Xu, yu, ku):
    """60/20/20 por vector, estratificada. Devuelve (A, parte)."""
    estrato = pd.DataFrame({"k": ku, "y": yu}).groupby("k")["y"].agg(
        lambda s: 2 if s.nunique() > 1 else int(s.iloc[0]))
    claves = estrato.index.to_numpy()
    k_trval, k_test = train_test_split(
        claves, test_size=0.20, stratify=estrato.values, random_state=SEED)
    k_train, k_val = train_test_split(
        k_trval, test_size=0.25, stratify=estrato.loc[k_trval].values, random_state=SEED)
    parte = np.where(np.isin(ku, k_test), "test",
                     np.where(np.isin(ku, k_val), "val", "train"))
    A = {}
    for p in ["train", "val", "test"]:
        mask = parte == p
        A[p] = (Xu[mask].reset_index(drop=True), yu[mask], ku[mask])
    tr, va, te = (set(A[p][2]) for p in ["train", "val", "test"])
    assert not (tr & va) and not (tr & te) and not (va & te)
    return A, parte


def guardar_vectores(Xu, yu, ku, parte, ruta=RUTA_VECTORES):
    """Guarda los 598 vectores unicos con su particion (archivo pequeno, sin BlockId)."""
    t = Xu.copy()
    t["etiqueta"] = yu
    t["particion"] = parte
    t["clave"] = [str(int(k)) for k in ku]
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(ruta, index=False)


def cargar_vectores(ruta=RUTA_VECTORES):
    """Reconstruye A (train/val/test) desde data/vectores_unicos.csv, sin los CSV grandes."""
    t = pd.read_csv(ruta, dtype={"clave": str})
    A = {}
    for p in ["train", "val", "test"]:
        s = t[t.particion == p]
        A[p] = (s[EVENT_COLS].reset_index(drop=True),
                s["etiqueta"].to_numpy(),
                np.array([int(k) for k in s["clave"]], dtype=np.uint64))
    return A
