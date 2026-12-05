"""Reproduce el modelo final de la Etapa 2 y lo guarda de forma cargable.

Uso (desde la raiz del repositorio):
    python -m src.train                      # usa data/vectores_unicos.csv
    python -m src.train --crudo RUTA_CSV     # parte de los CSV grandes y regenera vectores_unicos.csv

El modelo es el arbol mejorado de la Etapa 2: hiperparametros de
models/mejores_parametros.json, reentrenado con entrenamiento + validacion y
evaluado una sola vez en prueba.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data import (EVENT_COLS, RAIZ, RUTA_VECTORES, SEED, cargar_crudo,
                      cargar_vectores, deduplicar, guardar_vectores, particionar)
from src.features import EventFeatures

RUTA_MODELO = RAIZ / "models" / "arbol_mejorado_hdfs.joblib"
RUTA_PARAMS = RAIZ / "models" / "mejores_parametros.json"
RUTA_DOMINIO = RAIZ / "models" / "dominio_entrenamiento.json"

# Un evento es "marcador de anomalia" si casi no aparece en bloques normales de
# entrenamiento y aparece en una parte apreciable de los anomalos.
MAX_PRESENCIA_NORMAL = 0.02
MIN_PRESENCIA_ANOMALIA = 0.05


def pipeline_base():
    return Pipeline([
        ("feat", EventFeatures()),
        ("var", VarianceThreshold()),
        ("clf", DecisionTreeClassifier(random_state=SEED)),
    ])


def cargar_parametros(ruta=RUTA_PARAMS):
    return json.loads(Path(ruta).read_text())


def evaluar(modelo, X, y):
    pred = modelo.predict(X)
    prob = modelo.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "pr_auc": average_precision_score(y, prob),
            "mcc": matthews_corrcoef(y, pred),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def entrenar_final(A, params=None):
    """Reentrena con entrenamiento + validacion. Devuelve modelo y datos usados."""
    params = params or cargar_parametros()
    Xtr, ytr, ktr = A["train"]
    Xva, yva, kva = A["val"]
    Xfin = pd.concat([Xtr, Xva], ignore_index=True)
    yfin = np.concatenate([ytr, yva])
    kfin = np.concatenate([ktr, kva])
    modelo = pipeline_base().set_params(**params)
    modelo.fit(Xfin, yfin)
    return modelo, Xfin, yfin, kfin


def construir_dominio(Xfin, yfin, kfin, metricas_prueba):
    """Resumen del dominio de entrenamiento: sirve al agente para detectar entradas atipicas."""
    pres_normal = (Xfin[yfin == 0] > 0).mean()
    pres_anom = (Xfin[yfin == 1] > 0).mean()
    marcadores = [c for c in EVENT_COLS
                  if pres_normal[c] <= MAX_PRESENCIA_NORMAL and pres_anom[c] >= MIN_PRESENCIA_ANOMALIA]
    conocidos = {}
    for k, y in zip(kfin, yfin):
        conocidos.setdefault(str(int(k)), set()).add(int(y))
    total = Xfin.sum(axis=1)
    tipos = (Xfin > 0).sum(axis=1)
    return {
        "semilla": SEED,
        "n_entrenamiento": int(len(yfin)),
        "prevalencia_anomalia_entrenamiento": round(float(yfin.mean()), 4),
        "maximo_por_evento": {c: int(Xfin[c].max()) for c in EVENT_COLS},
        "maximo_total_eventos": int(total.max()),
        "maximo_tipos_distintos": int(tipos.max()),
        "marcadores_anomalia": marcadores,
        "presencia_marcadores": {c: {"normales": round(float(pres_normal[c]), 4),
                                     "anomalias": round(float(pres_anom[c]), 4)} for c in marcadores},
        "vectores_conocidos": {k: sorted(v) for k, v in sorted(conocidos.items())},
        "metricas_prueba": {k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in metricas_prueba.items()},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crudo", help="carpeta con Event_occurrence_matrix.csv y anomaly_label.csv")
    args = ap.parse_args(argv)

    if args.crudo:
        X, y = cargar_crudo(args.crudo)
        Xu, yu, ku = deduplicar(X, y)
        A, parte = particionar(Xu, yu, ku)
        guardar_vectores(Xu, yu, ku, parte)
        print(f"Regenerado {RUTA_VECTORES.relative_to(RAIZ)}: {len(Xu)} vectores unicos")
    else:
        A = cargar_vectores()

    modelo, Xfin, yfin, kfin = entrenar_final(A)
    Xte, yte, kte = A["test"]
    assert not (set(kte) & set(kfin)), "hay vectores de prueba en entrenamiento"
    m = evaluar(modelo, Xte, yte)
    print("Prueba (una sola lectura):", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()})

    RUTA_MODELO.parent.mkdir(exist_ok=True)
    joblib.dump(modelo, RUTA_MODELO)
    RUTA_DOMINIO.write_text(json.dumps(construir_dominio(Xfin, yfin, kfin, m), indent=1))
    print("Guardado:", RUTA_MODELO.relative_to(RAIZ), "y", RUTA_DOMINIO.relative_to(RAIZ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
