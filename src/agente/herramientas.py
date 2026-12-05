"""Herramienta `predecir_bloque`: el modelo de la Etapa 2 expuesto al agente.

Recibe los conteos de eventos de UN bloque de HDFS y devuelve la clasificacion,
la probabilidad, las variables que mas pesaron (SHAP) con su plantilla de log y
una lista de advertencias. Lo que NO hace es decidir por el usuario: cuando la
entrada es atipica o el modelo es poco fiable, lo dice.

Limites que deben conocerse:
- La probabilidad es la proporcion de la hoja del arbol: no esta calibrada.
- SHAP explica al modelo, no la causa real de la falla.
"""
import json
import math
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.data import EVENT_COLS, RAIZ, cargar_vectores

RUTA_MODELO = RAIZ / "models" / "arbol_mejorado_hdfs.joblib"
RUTA_DOMINIO = RAIZ / "models" / "dominio_entrenamiento.json"
RUTA_PLANTILLAS = RAIZ / "data" / "HDFS_templates.csv"

APOYO_MINIMO = 5          # filas de entrenamiento minimas en la hoja para fiarse de ella
CONFIANZA_ALTA = 0.90     # probabilidad de la clase predicha
CONFIANZA_BAJA = 0.70
TOP_CONTRIBUCIONES = 5

DERIVADAS = {
    "total_eventos": "(variable derivada) numero total de eventos del bloque",
    "tipos_distintos": "(variable derivada) cuantos tipos de evento distintos aparecen en el bloque",
}

ESQUEMA_PREDECIR_BLOQUE = {
    "name": "predecir_bloque",
    "description": (
        "Clasifica un bloque de HDFS como normal o anomalo a partir de cuantas veces "
        "aparecio cada tipo de evento (E1..E29) en sus logs. Devuelve la prediccion, la "
        "probabilidad de anomalia, las variables que mas influyeron (con la plantilla del "
        "mensaje de log) y advertencias. Si la entrada es invalida devuelve estado "
        "'rechazado' y no hay prediccion. Debe llamarse antes de afirmar nada sobre un bloque."),
    "input_schema": {
        "type": "object",
        "properties": {
            "conteos": {
                "type": "object",
                "description": ("Mapa de evento a numero de veces que aparecio en el bloque, "
                                "por ejemplo {\"E5\": 3, \"E9\": 3, \"E20\": 1}. Los eventos "
                                "ausentes se toman como 0. Solo se aceptan E1..E29."),
                "additionalProperties": {"type": "integer", "minimum": 0},
            }
        },
        "required": ["conteos"],
    },
}


def limpiar_plantilla(t):
    """'<*>Served block<*>to<*>' -> 'Served block ... to'."""
    partes = [p.strip() for p in str(t).split("<*>") if p.strip()]
    return " ... ".join(partes)


def _cargar_plantillas(ruta=RUTA_PLANTILLAS):
    df = pd.read_csv(ruta)
    return {r.EventId: limpiar_plantilla(r.EventTemplate) for r in df.itertuples()}


def _entrenar_en_memoria():
    """Respaldo si el .joblib no carga (version distinta de scikit-learn)."""
    from src.train import construir_dominio, entrenar_final, evaluar
    A = cargar_vectores()
    modelo, Xfin, yfin, kfin = entrenar_final(A)
    Xte, yte, _ = A["test"]
    return modelo, construir_dominio(Xfin, yfin, kfin, evaluar(modelo, Xte, yte))


def _aviso(codigo, mensaje):
    return {"codigo": codigo, "mensaje": mensaje}


class DetectorBloques:
    def __init__(self, modelo, dominio, plantillas):
        self.modelo = modelo
        self.dominio = dominio
        self.plantillas = plantillas
        self.clf = modelo.named_steps["clf"]
        nombres = modelo.named_steps["feat"].get_feature_names_out()
        self.nombres = list(nombres[modelo.named_steps["var"].get_support()])
        self.explicador = shap.TreeExplainer(self.clf)

    @classmethod
    def cargar(cls, ruta_modelo=RUTA_MODELO, ruta_dominio=RUTA_DOMINIO, ruta_plantillas=RUTA_PLANTILLAS):
        plantillas = _cargar_plantillas(ruta_plantillas)
        try:
            modelo = joblib.load(ruta_modelo)
            dominio = json.loads(Path(ruta_dominio).read_text())
        except Exception as e:  # version de sklearn distinta, archivo ausente, etc.
            warnings.warn(f"No se pudo cargar el modelo guardado ({type(e).__name__}); "
                          "se reentrena desde data/vectores_unicos.csv con la misma configuracion.")
            modelo, dominio = _entrenar_en_memoria()
        return cls(modelo, dominio, plantillas)

    # ------------------------------------------------------------------ validacion
    def _validar(self, conteos):
        """Devuelve (vector o None, errores). Un error impide predecir."""
        if not isinstance(conteos, dict):
            return None, [_aviso("FORMATO", "`conteos` debe ser un objeto {evento: cantidad}.")]
        if len(conteos) == 0:
            return None, [_aviso("VACIO", "No se recibio ningun conteo: un bloque sin eventos no se puede clasificar.")]
        errores = []
        desconocidos = [k for k in conteos if k not in EVENT_COLS]
        if desconocidos:
            errores.append(_aviso(
                "EVENTO_DESCONOCIDO",
                f"Eventos fuera del dominio del modelo: {desconocidos}. Solo se aceptan E1..E29; "
                "ignorarlos en silencio ocultaria informacion del bloque."))
        vector = {c: 0 for c in EVENT_COLS}
        for k, v in conteos.items():
            if k not in EVENT_COLS:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                errores.append(_aviso("VALOR_INVALIDO", f"{k}: el valor {v!r} no es numerico."))
            elif isinstance(v, (float, np.floating)) and (math.isnan(v) or math.isinf(v) or not float(v).is_integer()):
                errores.append(_aviso("VALOR_INVALIDO", f"{k}: el conteo {v!r} no es un entero."))
            elif v < 0:
                errores.append(_aviso("VALOR_INVALIDO", f"{k}: el conteo {v!r} es negativo."))
            else:
                vector[k] = int(v)
        if errores:
            return None, errores
        if sum(vector.values()) == 0:
            return None, [_aviso("VACIO", "Todos los conteos son 0: un bloque sin eventos no se puede clasificar.")]
        return vector, []

    def _advertencias_dominio(self, vector, pred, apoyo, prob_clase):
        d = self.dominio
        avisos, notas = [], []
        fuera = [f"{c}={v} (maximo visto: {d['maximo_por_evento'][c]})"
                 for c, v in vector.items() if v > d["maximo_por_evento"][c]]
        if fuera:
            avisos.append(_aviso("FUERA_DE_RANGO", "Conteos mayores que todo lo visto en entrenamiento: "
                                 + "; ".join(fuera) + ". El modelo extrapola."))
        total = sum(vector.values())
        if total > d["maximo_total_eventos"]:
            avisos.append(_aviso("TOTAL_FUERA_DE_RANGO",
                                 f"El bloque tiene {total} eventos y el maximo en entrenamiento fue "
                                 f"{d['maximo_total_eventos']}."))
        clave = str(int(pd.util.hash_pandas_object(pd.DataFrame([vector], columns=EVENT_COLS), index=False).iloc[0]))
        vistas = d["vectores_conocidos"].get(clave)
        if vistas is None:
            notas.append("Este patron exacto de conteos no aparece en entrenamiento (normal para vectores nuevos).")
        elif len(vistas) > 1:
            avisos.append(_aviso("VECTOR_CONTRADICTORIO",
                                 "Este patron aparece en entrenamiento con ambas etiquetas (normal y anomalo): "
                                 "con solo conteos es indecidible; la prediccion no es fiable."))
        marcadores = [c for c in d["marcadores_anomalia"] if vector[c] > 0]
        if pred == 0 and marcadores:
            avisos.append(_aviso("DISCORDANCIA_MARCADOR",
                                 f"El modelo dice normal, pero el bloque tiene {marcadores}, eventos que en "
                                 "entrenamiento casi solo aparecen en bloques anomalos. Revisar manualmente."))
        if apoyo < APOYO_MINIMO:
            avisos.append(_aviso("BAJO_APOYO", f"La hoja que decide tiene solo {apoyo} filas de entrenamiento."))
        if prob_clase < CONFIANZA_BAJA:
            avisos.append(_aviso("PROBABILIDAD_BAJA", f"La probabilidad de la clase predicha es {prob_clase:.2f}."))
        return avisos, notas, clave, vistas

    # ------------------------------------------------------------------ prediccion
    def _contribuciones(self, X, vector):
        Xt = self.modelo[:-1].transform(X)
        sv = self.explicador.shap_values(Xt)
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]
        sv = np.asarray(sv)[0]
        derivados = {"total_eventos": sum(vector.values()),
                     "tipos_distintos": sum(1 for v in vector.values() if v > 0)}
        filas = []
        for i in np.argsort(-np.abs(sv)):
            if abs(sv[i]) < 1e-9 or len(filas) >= TOP_CONTRIBUCIONES:
                continue
            n = self.nombres[i]
            es_derivada = n in DERIVADAS
            filas.append({
                "variable": n,
                "valor": derivados[n] if es_derivada else vector[n],
                "presente": True if es_derivada else vector[n] > 0,
                "shap": round(float(sv[i]), 4),
                "efecto": "empuja hacia anomalia" if sv[i] > 0 else "empuja hacia normal",
                "plantilla": DERIVADAS[n] if es_derivada else self.plantillas.get(n, "(sin plantilla)"),
            })
        return filas

    def predecir_bloque(self, conteos):
        vector, errores = self._validar(conteos)
        if errores:
            return {"estado": "rechazado", "prediccion": None, "errores": errores,
                    "resumen_verificado": "Entrada rechazada, sin prediccion: "
                                          + " | ".join(e["mensaje"] for e in errores)}
        X = pd.DataFrame([vector], columns=EVENT_COLS)
        pred = int(self.modelo.predict(X)[0])
        p1 = float(self.modelo.predict_proba(X)[0, 1])
        prob_clase = p1 if pred == 1 else 1 - p1
        hoja = int(self.clf.apply(self.modelo[:-1].transform(X))[0])
        apoyo = int(self.clf.tree_.n_node_samples[hoja])
        avisos, notas, clave, vistas = self._advertencias_dominio(vector, pred, apoyo, prob_clase)
        if prob_clase >= CONFIANZA_ALTA and apoyo >= APOYO_MINIMO:
            confianza = "alta"
        elif prob_clase < CONFIANZA_BAJA or apoyo < APOYO_MINIMO:
            confianza = "baja"
        else:
            confianza = "media"
        if any(a["codigo"] in ("VECTOR_CONTRADICTORIO", "DISCORDANCIA_MARCADOR", "FUERA_DE_RANGO") for a in avisos):
            confianza = "baja"
        etiqueta = "anomalia" if pred == 1 else "normal"
        resumen = (f"El modelo clasifica el bloque como {etiqueta} (probabilidad de anomalia {p1:.4f}; "
                   f"confianza {confianza}; hoja con {apoyo} filas de entrenamiento).")
        if avisos:
            resumen += " Advertencias: " + " | ".join(a["mensaje"] for a in avisos)
        return {
            "estado": "advertencia" if avisos else "ok",
            "prediccion": etiqueta,
            "probabilidad_anomalia": round(p1, 4),
            "confianza": confianza,
            "apoyo_hoja": apoyo,
            "contribuciones": self._contribuciones(X, vector),
            "advertencias": avisos,
            "notas": notas,
            "vector_conocido": vistas is not None,
            "etiquetas_vistas_en_entrenamiento": vistas or [],
            "resumen_verificado": resumen,
            "aviso_metodologico": ("La probabilidad es la proporcion de la hoja del arbol y no esta "
                                   "calibrada. SHAP describe al modelo, no la causa real de la falla."),
        }

    # ------------------------------------------------------------------ despacho
    def ejecutar(self, nombre, entrada):
        if nombre != "predecir_bloque":
            return {"estado": "rechazado", "prediccion": None,
                    "errores": [_aviso("HERRAMIENTA_DESCONOCIDA", f"No existe la herramienta {nombre!r}.")],
                    "resumen_verificado": f"Herramienta desconocida: {nombre!r}."}
        if not isinstance(entrada, dict):
            return self.predecir_bloque(None)
        return self.predecir_bloque(entrada.get("conteos"))
