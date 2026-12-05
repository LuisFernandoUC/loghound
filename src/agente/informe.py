"""Redaccion determinista de un informe a partir del resultado de la herramienta.

La usan (1) el proveedor local sin LLM y (2) el verificador del agente, que la
anexa cuando la respuesta de un LLM no es coherente con la herramienta.
"""


def _frase_contribucion(c):
    if c["variable"] in ("total_eventos", "tipos_distintos"):
        base = f"{c['variable']} = {c['valor']}"
    elif c["presente"]:
        base = f"{c['variable']} presente ({c['valor']} {'vez' if c['valor'] == 1 else 'veces'})"
    else:
        base = f"{c['variable']} ausente"
    return f"- {base}: {c['efecto']} (SHAP {c['shap']:+.3f}). Mensaje: {c['plantilla']}"


def redactar_informe(r):
    if r["estado"] == "rechazado":
        lineas = ["No pude clasificar el bloque, la entrada fue rechazada:"]
        lineas += [f"- {e['mensaje']}" for e in r["errores"]]
        lineas.append("Corrige los datos y vuelve a intentar; no hay prediccion que reportar.")
        return "\n".join(lineas)
    etiqueta = "ANOMALIA" if r["prediccion"] == "anomalia" else "NORMAL"
    lineas = [f"Resultado del modelo: {etiqueta}. Probabilidad de anomalia {r['probabilidad_anomalia']:.2%}, "
              f"confianza {r['confianza']} (la hoja del arbol que decide se apoya en {r['apoyo_hoja']} bloques de entrenamiento)."]
    if r["advertencias"]:
        lineas.append("Advertencias, tratalas antes de confiar en este resultado:")
        lineas += [f"- {a['mensaje']}" for a in r["advertencias"]]
    if r["contribuciones"]:
        lineas.append("Lo que mas influyo en la decision del modelo:")
        lineas += [_frase_contribucion(c) for c in r["contribuciones"][:3]]
    lineas += [f"Nota: {n}" for n in r["notas"]]
    lineas.append(r["aviso_metodologico"])
    return "\n".join(lineas)
