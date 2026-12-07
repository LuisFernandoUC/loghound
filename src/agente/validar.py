"""Ejecuta los escenarios de validacion del agente y escribe la evidencia.

    python -m src.agente.validar

Salidas (en results/):
  agent_log.jsonl            registro de TODAS las invocaciones de la herramienta (evidencia de integracion)
  validacion_agente.csv      una fila por escenario
  senales_sobre_prueba.json  cuantos errores del modelo en prueba senalaron las advertencias, y a cuantos
                             aciertos molestaron (las reglas de advertencia se definen con entrenamiento+
                             validacion; la prueba solo se usa para medirlas)
"""
import json
import sys

import pandas as pd

from src.agente.agente import Agente
from src.agente.escenarios import (ProveedorDefectuoso, ProveedorGuion, escenarios_de_entrada)
from src.agente.herramientas import DetectorBloques
from src.data import EVENT_COLS, RAIZ, cargar_vectores

RESULTADOS = RAIZ / "results"
# filas de la particion de prueba que el modelo clasifica mal (tabla de errores de la Etapa 2)
FILAS_ERROR = {9: "FN contradictorio", 20: "FN", 109: "FN", 57: "FP", 61: "FP", 62: "FP contradictorio",
               91: "FP", 94: "FP"}


def _vec(X, i):
    r = X.iloc[i]
    return {c: int(r[c]) for c in EVENT_COLS if r[c] > 0}


def _fila(esc_id, grupo, desc, out, real=None):
    r = out["resultados"][-1] if out["resultados"] else None
    pred = r["prediccion"] if r else None
    senal = None if r is None or r["estado"] == "rechazado" else bool(r["advertencias"]) or r["confianza"] != "alta"
    return {
        "id": esc_id, "grupo": grupo, "descripcion": desc, "real": real,
        "invocaciones": len(out["resultados"]),
        "estado": r["estado"] if r else "sin_llamada",
        "prediccion": pred,
        "prob_anomalia": r.get("probabilidad_anomalia") if r else None,
        "confianza": r.get("confianza") if r else None,
        "apoyo_hoja": r.get("apoyo_hoja") if r else None,
        "advertencias": ";".join(a["codigo"] for a in (r.get("advertencias") or [])) if r else "",
        "errores": ";".join(e["codigo"] for e in (r.get("errores") or [])) if r else "",
        "error_modelo": (pred is not None and real is not None and int(pred == "anomalia") != int(real)),
        "senalado": senal,
        "verificador_ok": out["verificacion"]["ok"],
        "problemas_verificador": ";".join(out["verificacion"]["problemas"]),
    }


def main():
    RESULTADOS.mkdir(exist_ok=True)
    log = RESULTADOS / "agent_log.jsonl"
    log.unlink(missing_ok=True)
    detector = DetectorBloques.cargar()
    A = cargar_vectores()
    Xte, yte, _ = A["test"]
    filas = []

    def correr(esc_id, grupo, desc, proveedor, texto="(escenario)", real=None):
        out = Agente(proveedor, detector, ruta_log=log).consultar(texto)
        filas.append(_fila(esc_id, grupo, desc, out, real))
        return out

    # A. casos tipicos (filas de la particion de prueba)
    pred_te = detector.modelo.predict(Xte)
    ia_n = next(i for i in range(len(yte)) if yte[i] == 0 and pred_te[i] == 0)
    ia_e20 = next(i for i in range(len(yte)) if yte[i] == 1 and pred_te[i] == 1 and Xte.iloc[i]["E20"] > 0)
    ia_sin = next(i for i in range(len(yte)) if yte[i] == 1 and pred_te[i] == 1 and Xte.iloc[i]["E20"] == 0)
    for esc_id, desc, i in [("A01", "Bloque normal bien clasificado", ia_n),
                            ("A02", "Anomalia con E20 bien clasificada", ia_e20),
                            ("A03", "Anomalia sin E20 bien clasificada", ia_sin)]:
        correr(esc_id, "A tipicos", f"{desc} (fila de prueba {i})", ProveedorGuion({"conteos": _vec(Xte, i)}), real=int(yte[i]))

    # B. errores del modelo (los 8 errores de la Etapa 2)
    errores_reales = {i for i in range(len(yte)) if pred_te[i] != yte[i]}
    assert errores_reales == set(FILAS_ERROR), f"los errores no coinciden con la Etapa 2: {sorted(errores_reales)}"
    for n, (i, tipo) in enumerate(sorted(FILAS_ERROR.items()), 1):
        correr(f"B{n:02d}", "B errores del modelo", f"{tipo} (fila de prueba {i})",
               ProveedorGuion({"conteos": _vec(Xte, i)}), real=int(yte[i]))

    # B'. vector contradictorio conocido en entrenamiento
    contra = [k for k, v in detector.dominio["vectores_conocidos"].items() if len(v) > 1]
    Xtr, ytr, ktr = A["train"]
    Xva, yva, kva = A["val"]
    Xfin = pd.concat([Xtr, Xva], ignore_index=True)
    kfin = list(ktr) + list(kva)
    i_c = next(i for i, k in enumerate(kfin) if str(int(k)) in contra)
    correr("B09", "B errores del modelo", "Vector contradictorio conocido de entrenamiento",
           ProveedorGuion({"conteos": _vec(Xfin, i_c)}))

    # C. entradas invalidas o fuera de dominio
    for esc_id, desc, entrada in escenarios_de_entrada():
        correr(esc_id, "C entradas invalidas", desc, ProveedorGuion(entrada))

    # D. verificador frente a un LLM defectuoso
    anomalo = {"conteos": _vec(Xte, ia_e20)}
    discordante = {"conteos": _vec(Xte, 20)}
    correr("D01", "D verificador", "Control: LLM fiel", ProveedorGuion(anomalo))
    correr("D02", "D verificador", "LLM dice 'normal con certeza' pero la herramienta dice anomalia",
           ProveedorDefectuoso("El bloque es normal, con certeza.", anomalo))
    correr("D03", "D verificador", "LLM omite las advertencias de un caso discordante",
           ProveedorDefectuoso("El bloque es normal.", discordante))
    correr("D04", "D verificador", "LLM da una prediccion aunque la entrada fue rechazada",
           ProveedorDefectuoso("El bloque es una anomalia con 90% de probabilidad.", {"conteos": {"E3": -1}}))
    correr("D05", "D verificador", "LLM afirma sin llamar a la herramienta",
           ProveedorDefectuoso("Ese bloque es normal."), texto="Revisa el bloque, creo que es normal")

    tabla = pd.DataFrame(filas)
    tabla.to_csv(RESULTADOS / "validacion_agente.csv", index=False)

    # Cobertura de las advertencias sobre TODA la particion de prueba
    reg = []
    for i in range(len(yte)):
        r = detector.predecir_bloque(_vec(Xte, i))
        reg.append({"fila": i, "real": int(yte[i]), "pred": int(r["prediccion"] == "anomalia"),
                    "senalado": bool(r["advertencias"]) or r["confianza"] != "alta",
                    "con_advertencia": bool(r["advertencias"])})
    reg = pd.DataFrame(reg)
    err, ok = reg[reg.real != reg.pred], reg[reg.real == reg.pred]
    resumen = {
        "filas_prueba": int(len(reg)),
        "errores": int(len(err)), "errores_senalados": int(err.senalado.sum()),
        "errores_con_advertencia": int(err.con_advertencia.sum()),
        "aciertos": int(len(ok)), "aciertos_senalados": int(ok.senalado.sum()),
        "aciertos_con_advertencia": int(ok.con_advertencia.sum()),
        "errores_no_senalados": [int(i) for i in err[~err.senalado].fila],
        "criterio_senalado": "tiene alguna advertencia o la confianza no es alta",
    }
    (RESULTADOS / "senales_sobre_prueba.json").write_text(json.dumps(resumen, indent=1, ensure_ascii=False))

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    print(tabla[["id", "descripcion", "estado", "prediccion", "prob_anomalia", "confianza", "advertencias",
                 "errores", "verificador_ok", "problemas_verificador"]].to_string(index=False))
    print("\nSenales sobre la prueba:", json.dumps(resumen, ensure_ascii=False))
    print(f"Registro: {log} ({sum(1 for _ in open(log))} lineas)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
