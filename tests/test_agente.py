"""Pruebas del modelo cargable, la herramienta, el agente y los proveedores.

Ejecutar desde la raiz del repositorio:  python -m pytest -q
"""
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from src.agente.agente import Agente, verificar
from src.agente.escenarios import ProveedorDefectuoso, ProveedorGuion, escenarios_de_entrada
from src.agente.herramientas import DetectorBloques
from src.agente.llm import AnthropicProveedor, OpenAICompatibleProveedor, ProveedorLocalReglas
from src.data import EVENT_COLS, RAIZ, cargar_vectores
from src.train import entrenar_final, evaluar


@pytest.fixture(scope="module")
def detector():
    return DetectorBloques.cargar()


@pytest.fixture(scope="module")
def particion():
    return cargar_vectores()


def _vec(X, i):
    r = X.iloc[i]
    return {c: int(r[c]) for c in EVENT_COLS if r[c] > 0}


# ---------------------------------------------------------------- modelo y datos
def test_particion_es_la_de_la_etapa2(particion):
    assert [len(particion[p][1]) for p in ("train", "val", "test")] == [358, 120, 120]
    assert [int(particion[p][1].sum()) for p in ("train", "val", "test")] == [231, 78, 77]


def test_modelo_reproduce_metricas_de_la_etapa2(particion):
    modelo, *_ = entrenar_final(particion)
    Xte, yte, _ = particion["test"]
    m = evaluar(modelo, Xte, yte)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (74, 5, 3, 38)
    assert round(m["f1"], 3) == 0.949


def test_el_modelo_guardado_carga_en_un_proceso_nuevo():
    """Este era el fallo de la Etapa 2: EventFeatures quedaba en __main__."""
    codigo = ("import joblib; m = joblib.load('models/arbol_mejorado_hdfs.joblib'); "
              "print(type(m.named_steps['feat']).__module__)")
    r = subprocess.run([sys.executable, "-c", codigo], cwd=RAIZ, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
    assert r.stdout.strip() == "src.features"


# ---------------------------------------------------------------- herramienta
def test_prediccion_valida_tiene_explicacion_y_plantillas(detector, particion):
    Xte, _, _ = particion["test"]
    r = detector.predecir_bloque(_vec(Xte, 6))
    assert r["estado"] in ("ok", "advertencia") and r["prediccion"] in ("normal", "anomalia")
    assert 0 <= r["probabilidad_anomalia"] <= 1
    assert r["contribuciones"] and all("plantilla" in c for c in r["contribuciones"])


@pytest.mark.parametrize("esc_id,desc,entrada", escenarios_de_entrada())
def test_entradas_invalidas_no_producen_prediccion_ni_excepcion(detector, esc_id, desc, entrada):
    r = detector.ejecutar("predecir_bloque", entrada)
    if esc_id in ("C05", "C12", "C13", "C14"):      # validas pero atipicas: se predice con advertencias
        assert r["estado"] in ("ok", "advertencia") and r["prediccion"]
    else:
        assert r["estado"] == "rechazado" and r["prediccion"] is None and r["errores"]


def test_conteo_fuera_de_rango_se_advierte(detector):
    r = detector.predecir_bloque({"E3": 10**9, "E5": 1})
    assert {"FUERA_DE_RANGO", "TOTAL_FUERA_DE_RANGO"} <= {a["codigo"] for a in r["advertencias"]}


def test_herramienta_desconocida_se_rechaza(detector):
    assert detector.ejecutar("borrar_todo", {})["estado"] == "rechazado"


def test_falso_negativo_con_marcador_se_senala(detector, particion):
    """Fila 20 de prueba: tiene E20 (marcador de anomalia) y el modelo dice normal."""
    Xte, yte, _ = particion["test"]
    assert yte[20] == 1
    r = detector.predecir_bloque(_vec(Xte, 20))
    assert r["prediccion"] == "normal"
    assert "DISCORDANCIA_MARCADOR" in {a["codigo"] for a in r["advertencias"]}


# ---------------------------------------------------------------- agente y verificador
def test_agente_registra_cada_invocacion(detector, particion, tmp_path):
    Xte, _, _ = particion["test"]
    log = tmp_path / "log.jsonl"
    out = Agente(ProveedorGuion({"conteos": _vec(Xte, 6)}), detector, ruta_log=log).consultar("x")
    filas = [json.loads(l) for l in log.read_text().splitlines()]
    assert [f["evento"] for f in filas] == ["consulta", "invocacion_herramienta", "respuesta_final"]
    assert filas[1]["herramienta"] == "predecir_bloque" and filas[1]["salida"]["prediccion"]
    assert out["verificacion"]["ok"]


def test_proveedor_local_sin_conteos_no_llama_a_la_herramienta(detector, tmp_path):
    out = Agente(ProveedorLocalReglas(), detector).consultar("hola, esta bien mi bloque?")
    assert out["resultados"] == [] and out["verificacion"]["ok"]


def test_proveedor_local_extrae_conteos_del_texto(detector):
    out = Agente(ProveedorLocalReglas(), detector).consultar("E5:3 E9:3 E11:3 E26:3 E20:1")
    assert len(out["resultados"]) == 1 and out["resultados"][0]["prediccion"]


def test_verificador_detecta_llm_incoherente(detector, particion):
    Xte, _, _ = particion["test"]
    anomalo = {"conteos": _vec(Xte, 6)}                       # la herramienta dice anomalia
    out = Agente(ProveedorDefectuoso("El bloque es normal, con certeza.", anomalo), detector).consultar("x")
    assert not out["verificacion"]["ok"]
    assert {"ETIQUETA_CONTRADICTORIA", "SOBRECONFIANZA"} <= set(out["verificacion"]["problemas"])
    assert "[Verificador]" in out["respuesta"] and "ANOMALIA" in out["respuesta"]


def test_verificador_detecta_prediccion_sin_herramienta_y_con_entrada_rechazada(detector):
    sin = Agente(ProveedorDefectuoso("Ese bloque es normal."), detector).consultar("x")
    assert "AFIRMACION_SIN_HERRAMIENTA" in sin["verificacion"]["problemas"]
    rech = Agente(ProveedorDefectuoso("Es una anomalia con 90% de probabilidad.", {"conteos": {"E3": -1}}),
                  detector).consultar("x")
    assert "PREDICCION_SIN_RESULTADO" in rech["verificacion"]["problemas"]


def test_verificador_acepta_respuesta_fiel(detector, particion):
    Xte, _, _ = particion["test"]
    for i in (0, 3, 6, 20):
        out = Agente(ProveedorGuion({"conteos": _vec(Xte, i)}), detector).consultar("x")
        assert out["verificacion"]["ok"], (i, out["verificacion"])


def test_la_herramienta_que_falla_no_tumba_al_agente(detector):
    class Roto:
        def ejecutar(self, n, e):
            raise ValueError("boom")
    out = Agente(ProveedorGuion({"conteos": {"E5": 1}}), Roto()).consultar("x")
    assert out["resultados"][0]["errores"][0]["codigo"] == "ERROR_INTERNO"


def test_verificar_funcion_pura():
    r = {"estado": "ok", "prediccion": "anomalia", "advertencias": [], "confianza": "alta"}
    assert verificar("Resultado: ANOMALIA con alta confianza.", [r]) == []


# ---------------------------------------------------------------- proveedores (clientes simulados)
def test_anthropic_con_cliente_simulado(detector):
    respuestas = iter([
        SimpleNamespace(stop_reason="tool_use", content=[
            SimpleNamespace(type="tool_use", id="tu_1", name="predecir_bloque", input={"conteos": {"E5": 1, "E20": 1}})]),
        SimpleNamespace(stop_reason="end_turn", content=[
            SimpleNamespace(type="text", text="Resultado: ANOMALIA. Revisar advertencias si las hay.")]),
    ])
    llamadas = []

    class Mensajes:
        def create(self, **kw):
            llamadas.append(kw)
            return next(respuestas)

    prov = AnthropicProveedor(cliente=SimpleNamespace(messages=Mensajes()))
    out = Agente(prov, detector).consultar("E5:1 E20:1")
    assert len(out["resultados"]) == 1 and len(llamadas) == 2
    assert llamadas[0]["tools"][0]["name"] == "predecir_bloque"
    # la lista de mensajes se pasa por referencia: al terminar ya incluye la respuesta final del asistente
    assert llamadas[1]["messages"][-2]["content"][0]["type"] == "tool_result"


def test_openai_compatible_contra_servidor_simulado(detector):
    cola = [
        {"choices": [{"message": {"content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "predecir_bloque", "arguments": json.dumps({"conteos": {"E5": 1, "E20": 1}})}}]}}]},
        {"choices": [{"message": {"content": "Resultado: ANOMALIA. Revisar si hay advertencias."}}]},
    ]
    recibidos = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            recibidos.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            cuerpo = json.dumps(cola.pop(0)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(cuerpo)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        prov = OpenAICompatibleProveedor(base_url=f"http://127.0.0.1:{srv.server_port}/v1", modelo="falso")
        out = Agente(prov, detector).consultar("E5:1 E20:1")
    finally:
        srv.shutdown()
    assert len(out["resultados"]) == 1 and len(recibidos) == 2
    assert recibidos[0]["tools"][0]["function"]["name"] == "predecir_bloque"
    assert recibidos[1]["messages"][-1]["role"] == "tool"


# ---------------------------------------------------------------- validacion y demo
def test_error_modelo_compara_etiqueta_con_entero():
    from src.agente.validar import _fila
    def out(pred):
        r = {"estado": "ok", "prediccion": pred, "probabilidad_anomalia": 0.0, "confianza": "alta",
             "apoyo_hoja": 6, "advertencias": [], "errores": []}
        return {"resultados": [r], "verificacion": {"ok": True, "problemas": []}}
    assert _fila("X", "g", "d", out("normal"), real=0)["error_modelo"] is False
    assert _fila("X", "g", "d", out("anomalia"), real=1)["error_modelo"] is False
    assert _fila("X", "g", "d", out("anomalia"), real=0)["error_modelo"] is True


def test_demo_consultas_y_conteos_esperados(detector):
    from src.agente.demo import consultas_demo
    qs = consultas_demo()
    assert len(qs) == 9 and len({q[0] for q in qs}) == 9
    sin_datos = [q for q in qs if q[3] is None]
    assert [q[0] for q in sin_datos] == ["Q07"]          # la unica consulta sin conteos
    # los conteos esperados de las consultas validas producen el resultado que describe cada escenario
    q = {x[0]: x for x in qs}
    assert detector.predecir_bloque(q["Q06"][3])["estado"] == "rechazado"
    assert detector.predecir_bloque(q["Q03"][3])["prediccion"] == "anomalia" and q["Q03"][4] == 0
