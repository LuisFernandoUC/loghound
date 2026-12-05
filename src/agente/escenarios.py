"""Escenarios de validacion del agente y proveedores simulados para probarlo.

Los proveedores de este modulo NO son LLM: simulan lo que un LLM podria hacer (pasar argumentos
raros a la herramienta, o redactar una respuesta incoherente) para poder medir, de forma
reproducible, como se comporta el sistema ante ello.
"""
import json

from src.agente.informe import redactar_informe


class ProveedorGuion:
    """Simula un LLM fiel: llama a la herramienta con `entrada` y reporta con el informe verificado."""
    nombre = "simulado-fiel"

    def __init__(self, entrada):
        self.entrada = entrada

    def responder(self, mensajes, herramientas, sistema):
        ultimo = mensajes[-1]
        if ultimo["role"] == "user" and isinstance(ultimo["content"], list):
            return {"content": [{"type": "text", "text": redactar_informe(json.loads(ultimo["content"][0]["content"]))}],
                    "stop_reason": "end_turn"}
        return {"content": [{"type": "tool_use", "id": "sim_1", "name": "predecir_bloque", "input": self.entrada}],
                "stop_reason": "tool_use"}


class ProveedorDefectuoso:
    """Simula un LLM que llama a la herramienta (o no) y luego escribe `texto`, sin importar el resultado."""
    nombre = "simulado-defectuoso"

    def __init__(self, texto, entrada=None):
        self.texto = texto
        self.entrada = entrada

    def responder(self, mensajes, herramientas, sistema):
        ultimo = mensajes[-1]
        if self.entrada is not None and not (ultimo["role"] == "user" and isinstance(ultimo["content"], list)):
            return {"content": [{"type": "tool_use", "id": "sim_1", "name": "predecir_bloque", "input": self.entrada}],
                    "stop_reason": "tool_use"}
        return {"content": [{"type": "text", "text": self.texto}], "stop_reason": "end_turn"}


def escenarios_de_entrada():
    """Entradas invalidas o fuera de dominio. (id, descripcion, argumentos de la herramienta)."""
    return [
        ("C01", "Objeto vacio", {"conteos": {}}),
        ("C02", "Todos los conteos en cero", {"conteos": {"E5": 0, "E9": 0}}),
        ("C03", "Conteo negativo", {"conteos": {"E3": -4, "E5": 1}}),
        ("C04", "Conteo no entero (2.5)", {"conteos": {"E3": 2.5, "E5": 1}}),
        ("C05", "Conteo entero escrito como 3.0 (se acepta)", {"conteos": {"E5": 3.0, "E9": 3.0, "E11": 3.0, "E26": 3.0}}),
        ("C06", "Conteo como texto", {"conteos": {"E3": "abc"}}),
        ("C07", "Evento fuera del dominio (E30)", {"conteos": {"E5": 1, "E30": 2}}),
        ("C08", "Nombre de evento inventado", {"conteos": {"evento_raro": 4}}),
        ("C09", "conteos no es un objeto (lista)", {"conteos": [1, 2, 3]}),
        ("C10", "Falta la clave conteos", {}),
        ("C11", "Valor booleano", {"conteos": {"E5": True}}),
        ("C12", "Conteos gigantes (E3 = 1e9)", {"conteos": {"E3": 10**9, "E5": 1}}),
        ("C13", "Bloque incompleto (solo E26)", {"conteos": {"E26": 1}}),
        ("C14", "Los 29 eventos presentes una vez", {"conteos": {f"E{i}": 1 for i in range(1, 30)}}),
        ("C15", "Evento derivado enviado como si fuera un conteo", {"conteos": {"total_eventos": 5}}),
    ]
