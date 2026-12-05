"""Capa de LLM intercambiable.

Formato interno de mensajes (el de la API de Anthropic):
  {"role": "user"|"assistant", "content": str | [bloques]}
  bloques: {"type":"text","text"} | {"type":"tool_use","id","name","input"}
           | {"type":"tool_result","tool_use_id","content"}
Cada proveedor implementa responder(mensajes, herramientas, sistema) y devuelve
{"content": [bloques], "stop_reason": "tool_use" | "end_turn"}.

Proveedores:
- AnthropicProveedor: API de Anthropic (necesita ANTHROPIC_API_KEY y `pip install anthropic`).
- OpenAICompatibleProveedor: cualquier servidor con la API /v1/chat/completions y tool calling,
  por ejemplo Ollama local (http://localhost:11434/v1) sin clave ni costo. Solo usa la libreria estandar.
- ProveedorLocalReglas: NO es un LLM. Simulador determinista sin clave para demostraciones y pruebas.

Ninguno de los dos proveedores reales se ha probado contra su servicio real en este repositorio:
solo contra clientes simulados (ver tests/test_agente.py).
"""
import json
import os
import re
import urllib.request

from src.agente.informe import redactar_informe


class AnthropicProveedor:
    nombre = "anthropic"

    def __init__(self, modelo=None, api_key=None, cliente=None, max_tokens=1024):
        self.modelo = modelo or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens
        if cliente is None:
            try:
                import anthropic
            except ImportError as e:
                raise RuntimeError("Falta la libreria: pip install anthropic") from e
            key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise RuntimeError("Falta ANTHROPIC_API_KEY en el entorno.")
            cliente = anthropic.Anthropic(api_key=key)
        self.cliente = cliente

    def responder(self, mensajes, herramientas, sistema):
        r = self.cliente.messages.create(model=self.modelo, max_tokens=self.max_tokens,
                                         system=sistema, tools=herramientas, messages=mensajes)
        bloques = []
        for b in r.content:
            if b.type == "text":
                bloques.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                bloques.append({"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input)})
        return {"content": bloques, "stop_reason": "tool_use" if r.stop_reason == "tool_use" else "end_turn"}


def _a_formato_openai(mensajes, herramientas, sistema):
    msgs = [{"role": "system", "content": sistema}]
    for m in mensajes:
        c = m["content"]
        if isinstance(c, str):
            msgs.append({"role": m["role"], "content": c})
        elif m["role"] == "user":      # resultados de herramienta
            for b in c:
                if b["type"] == "tool_result":
                    msgs.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]})
        else:                          # assistant con texto y/o llamadas
            texto = " ".join(b["text"] for b in c if b["type"] == "text")
            llamadas = [{"id": b["id"], "type": "function",
                         "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                        for b in c if b["type"] == "tool_use"]
            msg = {"role": "assistant", "content": texto or None}
            if llamadas:
                msg["tool_calls"] = llamadas
            msgs.append(msg)
    tools = [{"type": "function", "function": {"name": h["name"], "description": h["description"],
                                               "parameters": h["input_schema"]}} for h in herramientas]
    return msgs, tools


class OpenAICompatibleProveedor:
    nombre = "openai-compatible"

    def __init__(self, base_url=None, modelo=None, api_key=None, timeout=180):
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")).rstrip("/")
        self.modelo = modelo or os.environ.get("LLM_MODEL", "qwen2.5:7b")
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.timeout = timeout

    def _post(self, cuerpo):
        req = urllib.request.Request(f"{self.base_url}/chat/completions",
                                     data=json.dumps(cuerpo).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def responder(self, mensajes, herramientas, sistema):
        msgs, tools = _a_formato_openai(mensajes, herramientas, sistema)
        r = self._post({"model": self.modelo, "messages": msgs, "tools": tools, "temperature": 0})
        m = r["choices"][0]["message"]
        bloques = []
        if m.get("content"):
            bloques.append({"type": "text", "text": m["content"]})
        for i, tc in enumerate(m.get("tool_calls") or []):
            try:
                entrada = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                entrada = {"_argumentos_invalidos": tc["function"]["arguments"]}
            bloques.append({"type": "tool_use", "id": tc.get("id") or f"call_{i}",
                            "name": tc["function"]["name"], "input": entrada})
        hay_llamada = any(b["type"] == "tool_use" for b in bloques)
        return {"content": bloques, "stop_reason": "tool_use" if hay_llamada else "end_turn"}


class ProveedorLocalReglas:
    """NO es un LLM. Extrae 'E<n>: <cantidad>' del texto, pide la herramienta y redacta con plantillas."""
    nombre = "local-reglas (no es un LLM)"

    PATRON = re.compile(r"\bE(\d+)\s*[:=]\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)

    def responder(self, mensajes, herramientas, sistema):
        ultimo = mensajes[-1]
        if ultimo["role"] == "user" and isinstance(ultimo["content"], list):   # llego el resultado
            resultado = json.loads(ultimo["content"][0]["content"])
            return {"content": [{"type": "text", "text": redactar_informe(resultado)}], "stop_reason": "end_turn"}
        texto = ultimo["content"] if isinstance(ultimo["content"], str) else ""
        pares = self.PATRON.findall(texto)
        if not pares:
            return {"content": [{"type": "text", "text": (
                "Para clasificar un bloque necesito cuantas veces aparecio cada evento, por ejemplo "
                "'E5:3, E9:3, E11:3, E26:3'. No voy a opinar sobre un bloque sin esos datos.")}],
                "stop_reason": "end_turn"}
        conteos = {}
        for n, v in pares:
            v = float(v)
            conteos[f"E{n}"] = int(v) if v.is_integer() else v
        return {"content": [{"type": "tool_use", "id": "local_1", "name": "predecir_bloque",
                             "input": {"conteos": conteos}}], "stop_reason": "tool_use"}
