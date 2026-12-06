# Agente de apoyo para analistas (Etapa 3)

## Qué hace

Un analista pega los conteos de eventos de un bloque HDFS (por ejemplo `E5:3 E9:3 E11:3 E26:3 E20:1`). El agente llama a la herramienta `predecir_bloque`, que ejecuta el árbol de decisión de la Etapa 2, y redacta un informe en español con la predicción, la probabilidad, la confianza, las advertencias y las variables que más influyeron (SHAP) traducidas a su mensaje de log.

El agente no decide nada por su cuenta: es un asistente que consulta el modelo y explica. La decisión final es del analista.

## Arquitectura

```
usuario -> Agente.consultar() -> proveedor LLM -> tool_use predecir_bloque
                                      ^                    |
                                      |                    v
                              tool_result  <-  DetectorBloques (validación + árbol + SHAP + advertencias)
                                      |
                        respuesta -> verificador -> respuesta final
                                      |
                              results/agent_log.jsonl
```

| Archivo                      | Papel                                                                                                      |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `src/features.py`            | `EventFeatures` (debe vivir en un módulo para que el `.joblib` cargue fuera del cuaderno)                  |
| `src/train.py`               | Reentrena con los mejores parámetros de la Etapa 2, guarda el modelo y `models/dominio_entrenamiento.json` |
| `src/agente/herramientas.py` | `DetectorBloques.predecir_bloque`: validación, predicción, SHAP por instancia, advertencias                |
| `src/agente/llm.py`          | Proveedores: `AnthropicProveedor`, `OpenAICompatibleProveedor` (Ollama u otro), `ProveedorLocalReglas`     |
| `src/agente/agente.py`       | Bucle de tool calling, prompt de sistema, registro JSONL, verificador                                      |
| `src/agente/informe.py`      | Informe determinista en español (también es la respuesta de respaldo del verificador)                      |
| `src/agente/validar.py`      | Corre los escenarios de validación y escribe la evidencia en `results/`                                    |
| `src/agente/demo.py`         | 9 consultas en lenguaje natural contra cualquier proveedor; transcripción y métricas en `results/demo_*`   |

## La herramienta `predecir_bloque`

Entrada: `{"conteos": {"E5": 3, "E20": 1}}`. Los eventos ausentes cuentan como 0.

Salida: `estado` (`ok`, `advertencia` o `rechazado`), `prediccion`, `probabilidad_anomalia`, `confianza`, `apoyo_hoja`, `contribuciones` (top 5 por SHAP con la plantilla del log), `advertencias`, `notas`, `vector_conocido` y un `aviso_metodologico`.

Rechaza (sin predecir): objeto vacío o todo en cero, claves que no sean E1..E29, valores negativos, no enteros, texto o booleanos, y formato incorrecto.

Advertencias (se predice, pero se pide revisión):

| Código                                   | Cuándo                                                                     |
| ---------------------------------------- | -------------------------------------------------------------------------- |
| `FUERA_DE_RANGO`, `TOTAL_FUERA_DE_RANGO` | un conteo o el total supera el máximo visto en entrenamiento               |
| `VECTOR_CONTRADICTORIO`                  | el mismo vector aparece en entrenamiento con etiquetas distintas           |
| `DISCORDANCIA_MARCADOR`                  | predice normal pero hay un evento casi exclusivo de anomalías (p. ej. E20) |
| `BAJO_APOYO`                             | la hoja del árbol se apoya en menos de 5 bloques de entrenamiento          |
| `PROBABILIDAD_BAJA`                      | probabilidad entre 0.30 y 0.70 (confianza baja)                            |

Umbrales: apoyo mínimo 5, confianza alta ≥ 0.90, baja < 0.70; marcadores de anomalía = eventos con presencia ≤ 2 % en normales y ≥ 5 % en anomalías (calculado sobre entrenamiento+validación).

## Verificador

Revisa con reglas de texto (no es un LLM) que la respuesta sea coherente con el resultado de la herramienta: etiqueta correcta, sin palabras de certeza si hay advertencias o confianza no alta, advertencias mencionadas, y ninguna predicción si la entrada fue rechazada o si no se llamó a la herramienta. Si falla, se anexa el informe verificado de la herramienta. Es una red de seguridad heurística: puede dejar pasar redacciones raras y no detecta causas inventadas.

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
python -m src.train                    # solo si falta models/arbol_mejorado_hdfs.joblib

# Sin LLM (reglas locales, NO es un modelo de lenguaje; sirve para probar la integración)
python -m src.agente.cli --texto "Bloque con E5:3 E9:3 E11:3 E26:3 E20:1"

# Con Claude (requiere pip install anthropic y la clave en el entorno)
export ANTHROPIC_API_KEY=...
python -m src.agente.cli --proveedor anthropic --texto "..."

# Con un LLM local vía Ollama (sin API ni costo)
ollama pull qwen2.5:7b
python -m src.agente.cli --proveedor openai --texto "..."
```

Variables: `ANTHROPIC_MODEL`, `LLM_BASE_URL` (por defecto `http://localhost:11434/v1`), `LLM_MODEL` (por defecto `qwen2.5:7b`), `LLM_API_KEY`.

## Evidencia verificable

- `results/agent_log.jsonl`: una línea por consulta, por invocación de la herramienta (entrada, salida, duración en ms) y por respuesta final con el veredicto del verificador.
- `results/validacion_agente.csv`: 32 escenarios (ver `docs/validacion_agente.md`).
- `results/demo_<proveedor>.md` y `.csv`: transcripción de las 9 consultas en lenguaje natural de `python -m src.agente.demo`, con llamada, argumentos, resultado, respuesta final y veredicto del verificador. El registro de esas sesiones queda en `results/demo_agent_log.jsonl`.
- `python -m pytest -q`: 34 pruebas.

**LLM real.** El proveedor `openai` se probó con qwen2.5:7b servido por Ollama en local: `results/demo_openai-qwen2.5_7b.md` (8/9 llamadas correctas, 7/7 conteos sin error, 9/9 respuestas aprobadas por el verificador). El proveedor `anthropic` solo se ha probado contra un cliente simulado.

**Pendiente para la entrega:** grabar un video corto del flujo: una consulta con `python -m src.agente.cli --proveedor openai`, la línea correspondiente en `results/agent_log.jsonl` y la transcripción de la demo.
