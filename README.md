Link del video: [text](https://youtu.be/kYd-cW1c7Yk)

# Agente para detectar bloques anómalos en HDFS

Proyecto semestral de Inteligencia Artificial · Track A · TEC, Sede Central Cartago
Luis Fernando Ureña Corrales · Fabricio Herrera Rodríguez

Un analista escribe los conteos de eventos de un bloque de HDFS (por ejemplo `E5:3 E9:3 E11:3 E26:3 E20:1`). El agente llama a la herramienta `predecir_bloque`, que ejecuta un árbol de decisión entrenado sobre HDFS_v1, y responde con la predicción, la probabilidad, la confianza, las advertencias y los eventos que más influyeron (SHAP), traducidos a su mensaje de log. El agente no decide nada: la decisión es del analista.

La metodología, los resultados y la validación están en el artículo (LaTeX, formato IEEE): [`docs/articulo.tex`](docs/articulo.tex).

## Arquitectura

```
analista -> Agente.consultar() -> LLM -> tool_use: predecir_bloque(conteos)
                                   ^                    |
                                   |                    v
                           tool_result  <-  validación + árbol + SHAP + advertencias
                                   |
                     respuesta del LLM -> verificador -> respuesta final
                                   |
                         registro JSONL de cada invocación
```

| Archivo | Papel |
| --- | --- |
| `src/agente/herramientas.py` | `predecir_bloque`: valida la entrada, predice, calcula SHAP y emite advertencias |
| `src/agente/agente.py` | Bucle de *tool calling*, prompt de sistema, verificador y registro |
| `src/agente/llm.py` | Proveedores: Anthropic, compatible con OpenAI (Ollama) y modo local de reglas |
| `src/agente/informe.py` | Informe determinista; también es la respuesta de respaldo del verificador |
| `src/agente/cli.py` | Línea de comandos |
| `src/agente/validar.py`, `escenarios.py` | 32 escenarios de validación con proveedores simulados |
| `src/agente/demo.py` | 9 consultas en lenguaje natural contra cualquier proveedor |
| `src/data.py`, `src/features.py`, `src/train.py` | Datos, variables derivadas y reentrenamiento del modelo |
| `models/` | Modelo entrenado y dominio de entrenamiento (máximos, eventos marcadores) |

## Instalación

Requiere Python 3.11 o 3.12.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt pytest
```

El modelo ya viene en `models/`. Solo si falta, se reentrena con `python -m src.train` (necesita los datos de `data/README.md`).

## Uso

**Modo local** (reglas, no es un LLM; solo entiende el formato `E5:3`):

```powershell
python -m src.agente.cli --texto "Bloque con E5:3 E9:3 E11:3 E26:3 E20:1"
```

**Con un LLM local vía Ollama** (sin clave ni costo; los datos no salen del equipo):

```powershell
ollama pull qwen2.5:7b
python -m src.agente.cli --proveedor openai --texto "Bloque con E5:3 E9:3 E11:3 E26:3 E20:1"
```
1. Instalar dependencias: `pip install -r requirements.txt`
2. Descargar los datos siguiendo `data/README.md` y copiarlos a `data/`.
3. Ejecutar `notebooks/Etapa2.ipynb` de arriba abajo. Semilla fija: `SEED = 42`.

**Con Claude:**

```powershell
pip install anthropic
$env:ANTHROPIC_API_KEY = "..."
python -m src.agente.cli --proveedor anthropic --texto "..."
```

Sin `--texto`, el CLI abre un modo interactivo. Con `--log <ruta>` se cambia el archivo de registro, que por defecto es `results/agent_log.jsonl`. Variables de entorno: `LLM_BASE_URL` (por defecto `http://localhost:11434/v1`), `LLM_MODEL` (por defecto `qwen2.5:7b`), `LLM_API_KEY` y `ANTHROPIC_MODEL`.

## La herramienta `predecir_bloque`

Entrada: `{"conteos": {"E5": 3, "E20": 1}}`. Los eventos ausentes cuentan como 0.

**Rechaza sin predecir:** entradas vacías o todo en cero, eventos fuera de E1..E29, valores negativos, decimales, texto o booleanos, y formatos incorrectos.

**Predice pero advierte:**

| Advertencia | Cuándo |
| --- | --- |
| `FUERA_DE_RANGO`, `TOTAL_FUERA_DE_RANGO` | Un conteo o el total supera el máximo visto en entrenamiento |
| `VECTOR_CONTRADICTORIO` | El vector aparece en entrenamiento con ambas etiquetas |
| `DISCORDANCIA_MARCADOR` | Predice normal, pero hay un evento casi exclusivo de anomalías (E7, E8, E10, E12–E15, E20, E27) |
| `BAJO_APOYO` | La hoja del árbol se apoya en menos de 5 bloques de entrenamiento |
| `PROBABILIDAD_BAJA` | Probabilidad entre 0.30 y 0.70 |

**El verificador** revisa con reglas que la respuesta del LLM coincida con la herramienta: etiqueta correcta, sin certeza cuando hay advertencias, advertencias mencionadas y ninguna predicción si la entrada fue rechazada o no se llamó a la herramienta. Si falla, anexa el informe verificado. No detecta variables inventadas en la explicación.

## Validación y evidencia

```powershell
python -m src.agente.validar
python -m src.agente.demo --proveedor openai
python -m pytest -q
```

| Archivo en `results/` | Contenido |
| --- | --- |
| `agent_log.jsonl` | Cada consulta, invocación (entrada, salida, duración) y respuesta final de los 32 escenarios |
| `validacion_agente.csv`, `senales_sobre_prueba.json` | Resultado por escenario; errores del modelo señalados por las advertencias (4 de 8) |
| `demo_openai-qwen2.5_7b.md` | Transcripción con LLM real: 8/9 llamadas correctas, 7/7 conteos sin error, 9/9 respuestas aprobadas por el verificador |
| `demo_local.md` | La misma demo con el modo de reglas (6/9) |
| `demo_agent_log.jsonl` | Registro de las sesiones de la demo |
| `llm_explicacion_inventada.jsonl` | Caso en que el LLM citó variables que la herramienta no devolvió |

## Límites

Sirve para priorizar la revisión de bloques de HDFS con las mismas 29 plantillas de evento. No es un detector autónomo, la probabilidad no está calibrada, no detecta bloques incompletos y deja pasar sin aviso 4 de los 8 errores del modelo en prueba. El detalle está en las secciones VIII y IX del artículo.
