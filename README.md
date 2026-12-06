# Detección de anomalías en logs HDFS con ML clásico

Proyecto semestral de Inteligencia Artificial · Track A (ML tabular) · TEC, Sede Central Cartago
Integrantes: Luis Fernando · Fabricio Herrera

Detector de bloques anómalos en logs del sistema de archivos distribuido HDFS, con un **árbol de decisión** como modelo principal, comparado contra baselines y explicado con SHAP. Este repositorio contiene la **Etapa 2** (modelado, explicabilidad y evaluación) y la **Etapa 3** (agente con tool calling, validación, ética y artículo).

## Resumen

- **Problema:** clasificar cada bloque de HDFS como normal o anómalo a partir de cuántas veces aparece cada tipo de evento en su traza de logs.
- **Dataset:** HDFS_v1 de Loghub, con 575,061 bloques etiquetados (97.07 % normales, 2.93 % anómalos).
- **Modelo principal:** árbol de decisión, elegido por su interpretabilidad, su bajo costo y porque la literatura reporta un resultado comparable (F1 = 0.9410, Yu et al. 2024).
- **Referencias de comparación:** baseline trivial, regresión logística y el resultado de la literatura.

## Decisiones clave

| Decisión                                                 | Motivo                                                                             |
| -------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| Se descartan las columnas `Label` y `Type`               | Revelan la etiqueta (_target leakage_)                                             |
| Se deduplican los bloques con el mismo vector de conteos | El 99.9 % de los bloques está repetido; sin deduplicar, las métricas miden memoria |
| Partición 60/20/20 por vectores, estratificada           | Ningún vector queda en dos particiones                                             |
| Prueba usada una sola vez, al final                      | Evita fuga por ajuste sobre la prueba                                              |
| Métricas: precisión, recall, F1, PR-AUC y MCC            | _Accuracy_ engaña con clases desbalanceadas                                        |

## Estructura

```
notebooks/Etapa2.ipynb            cuaderno de la Etapa 2
src/features.py                   transformador de variables (necesario para cargar el .joblib)
src/data.py, src/train.py         datos, partición y reentrenamiento (python -m src.train)
src/agente/                       agente: herramienta, proveedores LLM, verificador, validación, demo
tests/                            pruebas (python -m pytest -q)
docs/articulo.md                  artículo final (formato IEEE/ACM)
docs/                             agente, validación, ética y privacidad, guía de defensa, declaración de IA
data/                             datos (ver data/README.md)
results/                          métricas y resultados de la búsqueda
figures/                          curva de aprendizaje y gráficos SHAP
models/                           modelo entrenado y metadatos
```

## Cómo reproducirlo

1. Crear un entorno con Python 3.11 o 3.12 e instalar dependencias:
   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt pytest
   ```
2. Descargar los datos siguiendo `data/README.md` y copiarlos a `data/`.
3. Ejecutar `notebooks/Etapa2.ipynb` de arriba abajo. Semilla fija: `SEED = 42`.

## Etapa 3: agente

```bash
python -m src.agente.cli --texto "Bloque con E5:3 E9:3 E11:3 E26:3 E20:1"   # modo local, sin LLM
python -m src.agente.validar                                                # 32 escenarios y evidencia en results/
python -m src.agente.demo                                                   # 9 consultas en lenguaje natural
python -m pytest -q                                                         # 34 pruebas
```

Con un LLM real la demo deja la transcripción en `results/demo_<proveedor>.md`:

```bash
python -m src.agente.demo --proveedor anthropic   # Claude, requiere ANTHROPIC_API_KEY y pip install anthropic
python -m src.agente.demo --proveedor openai      # LLM local con Ollama (ollama pull qwen2.5:7b)
```

Resultado con qwen2.5:7b local: 8/9 llamadas correctas, 7/7 conteos sin error, 9/9 respuestas aprobadas por el verificador (`results/demo_openai-qwen2.5_7b.md`).

Detalles en `docs/agente.md`. Validación en `docs/validacion_agente.md`, ética en `docs/etica_privacidad.md`, artículo en `docs/articulo.md`.

**En Google Colab:** subir `Event_occurrence_matrix.csv` y `anomaly_label.csv` a `/content`, y ejecutar el cuaderno.

## Referencias

- W. Xu, L. Huang, A. Fox, D. Patterson, M. Jordan. _Detecting Large-Scale System Problems by Mining Console Logs._ SOSP 2009.
- J. Zhu, S. He, P. He, J. Liu, M. R. Lyu. _Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics._ ISSRE 2023.
- Yu et al. _Deep Learning or Classical Machine Learning? An Empirical Study on Log-Based Anomaly Detection._ ICSE 2024.
