# Declaración de uso de inteligencia artificial

Proyecto: Detección de anomalías en logs de HDFS (Track A). Integrantes: Luis Fernando Ureña Corrales y Fabricio Herrera Rodríguez.

## Herramientas
Claude (Anthropic) como asistente de estudio y de programación durante las Etapas 2 y 3.

## Para qué se usó
| Etapa | Uso | Qué hicimos nosotros |
|---|---|---|
| 2 | Explicación de conceptos (métricas, validación, SHAP), preparación de la defensa | Diseño y ejecución del cuaderno, decisiones de modelado y resultados |
| 3 | Generación del código del agente (`src/agente`), del verificador, de los escenarios y de las pruebas; borradores de los documentos de ética, validación y artículo | Definir el alcance, ejecutar el código, revisar y entender cada parte, y verificar las cifras contra `results/` |
| 3 | Con Claude Code: revisión del proyecto contra la rúbrica de la Etapa 3, integración de las secciones en el artículo final (`docs/articulo.md`), script de demostración (`src/agente/demo.py`), corrección de un error en `validar.py` (columna `error_modelo`), límites declarados en ética y guía de defensa | Revisar cada cambio, volver a ejecutar las pruebas y la validación, y contrastar con `results/` y el cuaderno las cifras que se movieron (589 vectores / 598 filas, 0.48 µs de inferencia, 11 de 15 entradas rechazadas) |
| 3 | El agente puede usar un LLM (Claude u otro) en tiempo de ejecución como parte del sistema entregado | Configurarlo y registrar su uso en `results/agent_log.jsonl` |

## Verificación
Las cifras del artículo se contrastaron con los archivos de `results/` y con la ejecución de `python -m src.agente.validar` y `python -m pytest`. Las referencias bibliográficas se revisaron manualmente.

## Responsabilidad
Los integrantes entendemos y podemos explicar y defender todo el contenido entregado. El uso de la IA no reemplaza nuestra responsabilidad sobre el trabajo.
