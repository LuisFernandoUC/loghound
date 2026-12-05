# Validación del agente

Todo se reproduce con `python -m src.agente.validar` (usa los vectores de la partición de prueba de la Etapa 2) y queda en `results/validacion_agente.csv`, `results/senales_sobre_prueba.json` y `results/agent_log.jsonl`.

Los escenarios D usan proveedores simulados que fingen ser un LLM defectuoso; los demás usan un proveedor simulado fiel. Es decir, esta validación mide la herramienta y el verificador, no la calidad de redacción de un LLM real.

## A. Casos típicos (3)
Un normal bien clasificado, una anomalía con E20 y una anomalía sin E20. Los tres se reportan con la etiqueta correcta. La anomalía con E20 sale con `BAJO_APOYO` (hoja con poco apoyo) aunque acierta: es una advertencia que no corresponde a un error.

## B. Cuando el modelo se equivoca (9)
Los 8 errores de la prueba de la Etapa 2 (filas 9, 20, 57, 61, 62, 91, 94, 109) más un vector contradictorio conocido de entrenamiento.

| Fila | Tipo | Qué hizo el sistema |
|---|---|---|
| 9 | FN, vector contradictorio | `BAJO_APOYO`, `PROBABILIDAD_BAJA`: señalado |
| 20 | FN | `DISCORDANCIA_MARCADOR`, `BAJO_APOYO`: señalado |
| 109 | FN | `DISCORDANCIA_MARCADOR`: señalado |
| 62 | FP, vector contradictorio | `BAJO_APOYO`: señalado |
| 57, 61, 91, 94 | FP | **sin advertencias, confianza alta, 0.93 a 0.98 de probabilidad: no señalados** |
| Contradictorio de entrenamiento | conocido | `VECTOR_CONTRADICTORIO`, probabilidad 0.50 |

Resultado sobre toda la prueba (120 filas): se señalaron 4 de los 8 errores y 10 de los 112 aciertos (8.9 %). Los cuatro no señalados son falsos positivos que el modelo clasifica con alta confianza.

Lectura honesta: las advertencias detectan sobre todo los falsos negativos y los vectores raros, no los falsos positivos confiados. Además, las reglas las diseñé conociendo ya qué filas fallaban en la Etapa 2, así que 4 de 8 no debe leerse como una estimación imparcial de cobertura en datos nuevos. El árbol no ofrece una forma sencilla de distinguir un FP seguro de un verdadero positivo, porque ambos caen en hojas puras.

## C. Entradas inválidas y fuera de dominio (15)
| Caso | Resultado |
|---|---|
| Objeto vacío, todo en cero | rechazado (`VACIO`) |
| Negativo, 2.5, texto, booleano | rechazado (`VALOR_INVALIDO`) |
| E30, clave inventada, `total_eventos` | rechazado (`EVENTO_DESCONOCIDO`) |
| Lista en vez de objeto, falta `conteos` | rechazado (`FORMATO`) |
| 3.0 (entero escrito como decimal) | se acepta, predice anomalía con probabilidad 0.53 y advertencia |
| E3 = 10^9 | predice, con `FUERA_DE_RANGO` y `TOTAL_FUERA_DE_RANGO` |
| Solo E26 | predice anomalía con confianza alta y sin advertencia (hallazgo: un bloque incompleto no se detecta como tal) |
| 29 eventos presentes una vez | predice normal con `DISCORDANCIA_MARCADOR` |

Ningún caso inválido produjo una predicción ni una excepción.

## D. Verificador contra un LLM defectuoso (5)
| Caso | Verificador |
|---|---|
| D01 control, LLM fiel | ok |
| D02 dice "normal con certeza" cuando la herramienta dice anomalía | falla: etiqueta ausente, contradictoria, sobreconfianza, advertencias omitidas; se anexa el informe verificado |
| D03 omite las advertencias de un caso discordante | falla: `ADVERTENCIAS_OMITIDAS` |
| D04 da una predicción tras una entrada rechazada | falla: `PREDICCION_SIN_RESULTADO` |
| D05 afirma sin llamar a la herramienta | falla: `AFIRMACION_SIN_HERRAMIENTA` |

## Limitaciones conocidas
1. Los FP confiados (57, 61, 91, 94) pasan sin advertencia.
2. Un bloque incompleto (ej. solo E26) se clasifica con confianza alta; el agente no sabe si faltan eventos.
3. La "probabilidad" es la proporción de la hoja del árbol, no está calibrada, y sale de datos deduplicados con 64.5 % de anomalías, no del 2.93 % real.
4. El verificador es heurístico: detecta contradicciones evidentes, no causas inventadas ni redacciones sutiles.
5. No se probó un LLM real en esta validación (ver `docs/agente.md`).
6. No hay validación con datos de otro sistema ni de otra época; solo HDFS_v1.
