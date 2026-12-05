# Secciones del artículo para la Etapa 3

Para pegar en el borrador del artículo. Mantiene la estructura IEEE/ACM. Las cifras salen de `results/` y del cuaderno de la Etapa 2.

## V. Explicabilidad (XAI)
Aplicamos SHAP (TreeExplainer) sobre el árbol final. Las variables con mayor importancia media absoluta fueron `tipos_distintos` (0.213), E20 (0.122), E28 (0.061), E3 (0.044), E27 (0.040) y E4 (0.036). Que la variable derivada `tipos_distintos` encabece la lista indica que, además de qué eventos aparecen, importa cuán variada es la traza del bloque.

E20 corresponde al mensaje "Unexpected error trying to delete block ... BlockInfo not found in volumeMap", y su peso es coherente con que sea casi exclusivo de bloques anómalos. En cambio, el peso de E4 no tiene una explicación evidente: lo reportamos como una contribución del modelo que no sabemos interpretar, y no como causa de una falla. SHAP explica el modelo, no el sistema.

## VI. Agente con tool calling
Construimos un agente que expone el modelo como la herramienta `predecir_bloque`. El analista entrega conteos de eventos; el LLM llama a la herramienta, recibe predicción, probabilidad, confianza, advertencias y contribuciones SHAP con la plantilla de cada evento, y redacta un informe. Un verificador heurístico contrasta la respuesta con el resultado de la herramienta y, si hay incoherencia, anexa el informe verificado. Cada invocación se registra en JSONL.

Validamos el agente con 32 escenarios (casos típicos, errores del modelo, entradas inválidas y un LLM simulado defectuoso). Las 15 entradas inválidas fueron rechazadas o marcadas sin producir predicciones espurias. Sobre los 8 errores de la prueba, las advertencias señalaron 4 (los 3 falsos negativos y un falso positivo contradictorio), y 10 de 112 aciertos (8.9 %). Los 4 falsos positivos restantes se reportaron con confianza alta y sin advertencia, lo que muestra que el agente no corrige los errores del modelo y que un árbol con hojas puras no ofrece señales de incertidumbre para ellos. Las reglas de advertencia se diseñaron conociendo los errores de la Etapa 2, por lo que esta cobertura no es una estimación imparcial.

## VII. Discusión
**Desempeño.** El árbol mejorado obtuvo F1 = 0.949 en prueba (IC 95 % bootstrap [0.909, 0.981]), con matriz 74/5/3/38, MCC 0.854 y PR-AUC 0.916. La regresión logística obtuvo 0.968 y el árbol por defecto 0.941; el resultado de la literatura es 0.941 (Yu et al., ICSE 2024). Con una prueba de 120 vectores, las diferencias de pocas centésimas están dentro del intervalo de incertidumbre, por lo que no afirmamos que el árbol sea mejor que la regresión logística: lo elegimos por su interpretabilidad y su costo (inferencia de 0.43 µs por bloque).

**Datos.** Deduplicamos 575,061 bloques a 598 vectores distintos, con 64.5 % de anomalías; los resultados describen patrones de conteos, no la tasa de alarmas en operación, donde la prevalencia es del 2.93 %. Nueve vectores tienen etiquetas contradictorias, lo que fija un techo por debajo del 100 %.

**Errores.** Los 8 errores de prueba son 3 falsos negativos (filas 9, 20 y 109) y 5 falsos positivos (filas 57, 61, 62, 91 y 94); las filas 9 y 62 son el mismo vector contradictorio, que aparece con ambas etiquetas. Reportamos todos en lugar de elegir ejemplos.

**Riesgos y ética.** Los datos vienen de un solo sistema, las probabilidades no están calibradas y hay riesgo de sesgo de automatización. Mitigamos con validación de entradas, advertencias, revisión humana obligatoria y registro de invocaciones; el análisis completo está en `docs/etica_privacidad.md`.

## VIII. Limitaciones
1. Partición de prueba pequeña (120 vectores): intervalos amplios.
2. Un solo dataset (HDFS_v1) y una sola época.
3. Probabilidades sin calibrar, derivadas de datos deduplicados.
4. Falsos positivos confiados que el agente no detecta.
5. El agente se validó con proveedores simulados; el comportamiento con un LLM real depende del modelo y debe medirse aparte.

## IX. Conclusiones
Un árbol de decisión sobre conteos de eventos alcanza un F1 de 0.949 en HDFS_v1, comparable a lo reportado en la literatura y a una regresión logística, con un costo de inferencia mínimo y una explicación local por SHAP. Integrado como herramienta de un agente, permite que un analista consulte bloques en lenguaje natural, siempre que el sistema rechace entradas inválidas, advierta cuando el resultado es dudoso y deje la decisión a una persona. Quedan como trabajo futuro la calibración de probabilidades, la validación con otros sistemas y datos reales con la prevalencia verdadera, y la medición del agente con un LLM real.
