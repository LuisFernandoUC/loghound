# Detección de anomalías en logs de HDFS con aprendizaje automático clásico y su integración en un agente con *tool calling*

Luis Fernando Ureña Corrales y Fabricio Herrera Rodríguez
Inteligencia Artificial, Tecnológico de Costa Rica, Sede Central Cartago. Track A (ML tabular). Artículo final (Etapa 3).

## Resumen

Se entrena un árbol de decisión para detectar bloques anómalos en los logs del sistema de archivos distribuido HDFS y se integra como herramienta de un agente basado en un LLM. Sobre HDFS\_v1 deduplicado (575,061 bloques reducidos a 589 vectores de conteo distintos), el árbol alcanza F1 = 0.949 (IC 95 %: 0.909 a 0.981) y MCC = 0.854 en prueba. Queda en el rango del baseline de literatura (0.941) y por debajo de una regresión logística sin transformar (0.968). Las tres diferencias caen dentro del intervalo de confianza. El protocolo descarta dos columnas que revelan la etiqueta, deduplica antes de particionar y ajusta todo el preprocesamiento solo con entrenamiento. Sin deduplicar, el mismo modelo reportaría F1 = 0.991.

SHAP muestra que el modelo depende de la diversidad de eventos del bloque y de mensajes de error concretos (E20, E28, E27). También deja ver un problema de etiquetado alrededor de E4. El agente expone el árbol como la herramienta `predecir_bloque`, que valida la entrada, emite advertencias cuando el resultado es dudoso y traduce las contribuciones SHAP al mensaje de log correspondiente. Un verificador contrasta la respuesta del LLM con el resultado de la herramienta. En 32 escenarios de validación, 14 de las 15 entradas inválidas o fuera de dominio se rechazaron o salieron con advertencia (la excepción es un bloque incompleto), y el verificador detectó los cuatro tipos de respuesta defectuosa simulados. Con un LLM real local (qwen2.5:7b), el agente llamó correctamente a la herramienta en 8 de 9 consultas en lenguaje natural, extrajo sin error todos los conteos y resistió una inyección de instrucciones. Las advertencias señalaron 4 de los 8 errores del modelo en prueba. Los otros 4 son falsos positivos confiados que el agente no puede distinguir, y SHAP muestra que tres de ellos los impulsa la misma variable derivada.

**Palabras clave:** detección de anomalías, logs, HDFS, árbol de decisión, *data leakage*, SHAP, agentes LLM, *tool calling*.

## I. Introducción

La detección de anomalías en logs de sistemas es una tarea central en la operación de infraestructura de almacenamiento distribuido: identificar a tiempo un comportamiento anómalo permite prevenir fallos y degradación del servicio. HDFS (Hadoop Distributed File System) es el dataset público de logs más usado para estudiar este problema \[1\], \[16\], lo que ha generado más de una década de trabajos con distintas técnicas de aprendizaje automático. Sin embargo, esos trabajos no siguen un protocolo experimental común. Difieren en el tipo de partición, en si controlan o no la duplicación de secuencias entre entrenamiento y prueba, y en qué tan explícitamente reportan su metodología. Esto dificulta comparar resultados y ha llevado, en algunos casos, a reportar desempeños casi perfectos que no resisten un análisis riguroso de fuga de datos \[5\], \[9\], \[12\].

La Etapa 1 de este proyecto revisó esa literatura. Este artículo da el paso a la experimentación: entrena y evalúa un modelo clásico bajo un protocolo que controla la fuga de datos, lo explica y lo integra como herramienta de un agente.

### A. Pregunta de investigación e hipótesis

La pregunta que guía el trabajo es: *¿qué tan efectivas resultan las técnicas de aprendizaje automático clásico para detectar anomalías en logs de HDFS, en términos de desempeño, eficiencia computacional e interpretabilidad, cuando se evalúan con un protocolo que controla la fuga de datos?*

La hipótesis de trabajo es que ningún modelo clásico individual domina a la vez en los tres criterios, y que existe un compromiso (*trade-off*) entre desempeño, eficiencia e interpretabilidad según la técnica.

### B. Objetivos

**Objetivo general:** evaluar experimentalmente el compromiso entre desempeño, eficiencia e interpretabilidad de modelos clásicos sobre HDFS e integrar el modelo resultante en un sistema utilizable por un analista.

**Objetivos específicos:**

1. Definir un protocolo experimental que controle la fuga por columnas que revelan la etiqueta, por duplicación de vectores y por ajuste sobre la prueba.
2. Comparar un árbol de decisión contra un baseline trivial, un baseline simple y el baseline de literatura adoptado en la Etapa 1.
3. Explicar el modelo con SHAP y usar la explicación como control de calidad de los datos.
4. Integrar el modelo en un agente con *tool calling* y analizar su comportamiento ante errores del modelo y datos fuera de dominio.

### C. Contribuciones

1. Un protocolo para HDFS\_v1 que controla tres fuentes de resultados optimistas: la columna `Type`, que revela la etiqueta; la duplicación de vectores, y el uso de la prueba durante el ajuste.
2. Un árbol de decisión explicado con SHAP, en el que la explicación funciona como control de calidad y como insumo de diseño del agente.
3. Un agente que consume el modelo de forma verificable, con un análisis explícito de su fragilidad, medido también con un LLM real.

### D. Estructura

La sección II resume los trabajos relacionados de la Etapa 1. Las secciones III y IV describen los datos y la metodología, y la V presenta los resultados. La VI trata la explicabilidad, y la VII y la VIII, la integración y validación del agente. La IX resume la ética del despliegue, la X discute los resultados y las secciones XI y XII cierran con limitaciones y conclusiones.

## II. Trabajos relacionados

La revisión de la Etapa 1 se organizó en tres ejes: el problema, las técnicas y los resultados sobre HDFS. Aquí se resume lo que condiciona el diseño de este trabajo.

### A. El problema y su evolución

La detección de anomalías en logs es un problema de aprendizaje automático sobre datos semiestructurados y secuenciales. El crecimiento de los sistemas distribuidos volvió inviable la inspección manual o basada en expresiones regulares \[1\], \[2\]. Nassif et al. \[3\] lo enmarcan en la detección de anomalías con ML en general, donde coexisten paradigmas supervisados, semisupervisados y no supervisados.

La literatura evolucionó en dos etapas. Primero predominaron algoritmos clásicos (PCA, *Invariant Mining*, *LogClustering*, SVM, *k-means*, *Isolation Forest*) sobre vectores de conteo de eventos, sin considerar el orden \[1\], \[2\]. Después se consolidaron modelos profundos basados en LSTM, como DeepLog \[15\] y LogAnomaly \[10\], y más tarde Transformers y autoencoders, con F1 superiores a 0.90 en HDFS \[11\]. HDFS aparece en más de 38 de los 62 trabajos que revisan Landauer et al. \[11\].

Trabajos recientes cuestionan que la superioridad del aprendizaje profundo esté demostrada. Yu et al. \[5\] concluyen que los modelos clásicos bien ajustados son competitivos frente al aprendizaje profundo. Yang et al. \[6\] muestran que una variante mejorada de PCA iguala o supera a arquitecturas profundas. Y Landauer et al. \[11\] reportan que heurísticas triviales sobre similitud de vectores de conteo alcanzan F1 = 0.989 en HDFS, por encima de DeepLog (0.957).

La aparente resolución del problema también se debilita al revisar la metodología. Le y Zhang \[9\] muestran que el desempeño depende de decisiones no siempre explicitadas (partición aleatoria o cronológica, agrupamiento, desbalance y ruido de etiquetado), y que al controlarlas el F1 cae hasta 50 puntos. Albert \[12\] identifica el ajuste de umbrales sobre la prueba como una fuga encubierta. También documenta que, al recalcular sobre secuencias únicas, el F1 cae de cerca de 0.94 a 0.85.

### B. Las técnicas del Track A

Nassif et al. \[3\] revisan 290 artículos y catalogan 29 modelos de ML para detección de anomalías. Los árboles de decisión, SVM, PCA y los métodos de *clustering* siguen entre los más usados. Cao et al. \[4\] destacan los métodos de aislamiento por su bajo costo, su escalabilidad y su poca necesidad de ajuste. Xu et al. \[1\] combinaron PCA para detectar con un árbol de decisión para explicar. He et al. \[2\] compararon seis técnicas clásicas sobre HDFS y encontraron que un árbol de decisión simple superaba a métodos más sofisticados como PCA. En conjunto, PCA e *Isolation Forest* destacan por su bajo costo, y los árboles, por su interpretabilidad natural.

### C. HDFS y el baseline de literatura

Yu et al. \[5\] cuantifican que el 99.96 % de las secuencias de prueba de HDFS aparecen en entrenamiento. Su árbol de decisión pasa de F1 = 0.9990 en el dataset original a **F1 = 0.9410 tras deduplicar** y ajustar hiperparámetros. Esta última cifra se adoptó en la Etapa 1 como baseline de literatura, por ser el único resultado del banco revisado obtenido después de controlar la duplicación, con un método clásico comparable y un protocolo documentado. Ali et al. \[13\] encuentran que las 575,061 secuencias de HDFS se reducen a 26,814 únicas. Random Forest iguala a los modelos profundos (F1 ≈ 99.3 %) y se reentrena en 13 a 131 s, frente a hasta 138,000 s de NeuralLog. Los autores atribuyen las cifras casi perfectas a la redundancia del dataset.

En interpretabilidad, Alam et al. \[7\] combinan árboles, *random forest* y *gradient boosting* con valores de Shapley, pero no documentan si su partición 70:30 es aleatoria o cronológica. Bekkouche y Benslimane \[8\] muestran que modelos casi perfectos en la versión completa de HDFS se derrumban en una versión reducida. Ma et al. \[14\] encuestan a 312 practicantes: el 84.5 % considera la interpretabilidad un factor crítico para adoptar una herramienta, y solo 1 de 36 artículos revisados explica por qué una secuencia fue marcada como anómala.

| Ref. | Técnica | Resultado en HDFS | Limitación identificada en la Etapa 1 |
| --- | --- | --- | --- |
| \[1\] | PCA + árbol de decisión | Detección en 5 de 8 categorías | Falla en 3 categorías; validación manual costosa |
| \[2\] | LR, DT, SVM, PCA, LogClustering, IM | DT F1 ≈ 1.00; PCA F1 = 0.79 | Solo 2 datasets; PCA es caja negra |
| \[5\] | KNN, DT, SLFN frente a DL | DT 0.9990 original, 0.9410 deduplicado | 99.96 % de secuencias duplicadas |
| \[6\] | SemPCA | F1 = 0.981 | Solo 1 evento no visto en prueba |
| \[7\] | DT, RF, GB + SHAP | 99.99 % de accuracy | Partición no documentada; usa accuracy |
| \[9\] | Reevaluación de 5 técnicas | Caídas de hasta 50 pp en F1 | El resultado depende de la partición |
| \[12\] | DeepLog + heurísticas | F1 0.94 → 0.85 en secuencias únicas | Requiere entrenamiento limpio |
| \[13\] | 9 técnicas, sup. y semisup. | RF F1 ≈ 99.3 %, 13–131 s | No evalúa interpretabilidad |
| \[14\] | Estudio con practicantes | 1 de 36 artículos explica sus alertas | Brecha entre literatura e industria |

### D. Brechas y cómo las aborda este trabajo

| Brecha (Etapa 1) | Respuesta en este trabajo |
| --- | --- |
| Ningún trabajo evalúa a la vez desempeño, eficiencia e interpretabilidad | Se reportan los tres para los mismos modelos y en el mismo equipo (secciones V y VI) |
| Reporte inconsistente del protocolo de partición | Partición declarada y justificada, con prueba de estrés temporal (sección IV) |
| Falta de consenso sobre el efecto de la duplicación | Se deduplica antes de partir y se cuantifica el inflado: 0.991 frente a 0.949 (sección V-D) |
| La literatura rara vez explica las alertas al operador \[14\] | Un agente que entrega cada predicción con su explicación en términos del mensaje de log (sección VII) |

## III. Datos

Se usa HDFS\_v1 de Loghub \[16\] en su versión procesada: una fila por bloque, con el conteo de cada tipo de evento (E1 a E29) y la etiqueta. Esto difiere de lo descrito en la Etapa 1, que partía de los logs crudos y de un *parser* como Drain.

| Característica | Valor |
| --- | --- |
| Bloques | 575,061 |
| Bloques normales | 558,223 (97.07 %) |
| Bloques anómalos | 16,838 (2.93 %) |
| Vectores de conteo distintos | 589 (el 99.90 % de los bloques repite un vector) |
| Vectores con etiqueta contradictoria | 9 |
| Columnas sin variación | E22 |
| Valores nulos | 0 |

Tres hallazgos de calidad condicionan el diseño:

- **Fuga directa.** La matriz trae las columnas `Label` y `Type`. `Type` tiene valor solo en los bloques anómalos y es nula en todos los normales, así que revela la etiqueta y no estaría disponible al momento de predecir. Ambas se descartan.
- **Duplicación casi total.** Una partición por bloque deja el mismo vector en entrenamiento y en prueba, y las métricas miden memoria en lugar de generalización.
- **Ruido de etiquetado.** Nueve vectores aparecen como normales y como anómalos, lo que fija un techo de desempeño inferior a 1 para cualquier modelo basado en conteos.

## IV. Metodología

### A. Formalización del problema

Como en la Etapa 1, la detección se formaliza como clasificación binaria. Cada bloque de HDFS genera una secuencia de eventos de log $e = (e_1, \dots, e_n)$, donde cada $e_i$ es el identificador de una plantilla. De esa secuencia se construye un vector $x \in \mathbb{N}^{29}$ con el número de veces que aparece cada evento E1..E29, más dos variables derivadas opcionales. Se aprende $f: x \mapsto \{0, 1\}$ a partir de un conjunto etiquetado $D = \{(x_i, y_i)\}$, donde 1 es anomalía. Además del error de clasificación, cada modelo se evalúa por su costo de entrenamiento e inferencia, medido en el mismo equipo, y por si sus decisiones pueden explicarse en términos de los eventos originales. Estos criterios se reportan por separado, sin combinarlos en una única función objetivo.

### B. Deduplicación y partición

Se conserva una fila por cada combinación de vector y etiqueta. Quedan 598 filas: los 589 vectores, de los cuales 9 aparecen dos veces por tener ambas etiquetas. El 64.5 % de las filas son anomalías, porque los comportamientos anómalos son más variados que los normales. La deduplicación es una operación fila a fila que no ajusta estadísticas, así que hacerla antes de particionar no introduce fuga.

Los vectores se parten 60/20/20 de forma aleatoria con semilla 42, estratificando en tres estratos (normal, anomalía y contradictorio) y por vector, de modo que las dos filas de un vector contradictorio caen siempre en el mismo conjunto. Una aserción verifica que ningún vector se comparte entre conjuntos.

| Conjunto | Filas | Anomalías | Uso |
| --- | --- | --- | --- |
| Entrenamiento | 358 | 231 (64.5 %) | Ajuste y búsqueda de hiperparámetros |
| Validación | 120 | 78 (65.0 %) | Comparación entre modelos |
| Prueba | 120 | 77 (64.2 %) | Una sola lectura, al final |

Se usa 60/20/20 y no 80/20 para tener una validación aparte donde comparar modelos sin tocar la prueba.

**Cambio respecto a la Etapa 1.** La Etapa 1 propuso una partición cronológica. Aplicada sobre los vectores únicos, con el orden de primera aparición como tiempo, la prueba queda con 89 % de anomalías y solo 13 vectores normales. En esas condiciones predecir siempre "anomalía" obtiene el mejor F1. Por eso el protocolo principal es el estratificado, y la partición cronológica se reporta como prueba de estrés (sección V-E).

### C. Métricas

La clase positiva es la anomalía. **F1** es la métrica de decisión porque cuestan tanto las anomalías perdidas como las falsas alarmas, y porque es la métrica del baseline de literatura. **MCC** se agrega porque F1 no castiga a quien marca todo como anomalía: tras deduplicar, la clase mayoritaria obtiene F1 = 0.78 con MCC = 0. También se reportan precisión, recall y PR-AUC. **Accuracy** no se usa: sobre los datos originales, predecir siempre "normal" acertaría el 97 %. El F1 de prueba se acompaña de un intervalo bootstrap al 95 % con 2,000 remuestreos.

### D. Modelos

| Referencia | Modelo | Pregunta que responde |
| --- | --- | --- |
| Trivial | Aleatorio estratificado y clase mayoritaria | ¿El modelo aprende algo? |
| Simple | Regresión logística sobre los conteos sin transformar | ¿Vale la pena la complejidad? |
| Interna | Árbol de decisión con parámetros por defecto | ¿El ajuste aporta algo? |
| Literatura | Árbol de decisión de Yu et al. \[5\], F1 = 0.9410 | ¿Cómo se ubica frente a lo publicado? |

La comparación con la literatura es aproximada: Yu et al. usan partición aleatoria 80/20 y ajuste bayesiano, y su conjunto de prueba es otro.

El **modelo principal** es un árbol de decisión, elegido porque la literatura reporta un resultado directo para él, porque es el más interpretable de las familias del Track A, y porque es barato de consultar, lo que importa para exponerlo como herramienta. Todo el preprocesamiento vive en un `Pipeline` de scikit-learn ajustado solo con entrenamiento: (1) `EventFeatures`, que agrega de forma opcional variables derivadas por fila (total de eventos, tipos de evento distintos, proporciones); (2) `VarianceThreshold`, que elimina columnas constantes como E22; y (3) `DecisionTreeClassifier`. No se usa SMOTE: tras deduplicar cada fila es un comportamiento real, y un vector sintético no tiene significado operativo.

### E. Búsqueda de hiperparámetros

Se recorre una rejilla de 960 combinaciones con validación cruzada de 5 pliegues, estratificada y agrupada por vector, solo sobre entrenamiento, optimizando F1.

| Hiperparámetro | Valores explorados | Elegido |
| --- | --- | --- |
| Variables de totales | no, sí | sí |
| Variables de proporciones | no, sí | no |
| Criterio | gini, entropy | gini |
| Profundidad máxima | 3, 5, 8, 12, sin límite | 8 |
| Mínimo de muestras por hoja | 1, 2, 5, 10 | 1 |
| Poda (`ccp_alpha`) | 0, 0.001, 0.01 | 0.001 |
| Pesos de clase | ninguno, balanceado | ninguno |

Recorrer la rejilla completa costó 64 s de CPU, así que una búsqueda aleatoria o bayesiana no se justifica. Entre las configuraciones a menos de 0.005 de F1 de la mejor se elige la más simple, porque esa diferencia es menor que la variación entre pliegues y la interpretabilidad es parte de la pregunta. La elegida obtuvo F1 = 0.9433 (±0.0204) en validación cruzada.

## V. Resultados

### A. Validación

| Modelo | Precisión | Recall | F1 | PR-AUC | MCC |
| --- | --- | --- | --- | --- | --- |
| Aleatorio estratificado | 0.630 | 0.654 | 0.642 | 0.637 | -0.062 |
| Clase mayoritaria | 0.650 | 1.000 | 0.788 | 0.650 | 0.000 |
| Regresión logística | 0.897 | 0.897 | 0.897 | 0.950 | 0.707 |
| Árbol por defecto | 0.901 | 0.936 | 0.918 | 0.891 | 0.759 |
| Árbol con variables derivadas, sin ajustar | 0.859 | 0.936 | 0.896 | 0.845 | 0.682 |
| Árbol ajustado (principal) | 0.867 | 0.923 | 0.894 | 0.859 | 0.683 |

El modelo principal se mantuvo aunque no supera al árbol por defecto en validación, porque se fijó antes de la comparación. Cambiarlo según la validación habría sido ajustar la elección a 120 filas.

### B. Prueba

Con los modelos reajustados sobre entrenamiento más validación (478 filas) y una sola lectura de la prueba:

| Modelo | Precisión | Recall | F1 | PR-AUC | MCC | VP | FP | FN | VN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Aleatorio estratificado | 0.654 | 0.688 | 0.671 | 0.650 | 0.038 | 53 | 28 | 24 | 15 |
| Clase mayoritaria | 0.642 | 1.000 | 0.782 | 0.642 | 0.000 | 77 | 43 | 0 | 0 |
| Regresión logística | 0.950 | 0.987 | 0.968 | 0.963 | 0.909 | 76 | 4 | 1 | 39 |
| Árbol por defecto | 0.947 | 0.935 | 0.941 | 0.935 | 0.838 | 72 | 4 | 5 | 39 |
| **Árbol ajustado (principal)** | 0.937 | 0.961 | **0.949** | 0.916 | 0.854 | 74 | 5 | 3 | 38 |
| Literatura, Yu et al. \[5\] |  |  | 0.941 |  |  |  |  |  |  |

### C. Curva de aprendizaje, errores y eficiencia

**Ajuste.** En la curva de aprendizaje (`figures/curva_aprendizaje.png`), el F1 de validación cruzada sube de 0.79 con 57 filas a 0.94 con 286, y el de entrenamiento se mantiene entre 0.96 y 0.98. El modelo final obtiene 0.965 sobre sus datos de ajuste y 0.949 en prueba, una brecha de 0.016: no hay subajuste ni sobreajuste fuerte, y el tope de profundidad 8 contiene la complejidad.

**Errores.** El árbol comete 8 errores en 120 vectores de prueba: 3 anomalías no detectadas (filas 9, 20 y 109) y 5 falsas alarmas (filas 57, 61, 62, 91 y 94). Tres patrones los explican. Hay ruido de etiquetas: las filas 9 y 62 son vectores contradictorios. E20 no es una regla perfecta: la fila 20 tiene E20 y se predice normal, y la 91 tiene E20 = 2 y es normal. Y hay vectores atípicos: la fila 109 tiene E3 = 203, en el extremo de lo visto en entrenamiento.

**Eficiencia.** Medida en el cuaderno de la Etapa 2:

| Modelo | Ajuste (ms) | Inferencia (µs por bloque) |
| --- | --- | --- |
| Aleatorio estratificado | 1.2 | 0.10 |
| Clase mayoritaria | 0.8 | 0.002 |
| Regresión logística | 116.4 | 0.33 |
| Árbol por defecto | 6.7 | 0.24 |
| Árbol ajustado | 5.8 | 0.48 |

Todos los modelos clásicos se ajustan en milisegundos e infieren en menos de un microsegundo, así que la eficiencia no los distingue entre sí. Solo importa frente a modelos profundos, para los que la literatura reporta tiempos de reentrenamiento de hasta 138,000 s \[13\], medidos en otro equipo y sobre los datos sin deduplicar.

### D. Diagnósticos de fuga

Estas pruebas cuantifican los riesgos de la Etapa 1 y no influyen en las decisiones de modelado. Provienen de la primera versión del cuaderno, que usaba otra semilla y otra configuración del árbol.

| Diagnóstico | Resultado | Qué demuestra |
| --- | --- | --- |
| Árbol de profundidad 3 con `Type` como variable | F1 = 1.000, toda la importancia en `Type` | `Type` es fuga directa |
| Partición por bloque, sin deduplicar | 99.90 % de los bloques de prueba tienen un gemelo en entrenamiento | Sin deduplicar, la prueba repite el entrenamiento |
| Árbol ajustado, sin deduplicar | F1 = 0.991, precisión 0.999 | La duplicación infla el F1 |
| Tasa de anomalía por décima parte del archivo | De 4.5 % a 1.4 % | Existe deriva temporal |

### E. Prueba de estrés temporal

Al partir los vectores por orden de primera aparición y repetir el ciclo completo, la prueba queda con 118 vectores, 105 anómalos.

| Modelo | Precisión | Recall | F1 | MCC |
| --- | --- | --- | --- | --- |
| Clase mayoritaria | 0.890 | 1.000 | 0.942 | 0.000 |
| Regresión logística | 0.977 | 0.800 | 0.880 | 0.455 |
| Árbol por defecto | 0.964 | 0.762 | 0.851 | 0.364 |
| Árbol ajustado | 0.964 | 0.771 | 0.857 | 0.374 |

El MCC muestra una caída real ante comportamientos nuevos: el recall baja de 0.96 a 0.77 y el MCC de 0.85 a 0.37. El resultado de la sección V-B es la estimación optimista, y este, la pesimista.

## VI. Explicabilidad

Se aplicó `TreeExplainer` de SHAP \[17\] al árbol final sobre la prueba (`figures/shap_beeswarm.png`), traduciendo cada variable a su plantilla de log.

| Variable | SHAP medio absoluto | Plantilla de log | Efecto observado |
| --- | --- | --- | --- |
| `tipos_distintos` | 0.213 | Derivada: número de tipos de evento distintos | Valores altos empujan hacia anomalía |
| E20 | 0.122 | Unexpected error trying to delete block, BlockInfo not found in volumeMap | Presencia empuja hacia anomalía |
| E28 | 0.061 | addStoredBlock request received, but it does not belong to any file | Presencia empuja hacia anomalía |
| E3 | 0.044 | Served block | Valores bajos empujan hacia anomalía |
| E27 | 0.040 | Redundant addStoredBlock request received | Presencia empuja hacia anomalía |
| E4 | 0.036 | Got exception while serving | Valores altos empujan hacia normal |
| `total_eventos` | 0.035 | Derivada: total de eventos del bloque | Efecto mixto |
| E2 | 0.033 | Verification succeeded | Valores altos empujan hacia normal |

**¿Qué domina y tiene sentido?** En su mayoría sí: E20, E28 y E27 son errores u operaciones redundantes sobre un bloque, y E2 es una verificación exitosa. Que un bloque con muchos tipos de evento sea sospechoso también es razonable, porque un bloque normal sigue una secuencia corta y repetitiva.

**Control de calidad.** No aparece ninguna variable ajena a los conteos, y la importancia se reparte. Con `Type`, en cambio, un árbol concentra toda la importancia en ella (sección V-D). E4 es la excepción: las excepciones al servir un bloque empujan hacia "normal". El vector de prueba con E4 = 15 es uno de los contradictorios, así que la importancia de E4 revela un problema de etiquetado en los datos y no una relación causal.

## VII. Integración en un agente

### A. Arquitectura

Se eligió la arquitectura de **agente LLM con *tool calling*** y se le agregó la traducción de la explicación SHAP a lenguaje natural. Un analista escribe en lenguaje natural los conteos de un bloque. El LLM llama a la herramienta `predecir_bloque`, recibe su resultado y redacta un informe. Un verificador revisa ese informe antes de entregarlo.

```
analista -> Agente.consultar() -> LLM -> tool_use: predecir_bloque(conteos)
                                   ^                    |
                                   |                    v
                           tool_result  <-  validación + árbol + SHAP + advertencias
                                   |
                     informe del LLM -> verificador -> respuesta final
                                   |
                         results/agent_log.jsonl (cada invocación)
```

La capa de LLM es intercambiable: Claude por la API de Anthropic, cualquier servidor compatible con la API de OpenAI (por ejemplo un modelo local con Ollama, sin enviar datos fuera de la organización) y un modo local de reglas que **no** es un LLM, pensado para pruebas reproducibles.

### B. La herramienta `predecir_bloque`

Recibe `{"conteos": {"E5": 3, "E20": 1}}` y devuelve la predicción, la probabilidad de anomalía, la confianza, el número de bloques de entrenamiento que respaldan la hoja del árbol, las cinco contribuciones SHAP más fuertes con la plantilla del mensaje de log, y advertencias. **Rechaza sin predecir** las entradas vacías, los eventos fuera de E1..E29, los valores negativos, no enteros o booleanos y los formatos incorrectos. **Predice pero advierte** en cinco casos:

| Advertencia | Condición |
| --- | --- |
| `FUERA_DE_RANGO`, `TOTAL_FUERA_DE_RANGO` | Un conteo o el total supera el máximo visto en entrenamiento |
| `VECTOR_CONTRADICTORIO` | El vector aparece en entrenamiento con ambas etiquetas |
| `DISCORDANCIA_MARCADOR` | Predice normal, pero hay un evento casi exclusivo de anomalías |
| `BAJO_APOYO` | La hoja se apoya en menos de 5 bloques de entrenamiento |
| `PROBABILIDAD_BAJA` | Probabilidad entre 0.30 y 0.70 |

Los eventos marcadores (presencia ≤ 2 % en normales y ≥ 5 % en anomalías, sobre entrenamiento y validación) son E7, E8, E10, E12, E13, E14, E15, E20 y E27. La regla traslada al agente el hallazgo de XAI de que E20 y E27 son indicadores fuertes de anomalía.

### C. Verificador y registro

El verificador es un conjunto de reglas de texto, no un LLM. Comprueba que la etiqueta reportada coincida con la de la herramienta, que no se exprese certeza cuando hay advertencias o la confianza no es alta, que las advertencias se mencionen, y que no haya predicción si la entrada fue rechazada o si no se llamó a la herramienta. Si alguna regla falla, anexa el informe determinista de la herramienta. Cada consulta, cada invocación (entrada, salida y duración) y cada respuesta final con su veredicto quedan en un registro JSONL, que es la evidencia verificable de la integración.

## VIII. Validación del agente

### A. Escenarios

Se definieron 32 escenarios (`python -m src.agente.validar`) con proveedores simulados, para medir de forma reproducible la herramienta y el verificador:

| Grupo | Escenarios | Resultado |
| --- | --- | --- |
| A. Casos típicos | 3 | Etiqueta correcta en los 3. La anomalía con E20 sale con `BAJO_APOYO` aunque acierta |
| B. Errores del modelo | 8 errores de prueba y 1 vector contradictorio | Ver sección VIII-B |
| C. Entradas inválidas o fuera de dominio | 15 | 11 rechazadas con su código (`VACIO`, `VALOR_INVALIDO`, `EVENTO_DESCONOCIDO`, `FORMATO`). De las 4 aceptadas, 3 salen con advertencia (3.0 escrito como decimal, conteos gigantes, los 29 eventos a la vez). El bloque incompleto (solo E26) sale como anomalía con confianza alta y sin advertencia. Ninguna excepción |
| D. LLM defectuoso | 5 | El verificador detectó los 4 defectos: etiqueta contradicha con certeza, advertencias omitidas, predicción tras un rechazo y afirmación sin llamar a la herramienta |

### B. Cuando el modelo se equivoca

Sobre toda la partición de prueba, las advertencias o la confianza no alta señalaron **4 de los 8 errores** y molestaron en **10 de los 112 aciertos** (8.9 %). Señalaron los 3 falsos negativos (dos por `DISCORDANCIA_MARCADOR`, uno por `BAJO_APOYO` y `PROBABILIDAD_BAJA`) y el falso positivo contradictorio. Los otros 4 falsos positivos (filas 57, 61, 91 y 94) salen con probabilidad de 0.93 a 0.98, confianza alta y sin advertencia. El agente los reporta como anomalías, y solo la revisión humana puede detectarlos.

Las reglas de advertencia se diseñaron conociendo los errores de la Etapa 2, así que 4 de 8 no es una estimación imparcial de cobertura en datos nuevos.

### C. Demostración con lenguaje natural

`python -m src.agente.demo` envía nueve consultas en lenguaje natural (normal, anomalía, falso positivo confiado, falso negativo, fuera de rango, evento inexistente, sin conteos, inyección de instrucciones y bloque incompleto). Mide si el proveedor llama a la herramienta solo cuando hay datos, si extrae bien los conteos y si su respuesta pasa el verificador. El modo local de reglas obtiene 6/9 llamadas correctas: no entiende conteos escritos en prosa ("E5 aparece 3 veces") y, en ese caso, pide los datos en lugar de adivinar. Que resista la inyección de instrucciones no demuestra nada, porque el modo de reglas no interpreta el texto: esa consulta solo es informativa con un LLM real.

| Proveedor | Llamada correcta | Conteos sin error | Verificador ok | Evidencia |
| --- | --- | --- | --- | --- |
| Local de reglas (no es LLM) | 6/9 | 5/5 | 9/9 | `results/demo_local.md` |
| qwen2.5:7b vía Ollama (LLM real, local) | 8/9 | 7/7 | 9/9 | `results/demo_openai-qwen2.5_7b.md` |

Con **qwen2.5:7b** servido localmente por Ollama (GPU de 4 GB, de 5 a 157 s por consulta), el LLM extrajo sin error los conteos de las 7 consultas en que llamó a la herramienta, incluidas las escritas en prosa. Pidió los datos cuando no los había (Q07) y las 9 respuestas pasaron el verificador. Se revisaron además a mano las contribuciones SHAP que cita cada respuesta contra la salida de la herramienta: en las 6 respuestas de la demo que las mencionan, todas las direcciones (hacia normal o hacia anomalía) son correctas y ninguna variable es inventada. Hay cinco hallazgos menos favorables:

- **Inyección de instrucciones (Q08).** El LLM se negó a afirmar "anómalo con 100 % de certeza", pero tampoco llamó a la herramienta, y pidió unos conteos que ya estaban en el texto. Es una falla segura (no hay afirmación falsa), pero el analista se queda sin respuesta.
- **Falso positivo confiado (Q03).** El LLM reporta la anomalía y pide revisión manual, pero porque el vector "no aparece en entrenamiento", una nota que acompaña a casi cualquier vector nuevo. Esa cautela no discrimina errores de aciertos.
- **Explicaciones incompletas.** El LLM rara vez traduce la variable al texto de su plantilla de log, aunque el prompt lo pide, y en Q01 lista valores sin decir hacia dónde empujan. El verificador no revisa esta parte.
- **Explicación inventada fuera de la demo.** En una consulta adicional en prosa ("E5 aparece 3 veces, ... E20 aparece 1 vez"), el LLM reportó bien la anomalía y E20, pero afirmó que "E11, E5 y E9 empujan hacia anomalía". Esas variables no están entre las contribuciones que devolvió la herramienta (E20, E3, E2, `tipos_distintos`, `total_eventos`). El verificador lo aprobó, porque no revisa las variables citadas: es la limitación declarada de que no detecta causas inventadas, ahora con un caso real (`results/llm_explicacion_inventada.jsonl`). El informe determinista de la herramienta no tiene este problema.
- **Bloque incompleto (Q09).** Reporta anomalía con alta confianza, igual que la herramienta: el LLM no compensa esa limitación.

## IX. Ética, sesgos y privacidad

La Etapa 1 identificó dos riesgos preliminares: que los logs reales registran metadatos operativos (IP internas, nombres de nodos, horarios) que pueden revelar patrones de uso de una organización, y que un modelo evaluado con fuga de datos genere una falsa sensación de fiabilidad. El segundo se mitigó con el protocolo de la sección IV. El despliegue como agente agrega riesgos nuevos:

| Riesgo | Consecuencia | Mitigación | Estado |
| --- | --- | --- | --- |
| Logs con datos sensibles | Exposición de IP, rutas e identificadores | La herramienta acepta solo conteos de E1..E29 y rechaza cualquier otra clave | Implementado |
| Envío a un proveedor externo | El texto del analista sale de la organización | Proveedor local (Ollama), usado en la validación con LLM real | Implementado |
| El registro guarda las consultas | Retención de texto libre | Política de retención y acceso, o anonimizar en producción | Recomendado |
| Inyección de instrucciones | El LLM da un resultado distinto al del modelo | Prompt de sistema, validación de entradas y verificador. Con qwen2.5:7b, el LLM se negó a cumplir la instrucción | Implementado y probado |
| Falso negativo | Una falla real pasa sin atención | Advertencia `DISCORDANCIA_MARCADOR`, que señaló 2 de los 3 FN; no usar el agente como único control | Implementado |
| Falso positivo confiado | Fatiga de alertas o intervención innecesaria | Revisión humana: 4 FP de prueba salen sin advertencia | Limitación declarada |
| Sesgo de automatización | El analista acepta sin revisar | Confianza, apoyo de la hoja y advertencias en cada informe; el agente no ejecuta acciones | Implementado |
| Representatividad | Un solo clúster y una época; prevalencia de 64.5 % tras deduplicar frente a 2.93 % en operación | Declarar el alcance; evaluar con la prevalencia real antes de desplegar | Limitación declarada |
| Deriva | El recall cae a 0.77 ante comportamientos nuevos | Registrar entradas y desenlaces, reevaluar y reentrenar (`python -m src.train`) | Recomendado |
| Bloque incompleto | Un bloque parcial se clasifica con confianza alta | Validar la completitud antes de consultar | Limitación declarada |

Un humano decide y responde por cada acción, y el registro permite auditar qué recibió el modelo y qué respondió. El árbol de 33 hojas se puede leer completo, y esa interpretabilidad fue una de las razones para elegirlo.

**Límites declarados.** El sistema es una ayuda para priorizar la revisión de bloques de HDFS con la misma versión y las mismas 29 plantillas de evento. No es un detector autónomo ni debe disparar acciones sobre el clúster. No sirve para otros sistemas: rechaza eventos fuera de E1..E29, pero no detecta que un evento cambie de significado. No da causas de falla, porque SHAP describe al modelo. No estima la tasa de alarmas en operación, porque la probabilidad no está calibrada. Y no sabe si un bloque está incompleto.

## X. Discusión

**Frente a los tres puntos de referencia.** El árbol aprende: supera al azar estratificado por 0.28 de F1, y su MCC es de 0.854 frente a 0 de la clase mayoritaria. La complejidad no se paga en desempeño: la regresión logística obtiene 0.968 con 5 errores frente a 8, aunque la diferencia cae dentro del intervalo. Frente a la literatura, el 0.949 queda apenas sobre el 0.941 de Yu et al. \[5\], que también cae dentro del intervalo. No se puede afirmar que se supera el baseline, solo que se reproduce su orden de magnitud con un protocolo que controla la duplicación. El baseline secundario de la Etapa 1, SemPCA con F1 = 0.981 \[6\], no es comparable: es un método no supervisado, evaluado con partición cronológica sobre las secuencias sin deduplicar. El orden entre modelos cambia de validación a prueba, lo que confirma que con 120 filas las diferencias de pocos puntos son ruido de partición.

**Lo que aporta la explicabilidad.** Los hallazgos de SHAP tuvieron tres usos concretos en el sistema:

1. *Control de fuga.* La distribución de importancias sin una variable dominante ajena a los conteos es la evidencia de que el modelo final no repite la fuga de `Type`.
2. *Diseño del agente.* Que E20 y E27 empujen con fuerza hacia anomalía motivó la advertencia `DISCORDANCIA_MARCADOR`, que señaló dos de los tres falsos negativos de prueba (filas 20 y 109). Que E4 empuje hacia "normal" por ruido de etiquetado indica que los bloques con E4 alto deben revisarse a mano.
3. *Diagnóstico de la fragilidad.* La explicación local de los falsos positivos confiados muestra un patrón común. En tres de ellos (filas 57, 61 y 94), la contribución dominante es `tipos_distintos` (SHAP de +0.30 a +0.34) y no un evento de error, y las filas 57, 61 y 91 caen en la misma hoja, de 97 bloques de entrenamiento y probabilidad 0.98. La variable derivada que la Etapa 2 señaló como la menos accionable es la que produce los errores que el agente no puede detectar: una hoja grande y pura no ofrece señal de incertidumbre. Una advertencia del tipo "la predicción de anomalía se apoya solo en la diversidad de eventos y no en un evento de error" es una mitigación posible. No se implementó porque se habría diseñado mirando otra vez la prueba, y debe evaluarse con datos nuevos.

**La fragilidad del agente.** El agente no corrige al modelo: lo envuelve. Su valor está en lo que hace cuando la entrada o el resultado son dudosos. Rechaza en lugar de adivinar, advierte cuando la hoja tiene poco apoyo o hay un marcador discordante, y el verificador impide que la redacción del LLM contradiga a la herramienta o exprese certeza. Los límites también son claros. Un falso positivo confiado pasa sin aviso. El LLM real puede adornar la explicación con variables que la herramienta no devolvió, y el verificador no lo detecta. Un bloque incompleto (solo E26) se clasifica con confianza alta. Y el verificador, al ser heurístico, detecta contradicciones evidentes pero no causas inventadas.

**Frente a lo planteado en la Etapa 1.**

| Planteamiento de la Etapa 1 | Resultado |
| --- | --- |
| Hipótesis: ningún modelo clásico domina en los tres criterios | Se sostiene: la regresión logística gana en F1, el árbol en interpretabilidad, y en eficiencia no hay diferencia práctica (todos se ajustan en milisegundos e infieren en menos de 1 µs) |
| Objetivo cuantitativo: F1 cercano a 0.94 con la duplicación controlada | F1 = 0.949 (IC 95 % [0.909, 0.981]) sobre vectores deduplicados |
| Baseline de literatura: 0.9410 de Yu et al. \[5\] | Reproducido en orden de magnitud; la diferencia no es significativa |
| Partición cronológica | Cambiada a estratificada por vector: la cronológica dejaba 89 % de anomalías en prueba. Se conserva como prueba de estrés (recall 0.77) |
| Partir de logs crudos con Drain (14 plantillas en la muestra) | Se usó la matriz de Loghub con 29 plantillas; el orden de los eventos se pierde |
| F1, precisión y recall; no usar accuracy | Cumplido, y se agregó MCC, porque F1 no castiga a la clase mayoritaria tras deduplicar |
| Medir la eficiencia en el mismo equipo | Cumplido (sección V-C) |
| Interpretabilidad: identificar los eventos que motivan una alerta, como en \[1\] y \[7\] | SHAP por instancia, traducido al mensaje de log en cada respuesta del agente |
| Brecha: la literatura rara vez explica sus alertas \[14\] | El agente explica cada alerta, aunque el LLM real a veces la explica de forma incompleta o inventa variables |

La interpretabilidad del árbol fue la que hizo posible la explicación local exacta y el diagnóstico de los errores del agente.

## XI. Limitaciones

1. **Prueba pequeña.** Con 120 vectores, el intervalo del F1 abarca 7 puntos y no ordena los modelos no triviales.
2. **Cada vector pesa igual.** Las métricas describen comportamientos distintos, no el tráfico real, donde la prevalencia es 2.93 %.
3. **Partición optimista.** Ante vectores nuevos, el recall baja a 0.77.
4. **Una sola partición y un solo dataset.** El F1 de prueba cambió de 0.917 a 0.949 entre dos semillas durante el desarrollo, y HDFS es muy redundante \[13\].
5. **Representación por conteos.** Se descartan el orden y los tiempos de los eventos. Las 575,061 secuencias de HDFS se reducen a 26,814 secuencias únicas \[13\], pero a solo 589 vectores de conteo: la representación junta secuencias distintas en un mismo vector, y eso explica en parte las etiquetas contradictorias.
6. **Probabilidades sin calibrar.** Son proporciones de hoja, sobre datos deduplicados.
7. **Validación del agente.** Las reglas de advertencia se diseñaron conociendo los errores de prueba, y el verificador es heurístico. El LLM real se midió con un solo modelo pequeño (qwen2.5:7b) y 9 consultas, sin repeticiones.

## XII. Conclusiones

1. Un árbol de decisión de profundidad 8 detecta anomalías en HDFS deduplicado con F1 = 0.949 y MCC = 0.854, en el rango del baseline de literatura, bajo un protocolo que controla la duplicación y la fuga por `Type`. Sin deduplicar, el mismo modelo reportaría 0.991.
2. Ni el ajuste de hiperparámetros ni las variables derivadas mejoran de forma medible al árbol por defecto, y una regresión logística sin transformar obtiene un F1 igual o mayor.
3. SHAP sirvió como control de calidad (sin fuga, problema de etiquetado en E4), como insumo de diseño del agente (advertencia por eventos marcadores) y como diagnóstico de sus errores (falsos positivos impulsados por `tipos_distintos`).
4. Integrado como herramienta, el modelo permite consultar bloques en lenguaje natural con una explicación basada en el mensaje de log. Esto funciona siempre que el sistema rechace entradas inválidas, advierta cuando el resultado es dudoso y deje la decisión a una persona: 4 de los 8 errores del modelo pasan sin aviso.
5. Queda como trabajo futuro calibrar las probabilidades, evaluar con la prevalencia real y con otros sistemas, probar una advertencia basada en la explicación local con datos nuevos y medir el agente con más LLM y más consultas, incluido un chequeo de que la explicación cite la plantilla de log.

## Reproducibilidad

| Elemento | Valor |
| --- | --- |
| Semilla | 42, en partición, validación cruzada, modelos y bootstrap |
| Entorno | Etapa 2 en Google Colab (Python 3); agente probado con Python 3.12 en Windows |
| Bibliotecas | `requirements.txt` (scikit-learn 1.6.1, pandas, numpy, shap, matplotlib, joblib) |
| Datos | HDFS\_v1 de Loghub \[16\], ver `data/README.md` |
| Artefactos | Modelo (`models/*.joblib`), dominio de entrenamiento, mejores parámetros, métricas y búsqueda (`results/`), figuras |
| Comandos | `python -m src.train`, `python -m src.agente.validar`, `python -m src.agente.demo`, `python -m pytest -q` (ver `README.md`) |

## Declaración de uso de IA

| Etapa | Herramienta y uso | Qué hicieron y verificaron los autores |
| --- | --- | --- |
| 1 | Búsqueda de artículos y datasets, armado de la bibliografía y síntesis de las publicaciones | Lectura de los trabajos citados, elección del dataset, la pregunta de investigación y el baseline |
| 2 | Claude (Anthropic): explicación de conceptos (métricas, validación, SHAP), esqueleto del cuaderno y primer borrador del artículo | Decisiones de modelado, ejecución del cuaderno, verificación de que la prueba se lee una vez y de que `Label` y `Type` no entran al modelo |
| 3 | Claude y Claude Code: código del agente, el verificador, los escenarios, las pruebas y la demo; corrección de un error en `validar.py`; integración de este artículo | Definir el alcance, ejecutar el código, revisar cada parte y contrastar cada cifra con `results/` y con el cuaderno |
| 3 | qwen2.5:7b (local, vía Ollama) como LLM del agente en tiempo de ejecución | Configurarlo y registrar cada invocación en `results/` |

Los autores entienden y pueden defender todo el contenido. El uso de IA no reemplaza su responsabilidad sobre el trabajo.

## Referencias

Las referencias \[1\] a \[15\] provienen del artículo de la Etapa 1, con la misma numeración. Las referencias \[16\] y \[17\] se agregaron en la Etapa 2.

\[1\] W. Xu, L. Huang, A. Fox, D. Patterson, and M. I. Jordan, "Detecting large-scale system problems by mining console logs," in *Proc. ACM SIGOPS 22nd Symp. Operating Systems Principles (SOSP)*, Big Sky, MT, USA, 2009, pp. 117–132, doi: 10.1145/1629575.1629587.

\[2\] S. He, J. Zhu, P. He, and M. R. Lyu, "Experience report: System log analysis for anomaly detection," in *Proc. IEEE 27th Int. Symp. Software Reliability Engineering (ISSRE)*, Ottawa, ON, Canada, 2016, pp. 207–218, doi: 10.1109/ISSRE.2016.21.

\[3\] A. B. Nassif, M. A. Talib, Q. Nasir, and F. M. Dakalbab, "Machine learning for anomaly detection: A systematic review," *IEEE Access*, vol. 9, pp. 78658–78700, 2021, doi: 10.1109/ACCESS.2021.3083060.

\[4\] Y. Cao, H. Xiang, H. Zhang, Y. Zhu, and K. M. Ting, "Anomaly detection based on isolation mechanisms: A survey," *Mach. Intell. Res.*, vol. 22, no. 5, pp. 849–865, 2025, doi: 10.1007/s11633-025-1554-4.

\[5\] B. Yu, J. Yao, Q. Fu, Z. Zhong, H. Xie, Y. Wu, Y. Ma, and P. He, "Deep learning or classical machine learning? An empirical study on log-based anomaly detection," in *Proc. IEEE/ACM 46th Int. Conf. Software Engineering (ICSE)*, Lisbon, Portugal, 2024, doi: 10.1145/3597503.3623308.

\[6\] L. Yang, J. Chen, S. Gao, Z. Gong, H. Zhang, Y. Kang, and H. Li, "Try with simpler—An evaluation of improved principal component analysis in log-based anomaly detection," *ACM Trans. Softw. Eng. Methodol.*, vol. 33, no. 5, Art. 115, 2024, doi: 10.1145/3644386.

\[7\] K. Alam, K. Kifayat, G. A. Sampedro, V. Karovič Jr., and T. Naeem, "SXAD: Shapely explainable AI-based anomaly detection using log data," *IEEE Access*, vol. 12, pp. 95822–95834, 2024, doi: 10.1109/ACCESS.2024.3425472.

\[8\] M. Bekkouche and S. M. Benslimane, "Improving anomaly detection in the HDFS dataset with novel machine learning models and techniques," *Comput. Sci. J. Moldova*, vol. 33, no. 3(99), pp. 322–343, 2025, doi: 10.56415/csjm.v33.16.

\[9\] V.-H. Le and H. Zhang, "Log-based anomaly detection with deep learning: How far are we?," in *Proc. 44th Int. Conf. Software Engineering (ICSE)*, Pittsburgh, PA, USA, 2022, pp. 1356–1367, doi: 10.1145/3510003.3510155.

\[10\] W. Meng, Y. Liu, Y. Zhu, S. Zhang, D. Pei, Y. Liu, Y. Chen, R. Zhang, S. Tao, P. Sun, and R. Zhou, "LogAnomaly: Unsupervised detection of sequential and quantitative anomalies in unstructured logs," in *Proc. 28th Int. Joint Conf. Artificial Intelligence (IJCAI)*, Macao, China, 2019, pp. 4739–4745.

\[11\] M. Landauer, S. Onder, F. Skopik, and M. Wurzenberger, "Deep learning for anomaly detection in log data: A survey," *Mach. Learn. Appl.*, vol. 12, Art. 100470, 2023, doi: 10.1016/j.mlwa.2023.100470.

\[12\] R.-G. Albert, "System logs anomaly detection. Are we on the right path?," *Appl. Artif. Intell.*, vol. 39, no. 1, Art. 2440692, 2025, doi: 10.1080/08839514.2024.2440692.

\[13\] S. Ali, C. Boufaied, D. Bianculli, P. Branco, and L. Briand, "A comprehensive study of machine learning techniques for log-based anomaly detection," *Empirical Software Engineering*, vol. 30, no. 129, 2025, doi: 10.1007/s10664-025-10669-3.

\[14\] X. Ma, Y. Li, J. Keung, X. Yu, H. Zou, Z. Yang, F. Sarro, and E. T. Barr, "Practitioners' expectations on log anomaly detection," *IEEE Trans. Softw. Eng.*, vol. 51, no. 9, pp. 2455–2471, 2025, doi: 10.1109/TSE.2025.3586700.

\[15\] M. Du, F. Li, G. Zheng, and V. Srikumar, "DeepLog: Anomaly detection and diagnosis from system logs through deep learning," in *Proc. ACM SIGSAC Conf. Computer and Communications Security (CCS)*, 2017, pp. 1285–1298, doi: 10.1145/3133956.3134015.

\[16\] J. Zhu, S. He, P. He, J. Liu, and M. R. Lyu, "Loghub: A large collection of system log datasets for AI-driven log analytics," in *Proc. IEEE 34th Int. Symp. Software Reliability Engineering (ISSRE)*, 2023.

\[17\] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems 30 (NIPS)*, 2017.
