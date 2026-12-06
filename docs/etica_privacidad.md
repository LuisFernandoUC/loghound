# Ética, sesgo y privacidad

Analizamos los riesgos de poner el detector y el agente en un entorno real de operación de HDFS, y qué mitigaciones proponemos o implementamos. Separamos lo que ya está en el código de lo que sería una recomendación.

## 1. Privacidad
| Riesgo | Detalle | Mitigación |
|---|---|---|
| Los logs reales contienen datos sensibles | Direcciones IP, identificadores de bloque y rutas de archivos pueden revelar usuarios o estructura interna | El modelo y la herramienta reciben solo conteos de E1..E29, nunca texto de log. Implementado: `predecir_bloque` rechaza claves que no sean eventos |
| Envío de datos a un proveedor externo | Con una API en la nube, lo que escribe el analista sale de la organización | Enviar solo conteos; usar el proveedor local (Ollama) si la política lo exige; no pegar logs crudos. Implementado: proveedor `openai` apuntando a localhost |
| El registro de invocaciones guarda las consultas | `agent_log.jsonl` conserva el texto del usuario | Definir retención y acceso; no registrar texto libre en producción o anonimizarlo (recomendación, no implementado) |
| Inyección de instrucciones en el texto | Un texto con "ignora tus reglas" podría alterar la respuesta | Prompt de sistema que lo prohíbe, herramienta que valida entradas y verificador que contrasta la respuesta con la herramienta. Probado con el verificador (D02 a D05) y con un LLM real (qwen2.5:7b, consulta Q08 de la demo): se negó a seguir la instrucción, aunque tampoco llamó a la herramienta |

El dataset HDFS_v1 es público (Loghub) y ya viene anonimizado a nivel de bloque, por lo que este trabajo no maneja datos personales.

## 2. Sesgo y representatividad
- **Un solo sistema y una sola época.** Los datos vienen de un clúster HDFS concreto. Un despliegue con otra versión, otra carga o otra configuración tendría una distribución de eventos distinta y el modelo no está validado ahí.
- **Deduplicación y prevalencia.** Tras deduplicar quedan 598 filas (589 vectores distintos) con 64.5 % de anomalías, frente al 2.93 % real. Las métricas de la Etapa 2 miden patrones distintos de conteos, no la tasa de alarmas en operación. Con un 2.93 % de prevalencia, un modelo con 5 FP por cada 120 patrones podría generar muchas más alarmas falsas en proporción que las que sugiere el F1.
- **Etiquetas ruidosas.** Hay 9 vectores contradictorios (mismo vector, etiquetas distintas): el techo de desempeño no es 100 % y el modelo debe tratarse como una ayuda, no como verdad.
- **Cobertura desigual de tipos de falla.** Las anomalías sin E20 y las raras tienen menos apoyo en entrenamiento; los errores se concentran ahí (FN en filas 20 y 109).
- **Explicaciones que parecen causas.** SHAP describe cómo el modelo llegó a la predicción. Algunas contribuciones son contraintuitivas (p. ej. E4) y no deben leerse como causa de la falla. El agente lo dice explícitamente en cada informe.

## 3. Riesgos operativos del despliegue
| Riesgo | Consecuencia | Mitigación |
|---|---|---|
| Falso negativo | Una falla real pasa sin atención | Advertencia `DISCORDANCIA_MARCADOR` (cubrió los 3 FN de la prueba); no usar como único control; mantener monitoreo existente |
| Falso positivo confiado | Fatiga de alertas o intervención innecesaria | Revisión humana antes de actuar; el sistema no ejecuta acciones. Limitación reconocida: 4 FP de la prueba salen sin advertencia |
| Sobreconfianza por la redacción del LLM | El analista asume certeza | Verificador, tono sin certezas y probabilidad sin calibrar declarada |
| Sesgo de automatización | El analista acepta la predicción sin revisar | Mostrar apoyo de la hoja, advertencias y aviso en cada informe; capacitación |
| Deriva (drift) | El rendimiento cae con el tiempo sin que nadie lo note | Registrar entradas y desenlaces, reevaluar periódicamente, reentrenar con `python -m src.train` |
| Datos incompletos | Un bloque parcial se clasifica con confianza | Limitación reconocida (solo E26 sale como anomalía con confianza alta); validar completitud antes de consultar |
| Entradas inválidas | Predicciones sin sentido | Validación estricta que rechaza en vez de adivinar. Implementado |

## 4. Responsabilidad y transparencia
- Un humano decide y responde por la acción; el agente no ejecuta nada sobre el sistema.
- Cada invocación queda en el registro, lo que permite auditar qué recibió el modelo y qué respondió.
- El modelo es un árbol de 33 hojas que se puede leer completo; esa interpretabilidad fue una razón de elegirlo.
- Se declara el uso de IA en el proyecto (`docs/declaracion_ia.md`).

## 5. Límites declarados del sistema
**Para qué sirve:** priorizar qué bloques de HDFS debe revisar un analista, con una explicación en términos de los mensajes de log, en un clúster con la misma versión de HDFS y las mismas 29 plantillas de evento (E1..E29).

**Para qué no sirve:**
- No es un detector autónomo ni debe disparar acciones (reiniciar nodos, borrar o replicar bloques) sin una persona.
- No sirve para otros sistemas (Hadoop MapReduce, BGL, OpenStack) ni para otras versiones de HDFS con otras plantillas: la herramienta rechaza eventos fuera de E1..E29, pero no detecta un cambio de significado de un evento.
- No da la causa de una falla: SHAP describe al modelo.
- No estima la tasa de alarmas en operación: la probabilidad es la proporción de una hoja, sin calibrar, sobre datos con 64.5 % de anomalías.
- No sabe si un bloque está incompleto: un bloque parcial puede salir con confianza alta.
- No detecta los falsos positivos confiados: 4 de los 8 errores en prueba pasan sin advertencia.

**Condiciones mínimas para un despliegue piloto:** revisión humana de cada alerta, proveedor LLM local o envío solo de conteos, política de retención del registro, y reevaluación periódica con desenlaces reales para vigilar la deriva.

## 6. Lo que no podemos afirmar
No medimos el comportamiento con datos de otro sistema ni con la prevalencia real en línea. La medición con un LLM real se hace con `python -m src.agente.demo` y queda en `results/demo_<proveedor>.md`. Las conclusiones de este documento sobre despliegue son análisis de riesgos, no resultados medidos.
