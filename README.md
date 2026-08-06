# Predicción de riesgo de bajo peso al nacer en Boyacá, Colombia

Sistema de alerta temprana desarrollado sobre los microdatos de Estadísticas Vitales del DANE. El trabajo compara una red neuronal **Wide & Deep** implementada con `FeatureSpace` de Keras frente a XGBoost y a un árbol de decisión, bajo **validación temporal**: el entrenamiento emplea los nacimientos registrados en 2023 y la evaluación se realiza sobre los de 2024.

**Autor:** Nelson Leonardo Páez Arias · Universidad Pedagógica y Tecnológica de Colombia · Ingeniería Electrónica

![Python](https://img.shields.io/badge/Python-3.10--3.12-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange) ![Keras](https://img.shields.io/badge/Keras-3.13-red) ![XGBoost](https://img.shields.io/badge/XGBoost-3.2-green)

---

## Resultado principal

> Al alertar sobre el **15 %** de las gestantes con mayor riesgo estimado, el sistema captura el **30,6 %** de los casos reales de bajo peso al nacer, cifra equivalente a **2,03 veces** el rendimiento de una selección aleatoria.

---

## Tabla de contenidos

1. [Planteamiento del problema](#planteamiento-del-problema)
2. [Datos](#datos)
3. [Hallazgo: errores de codificación en el diccionario DANE](#hallazgo-errores-de-codificación-en-el-diccionario-dane)
4. [Análisis exploratorio](#análisis-exploratorio)
5. [FeatureSpace y variables cruzadas](#featurespace-y-variables-cruzadas)
6. [Arquitectura Wide & Deep](#arquitectura-wide--deep)
7. [Metodología de validación](#metodología-de-validación)
8. [Métricas empleadas](#métricas-empleadas)
9. [Definición del punto de operación](#definición-del-punto-de-operación)
10. [Resultados](#resultados)
11. [Anexos](#anexos)
12. [Limitaciones](#limitaciones)
13. [Ejecución](#ejecución)

---

## Planteamiento del problema

El bajo peso al nacer, definido por la OMS como un peso inferior a 2.500 g, constituye uno de los principales predictores de mortalidad neonatal y de complicaciones en el desarrollo infantil. En el departamento de Boyacá, el acceso tardío a los controles prenatales, la residencia rural dispersa y las barreras socioeconómicas dificultan la identificación oportuna de las gestantes en riesgo.

El modelo emplea exclusivamente variables disponibles antes del parto. Esta restricción es deliberada y reduce el rendimiento máximo alcanzable, pero constituye la condición que convierte al sistema en una herramienta aplicable durante la gestación en lugar de una descripción retrospectiva de un desenlace ya ocurrido.

---

## Datos

Microdatos de Estadísticas Vitales del DANE, filtrados al departamento de Boyacá mediante `COD_DPTO = 15`.

| Conjunto | Registros | Prevalencia | Uso |
|---|---|---|---|
| Entrenamiento (2023, 80 %) | 9.260 | 11,02 % | Ajuste de pesos |
| Validación interna (2023, 20 %) | 2.316 | 11,01 % | Callbacks y umbral |
| **Prueba temporal (2024)** | **10.374** | **10,54 %** | **Medición final** |

Los archivos CSV no se versionan en el repositorio, dado que son de acceso público y ocupan aproximadamente 150 MB. El procedimiento de descarga se documenta en [`data/README.md`](data/README.md).

### Variables predictoras

| Variable | Descripción | Transformación |
|---|---|---|
| `NUMCONSUL` | Consultas prenatales | `float_discretized` (8 rangos) |
| `N_HIJOSV` | Hijos nacidos vivos, incluido el actual | `float_normalized` |
| `N_EMB` | Embarazos, incluido el actual | `float_normalized` |
| `EDAD_MADRE` | Rango etario (1 = 10 a 14 años … 9 = 50 a 54 años) | `integer_categorical` |
| `EST_CIVM` | Estado conyugal | `integer_categorical` |
| `NIV_EDUM` | Nivel educativo | `integer_categorical` |
| `SEG_SOCIAL` | Régimen de seguridad social | `integer_categorical` |
| `AREA_RES` | Área de residencia | `integer_categorical` |
| `MUL_PARTO` | Multiplicidad del embarazo | `integer_categorical` |

---

## Hallazgo: errores de codificación en el diccionario DANE

En este apartado se identifica el aporte de mayor utilidad, tres variables no siguen la codificación que cabría suponer, y en los tres casos el error resulta indetectable a simple vista, dado que el código se ejecuta sin generar excepciones y produce resultados aparentemente razonables.

La verificación se realizó contra el [diccionario oficial](https://microdatos.dane.gov.co/index.php/catalog/878/data-dictionary/F46?file_name=BD-EEVV-Nacimientos-2024) y contra los datos observados.

### 1. La variable `PESO_NAC` no expresa gramos

Corresponde a categorías ordinales del 1 al 8.

| Código | Rango | Clase |
|---|---|---|
| 1 a 4 | Menos de 2.500 g | **Bajo peso** |
| 5 | Entre 2.500 y 2.999 g | Normal |
| 6 | Entre 3.000 y 3.499 g | Normal |
| 7 | Entre 3.500 y 3.999 g | Normal |
| 8 | 4.000 g o más | Normal |
| 9 | Sin información | *excluido* |

El corte correcto abarca las categorías **1 a 4**, no 1 a 5. La versión inicial del proyecto situaba el límite en 5, lo que eleva la prevalencia del 11 % al 44 % y suprime por completo la señal. Con esa definición el modelo queda obligado a distinguir un neonato de 2.800 g de uno de 3.100 g a partir del estado conyugal de la madre, y los tres algoritmos convergían a un AUC próximo a 0,55, valor indistinguible del que produce clasificar la totalidad de los registros como bajo peso.

**Procedimiento de verificación.** Se aplicaron tres comprobaciones independientes.

- Con el corte en 4, la prevalencia obtenida (11,0 %) coincide con la tasa nacional real de bajo peso al nacer, cercana al 9 %. Con el corte en 5 la prevalencia asciende a 44 %, valor clínicamente imposible.
- La moda de la distribución se ubica en la categoría 6, resultado consistente con un peso medio colombiano aproximado de 3.200 g.
- La categoría 8 representa el 1,5 % de los nacimientos, proporción que corresponde con exactitud a la tasa real de macrosomía (4.000 g o más). Si esa categoría significara «3.500 g o más», la proporción esperada rondaría el 15 %.

### 2. La variable `NIV_EDUM` utiliza códigos de dos dígitos

La clasificación real abarca los valores `01` a `13` más el centinela `99`, y no una escala de 1 a 7.

`01` Preescolar · `02` Básica primaria · `03` Básica secundaria · `04` Media académica · `05` Media técnica · `06` Normalista · `07` Técnica profesional · `08` Tecnológica · `09` Profesional · `10` Especialización · `11` Maestría · `12` Doctorado · **`13` Ninguno** · `99` Sin información

El código `13` corresponde a **«Ninguno»** y no a un nivel de posgrado. Interpretarlo como una escala ascendente invierte la variable socioeconómica más informativa del conjunto, de modo que el modelo aprende que la ausencia de educación constituye el nivel más alto.

**Procedimiento de verificación.** El cruce con `ULTCURMAD`, que registra el último año cursado, muestra que la totalidad de los registros con `NIV_EDUM = 13` presenta `ULTCURMAD = 0`, es decir, ningún año de estudio aprobado. La revisión evidenció además que el centinela de ausencia es `99` y no `9`, por lo que un filtro aplicado sobre el valor `9` no elimina ningún registro.

### 3. En `SEG_SOCIAL`, la categoría «No asegurado» corresponde al código 5

`1` Contributivo · `2` Subsidiado · `3` Excepción · `4` Especial · **`5` No asegurado** · `9` Sin información

No existe un código 6. El grupo clínicamente más vulnerable, integrado por las gestantes sin aseguramiento, corresponde al código 5 y no al 3.

### Observaciones adicionales sobre la fuente

- `COD_DPTO` incorpora ceros a la izquierda, con valores del tipo `'05'` o `'15'`. La comparación como texto falla en silencio y devuelve cero registros.
- `COD_DPTO` identifica el departamento de **ocurrencia**, mientras que `CODPTORE` identifica el de **residencia** de la madre. La diferencia asciende a 11.597 frente a 11.327 registros en Boyacá durante 2023.
- El valor `99` opera como centinela de ausencia de información en `NUMCONSUL`, `N_HIJOSV` y `N_EMB`. Interpretado como cantidad, el modelo asume 99 consultas prenatales.
- Las variables `N_HIJOSV` y `N_EMB` incluyen el embarazo actual.
- Los archivos emplean codificación `latin-1` y no UTF-8.

---

## Análisis exploratorio

El análisis exploratorio de este proyecto no cumple una función ilustrativa. Constituye el procedimiento que reveló la definición incorrecta del target. Comprende cuatro figuras, cada una asociada a una pregunta específica.

| Figura | Pregunta que responde |
|---|---|
| `eda_01_distribucion_target.png` | ¿Cuál es el desbalance real y se mantiene estable entre 2023 y 2024? |
| `eda_02_variables_numericas.png` | ¿Las distribuciones de ambas clases se separan o se superponen? |
| `eda_03_variables_categoricas.png` | ¿La tasa de bajo peso varía entre categorías o permanece plana? |
| `eda_04_correlacion.png` | ¿Existen variables redundantes entre sí? |

![Distribución de la variable objetivo](docs/eda_01_distribucion_target.png)

Esta figura originó la revisión de la codificación. Una prevalencia del 44 % en un indicador cuya tasa nacional se aproxima al 9 % resulta imposible, y esa sola observación motivó la consulta del diccionario oficial y la detección de los tres errores descritos. Sin ese paso, el proyecto habría continuado reportando modelos carentes de capacidad de aprendizaje.

Una vez corregida, la figura aporta además un elemento necesario para la validación temporal. La prevalencia se mantiene estable entre los dos años, con 11,0 % en 2023 y 10,5 % en 2024, de modo que el conjunto de prueba no procede de una población distinta.

![Tasa de bajo peso por categoría](docs/eda_03_variables_categoricas.png)

Esta es la figura de mayor valor para la fase de modelado. Las barras representan el conteo por categoría y la línea representa la tasa de bajo peso. El elemento relevante es la línea. Si asciende o desciende de forma consistente entre categorías, la variable discrimina. Si permanece plana, no aporta información. Su lectura anticipó que el poder predictivo del conjunto sería moderado, mucho antes de entrenar el primer modelo.

Las dos figuras restantes del bloque, `eda_02_variables_numericas.png` y `eda_04_correlacion.png`, se encuentran en [`docs/`](docs/). La segunda permitió descartar redundancia entre predictoras, lo que justificó conservar las nueve variables sin aplicar reducción de dimensionalidad.

El análisis exploratorio cumple aquí una función de control de calidad de los datos y no de presentación de resultados. Un procedimiento técnicamente correcto aplicado sobre un target mal definido produce conclusiones carentes de validez.

---

## FeatureSpace y variables cruzadas

[`FeatureSpace`](https://keras.io/api/utils/feature_space/) encapsula en un único objeto la totalidad del preprocesamiento de datos tabulares mixtos y forma parte del grafo del modelo. En consecuencia, las transformaciones se almacenan junto con los pesos, lo que elimina la posibilidad de que el preprocesamiento aplicado en producción difiera del empleado durante el entrenamiento. Esa divergencia constituye una de las causas más frecuentes de degradación silenciosa en sistemas desplegados.

### Eliminación del `LabelEncoder` intermedio

Una versión anterior del pipeline recodificaba las variables con `LabelEncoder` antes de entregarlas al `FeatureSpace`. Esa capa resulta redundante, dado que `integer_categorical` construye su propio vocabulario durante `adapt()`, e introduce además un fallo silencioso. Toda categoría no observada en entrenamiento se asigna a la primera clase del vocabulario sin emitir advertencia alguna.

En este conjunto de datos, cuatro gestantes de régimen Especial (`SEG_SOCIAL = 4`) presentes en 2024 pero ausentes en 2023 quedaban etiquetadas como «Contributivo». Con `num_oov_indices=1` se asignan a un *bucket* explícito y el pipeline las reporta por pantalla.

### Variables cruzadas

Un cruce genera una variable nueva a partir de la combinación de dos existentes. Permite al modelo representar **efectos de interacción** que un término aditivo no puede capturar, como el hecho de que el nivel educativo tenga un peso distinto en zona rural respecto de la cabecera municipal.

| Cruce | Hipótesis clínica |
|---|---|
| `NIV_EDUM × AREA_RES` | Vulnerabilidad socioeconómica compuesta |
| `NUMCONSUL × SEG_SOCIAL` | Acceso efectivo al sistema de salud, no solo nominal |
| `EDAD_MADRE × EST_CIVM` | Riesgo en madres jóvenes sin pareja estable |

El parámetro `crossing_dim` no constituye un hiperparámetro de ajuste libre. Define el tamaño de la tabla hash sobre la que se distribuyen las combinaciones. Cuando su valor queda por debajo del número de pares posibles se producen colisiones, dos combinaciones distintas comparten casilla y la variable resultante degenera en ruido.

| Cruce | Combinaciones posibles | Valor inicial | Valor corregido |
|---|---|---|---|
| `NIV_EDUM × AREA_RES` | 75 | 32 | **96** |
| `NUMCONSUL × SEG_SOCIAL` | 40 | 16 | **48** |
| `EDAD_MADRE × EST_CIVM` | 80 | 16 | **96** |

Los tres cruces estaban dimensionados por debajo del umbral requerido, y el último a menos de una quinta parte. Su corrección forma parte de la mejora de la red de 0,6266 a 0,6450 de AUC. El efecto se limita a la red neuronal, dado que XGBoost y el árbol de decisión no emplean los cruces, y explica parte de la ventaja que ambos modelos mantenían sobre ella.

### Tratamiento de los valores faltantes

Los códigos de ausencia de información se conservan como categoría propia, identificada con el valor `-1`, en lugar de imputarse con la moda. La no observación de un dato puede resultar informativa por sí misma, dado que correlaciona con la calidad de la atención y con el acceso al sistema de salud. La imputación por moda elimina esa señal y fabrica un valor que nunca se registró.

---

## Arquitectura Wide & Deep

El modelo implementa la arquitectura propuesta por [Cheng et al. (2016)](https://arxiv.org/abs/1606.07792), consistente en dos ramas que se suman antes de la función sigmoide.

```
                    ┌──────────────────────────────┐
  variables ──────► │  FeatureSpace                │
  crudas            │  normalización · one-hot ·   │
                    │  discretización · cruces     │
                    └──────────────┬───────────────┘
                                   │  vector codificado
                    ┌──────────────┴───────────────┐
                    │                              │
              ┌─────▼──────┐              ┌────────▼────────┐
              │  WIDE      │              │  DEEP           │
              │  Dense(1)  │              │  Dense(64) ReLU │
              │  lineal    │              │  Dropout(0.10)  │
              │            │              │  Dense(32) ReLU │
              │            │              │  Dropout(0.05)  │
              │            │              │  Dense(1)       │
              └─────┬──────┘              └────────┬────────┘
                    └───────────┬──────────────────┘
                                ▼
                          Add ─► sigmoide ─► P(bajo peso)
```

### Justificación de la arquitectura

La selección responde a un resultado experimental. Con la arquitectura previa, definida como `64 → BatchNorm → Dropout → 32 → 1`, una regresión logística sobre las mismas variables alcanzaba un AUC superior al de la red. Cuando un perceptrón multicapa rinde por debajo de un modelo lineal, la interpretación es que la señal resulta esencialmente aditiva y que la red consume capacidad, y añade varianza, en reaprender con ruido una relación que un término lineal representa de forma exacta.

La arquitectura Wide & Deep responde a esa situación mediante dos componentes complementarios.

- **Rama wide.** Consiste en una capa `Dense(1)` lineal aplicada sobre el vector codificado. Equivale a una regresión logística sobre las variables one-hot y los cruces, y garantiza que el conjunto no rinda por debajo del modelo lineal.
- **Rama deep.** Corresponde al perceptrón multicapa, que en esta configuración solo debe aprender el residuo no lineal en lugar de reconstruir la componente lineal desde cero.

### Retiro de la normalización por lotes

Se eliminó `BatchNormalization` del diseño final. Con lotes de 64 observaciones, una clase positiva del 11 % y un `class_weight` de 8, las estadísticas por lote resultan inestables, dado que numerosos lotes contienen apenas 5 a 7 casos positivos. La capa aporta varianza sin beneficio compensatorio. Por la misma razón el dropout se redujo de 0,20 y 0,10 a 0,10 y 0,05, ya que con señal débil la desactivación del 20 % de las unidades elimina más información de la que regulariza.

### Tratamiento del desbalance sin SMOTE

Ocho de las nueve variables corresponden a códigos de categoría. SMOTE interpola linealmente entre vecinos, de modo que la interpolación entre `NIV_EDUM = 2`, que representa básica primaria, y `NIV_EDUM = 13`, que representa ausencia de educación, produce un valor de 7,5 que al redondear se convierte en «técnica profesional». El procedimiento genera registros que no corresponden a ninguna gestante posible.

El desbalance se compensa mediante `class_weight` proporcional a la razón entre clases, con un valor aproximado de 8, lo que pondera el error sin fabricar observaciones sintéticas.

---

## Metodología de validación

### Partición en tres conjuntos

```
2023 ──┬── 80 %  train  ──► ajuste de pesos
       └── 20 %  val    ──► callbacks + selección del umbral

2024 ───────────────────► test, se utiliza UNA sola vez
```

### Corrección respecto de la versión previa

Una versión anterior empleaba los datos de 2024 como `validation_data` del método `fit()`, con `EarlyStopping(restore_best_weights=True)` monitoreando `val_auc_pr`. Ese procedimiento selecciona los pesos que mejor rinden sobre el conjunto declarado intocable, lo que convierte el test en un conjunto de desarrollo y sesga al alza la totalidad de las métricas reportadas. El mismo problema afectaba al parámetro `eval_set` de XGBoost.

En la versión final los datos de 2024 no intervienen en ninguna decisión, ni en la restauración de pesos, ni en la reducción de la tasa de aprendizaje, ni en el número de árboles, ni en la elección del umbral.

![Historial de entrenamiento](docs/dl_01_historial_entrenamiento.png)

El historial de entrenamiento evidencia la importancia de esa separación. A partir de la quinta época las curvas divergen. El AUC-ROC de entrenamiento continúa ascendiendo hasta 0,83 mientras el de validación desciende de 0,678 a 0,645, comportamiento característico de la memorización del conjunto de entrenamiento.

El callback `EarlyStopping` detiene el proceso y restaura los pesos de la época 8, correspondiente a la menor pérdida de validación, y descarta las quince épocas posteriores. Sin ese mecanismo el modelo desplegado correspondería a la época 23, claramente inferior sobre datos nuevos.

La divergencia observada responde además una pregunta de diseño. La red dispone de capacidad suficiente, ya que un déficit de capacidad produciría el estancamiento simultáneo de ambas curvas. El hecho de que la curva de entrenamiento ascienda mientras la de validación no lo hace indica que el límite reside en la información disponible y no en el tamaño de la arquitectura. Ampliar la red únicamente aceleraría el sobreajuste. Esa lectura orientó el trabajo posterior hacia los datos en lugar de hacia la incorporación de capas adicionales.

### Justificación de la validación temporal frente a k-fold

Un procedimiento `KFold` aleatorio mezclaría registros de 2023 y 2024, con lo que mediría la capacidad de interpolar dentro de un mismo periodo. La validación temporal, que entrena sobre el pasado y evalúa sobre el futuro, reproduce el escenario real de despliegue e incorpora el *drift* natural entre años, originado en cambios de cobertura de aseguramiento, en el registro de variables y en la propia composición de la población gestante.

---

## Métricas empleadas

Con una prevalencia del 10,5 %, la selección de métricas condiciona la validez de las conclusiones.

| Métrica | Justificación |
|---|---|
| **AUC-PR** | Métrica principal del estudio. Bajo desbalance de clases resulta más informativa que AUC-ROC, dado que su línea base corresponde a la prevalencia (0,105) y no a 0,5. Un modelo puede presentar un AUC-ROC aceptable y carecer de utilidad sobre la clase minoritaria. |
| **AUC-ROC** | Se reporta por comparabilidad con la literatura, con la salvedad anterior. |
| **Recall de la clase positiva** | En tamizaje clínico el falso negativo, entendido como la omisión de un caso real, implica un costo superior al de la falsa alarma. |
| **Precisión de la clase positiva** | Determina la carga operativa, expresada como el número de alertas revisadas por cada caso real detectado. |
| **Lift** | Cuantifica cuántas veces más casos concentra el grupo alertado frente a una selección aleatoria. Traduce el desempeño del modelo a términos de gestión. |
| **Balanced Accuracy** | Accuracy corregida por desbalance. La accuracy simple carece de utilidad en este contexto, dado que predecir «normal» de forma sistemática alcanza el 89,5 %. |

### Líneas base triviales

Toda tabla de resultados incorpora como fila el clasificador que asigna la clase «bajo peso» a la totalidad de los registros. Ese clasificador obtiene un recall de 1,000 y una precisión igual a la prevalencia, lo que produce un F1 de 0,1906, valor que sin referencia puede interpretarse como aceptable.

Sin esa comparación resulta imposible determinar si una métrica posee significado. En la primera versión del proyecto los tres modelos obtenían un F1 aproximado de 0,608 frente a un trivial de 0,6089, de modo que eran indistinguibles de la ausencia de modelo, y ningún elemento del reporte lo advertía.

---

## Definición del punto de operación

El modelo produce probabilidades, y su conversión en decisiones requiere un umbral. El criterio de selección de ese umbral determina la viabilidad operativa del sistema.

**Criterio inicial, posteriormente descartado.** Fijar un recall objetivo de 0,80. Con un AUC próximo a 0,63, alcanzar ese recall obliga a marcar el 69 % de los nacimientos para capturar el 79 % de los casos, con un lift de 1,15. El resultado equivale operativamente a no aplicar filtro alguno, dado que ningún servicio de salud puede realizar seguimiento reforzado a siete de cada diez gestantes.

**Criterio adoptado.** Presupuesto de alerta. El procedimiento parte de la capacidad real de seguimiento del programa, estimada en el 15 % de las gestantes, y mide qué fracción de los casos queda comprendida en ese grupo. Corresponde al método con que se diseñan los programas de tamizaje en salud pública.

| Criterio | Alertadas | Capturados | Lift |
|---|---|---|---|
| Recall objetivo 0,80 | 69 % | 79 % | **1,15** |
| **Presupuesto 15 %** | **15 %** | **30,6 %** | **2,03** |

El umbral se calcula sobre la validación interna y se traslada al conjunto de prueba, de modo que el punto de corte tampoco se determina observando los datos de 2024. Los tres modelos reciben el mismo presupuesto, lo que permite compararlos a igualdad de costo operativo.

![Curva de ganancia acumulada y lift](docs/op_01_ganancia_lift.png)

Ambas curvas constituyen la forma adecuada de evaluar un modelo de priorización, dado que no dependen de ningún umbral fijado de antemano.

En el panel izquierdo, la distancia vertical entre la curva y la diagonal expresa la ganancia respecto de una alerta aleatoria. La línea naranja señala el presupuesto adoptado.

El panel derecho fundamenta la elección del 15 %. El lift no es constante. En el 2 % de mayor riesgo supera el valor 6, desciende de forma abrupta y a partir del 20 % se estabiliza por debajo de 2. El 15 % se ubica en el punto donde concluye la caída pronunciada, es decir, donde cada alerta adicional todavía aporta rendimiento. Ese punto constituye una propiedad del modelo y no una preferencia del analista, lo que permite sustentar la cifra ante los responsables del programa.

El notebook incorpora además la tabla por deciles de riesgo y el barrido completo de presupuestos, con valores de 5 %, 10 %, 15 %, 20 %, 30 % y 50 %, previsto para el caso en que la capacidad real de seguimiento resulte diferente.

---

## Resultados

Prueba temporal sobre DANE Boyacá 2024, con 10.374 registros y una prevalencia del 10,54 %.

| Modelo | AUC-ROC | AUC-PR | F1 (BP) | Recall (BP) | Precisión (BP) | Bal. Acc |
|---|---|---|---|---|---|---|
| **Deep Learning (Wide & Deep)** | 0,6450 | **0,2484** | 0,2507 | 0,3120 | **0,2096** | 0,5867 |
| XGBoost | **0,6481** | 0,2480 | **0,2544** | **0,3339** | 0,2054 | **0,5909** |
| Árbol de Decisión | 0,6237 | 0,2262 | 0,2350 | 0,3074 | 0,1903 | 0,5767 |
| *Línea base trivial* | *0,5000* | *0,1054* | *0,1906* | *1,0000* | *0,1054* | *0,5000* |

Un AUC-PR de 0,248 sobre una prevalencia de 0,105 indica que el modelo ordena los casos 2,4 veces mejor que una asignación aleatoria.

![Comparación de los tres modelos](docs/comparacion_01_roc_pr_barras.png)

La curva Precisión-Recall constituye el elemento de lectura principal. La línea roja horizontal marca la prevalencia, situada en 10,5 %, que opera como suelo del gráfico, de modo que un modelo sin capacidad predictiva permanecería adherido a ella. Los tres modelos se separan de ese suelo, si bien la precisión desciende por debajo del 30 % en cuanto el recall supera 0,2. Ese comportamiento sustenta el planteamiento del sistema como herramienta de priorización y no de diagnóstico.

> **Nota sobre reproducibilidad.** XGBoost y el árbol de decisión son deterministas y reproducen exactamente los valores de la tabla. La red neuronal no lo es, dado que su inicialización es aleatoria y su AUC-PR oscila entre 0,242 y 0,248 entre corridas. La figura corresponde a una ejecución posterior a la tabla, motivo por el cual muestra 0,242 para la red. La consecuencia metodológica es que la diferencia entre la red y XGBoost resulta inferior a la variación de la red consigo misma, de modo que no existe evidencia de superioridad de un modelo sobre el otro con estos datos. Fijar la semilla ocultaría esa variabilidad en lugar de resolverla.

### Evolución del desempeño

| Etapa | AUC-ROC (red) | Modificación introducida |
|---|---|---|
| Versión inicial | 0,5597 | Sin correcciones |
| Target y diccionario DANE corregidos | 0,6266 | Prevalencia de 44 % a 11 %, con `NIV_EDUM` y `SEG_SOCIAL` correctamente codificadas |
| Wide & Deep y `crossing_dim` corregido | **0,6450** | Rama lineal explícita y cruces sin colisiones |

La red pasó de ser indistinguible del azar a igualar el desempeño de XGBoost. El resultado relevante reside en la distribución del aporte. Las tres correcciones aplicadas sobre el target, la codificación y `crossing_dim` aportaron 0,085 de AUC, mientras que ningún ajuste de arquitectura ni de hiperparámetros produjo un efecto comparable. El trabajo determinante correspondió al tratamiento de los datos y no al modelado.

La convergencia de los tres modelos a un rendimiento casi idéntico ya no constituye un síntoma de error, como sí ocurría en la versión inicial. En la versión final indica que el conjunto de variables está agotado. Tres familias de modelos con sesgos inductivos distintos alcanzan el mismo techo porque el techo reside en los datos. Los Anexos A y B confirman esa conclusión por dos vías independientes.

### Importancia de las variables

![Importancia de variables en XGBoost](docs/ml_02_importancia_xgboost.png)

Se reportan las dos medidas que proporciona XGBoost, dado que responden preguntas distintas y en este caso arrojan resultados contrapuestos. La medida *weight* contabiliza cuántas veces se utiliza una variable para dividir un nodo, mientras que *gain* cuantifica la reducción de pérdida atribuible a cada una de esas divisiones.

La variable `MUL_PARTO` ocupa el último lugar por frecuencia, con 69 usos, y el primero por ganancia, con 111,8 frente a 19,8 de la siguiente. El embarazo múltiple aparece en una fracción reducida de los registros, de modo que el árbol rara vez recurre a esa variable, pero cuando lo hace resuelve el caso casi por completo. Se trata de la variable con mayor efecto individual del conjunto, y un ordenamiento por frecuencia la habría situado en el último lugar.

La lectura inversa resulta igualmente relevante. Las variables `NUMCONSUL` y `NIV_EDUM` encabezan el ordenamiento por frecuencia porque admiten numerosos valores posibles y permiten cortes finos en cualquier rama, no porque cada corte aporte una reducción significativa de la pérdida. Presentar únicamente el panel izquierdo, que corresponde a la salida por defecto de `plot_importance()`, conduciría a la conclusión opuesta a la correcta.

Aun con la medida adecuada, se trata de importancia asociativa dentro del modelo y no de efecto causal. Ninguno de estos resultados autoriza a afirmar que la modificación de una de estas variables reduciría el riesgo.

### Punto de operación con presupuesto del 15 %

| Modelo | Alertadas | Casos detectados | Recall | Lift |
|---|---|---|---|---|
| Deep Learning | 1.562 | 334 | 30,6 % | **2,03** |
| XGBoost | 1.556 | 334 | 30,6 % | **2,04** |
| Árbol de Decisión | 1.766 | 336 | 30,7 % | 1,81 |

---

## Anexos

### Anexo A. Contribución de la edad gestacional

| Escenario | AUC-ROC | AUC-PR |
|---|---|---|
| 9 variables prenatales | 0,6481 | 0,2480 |
| 9 variables más `T_GES` | **0,8567** | **0,4997** |
| Diferencia | **+0,2086** | **+0,2517** |

La variable `T_GES` se excluye deliberadamente del modelo principal. Corresponde a la edad gestacional al momento del parto, de modo que codifica prematuridad, causa de la mayor parte de los casos de bajo peso. Su inclusión transforma la pregunta original, *«¿esta gestación terminará en un neonato de bajo peso?»*, en una pregunta distinta, *«dado que el nacimiento ocurrió en la semana 32, ¿el peso es bajo?»*, que carece de utilidad operativa. En el momento en que la alerta temprana resultaría útil, entre las semanas 20 y 28, la semana del parto constituye precisamente el dato desconocido.

No se trata de fuga de información en sentido estricto, dado que el dato existe antes de pesar al recién nacido, pero desvirtúa el planteamiento del estudio. Por ese motivo se reporta de forma separada, bajo la denominación de escenario con edad gestacional conocida.

### Anexo B. Efecto del tamaño de la muestra

El modelo emplea 11.576 registros de Boyacá y descarta 508.981 correspondientes al resto de Colombia. La pertinencia de esa decisión se evaluó de forma empírica.

| Entrenamiento | n | AUC sobre Boyacá 2024 |
|---|---|---|
| Solo Boyacá 2023 | 11.576 | 0,6543 |
| Toda Colombia 2023 | 508.981 | 0,6557 |
| Colombia con indicador de Boyacá | 508.981 | 0,6557 |

Un volumen 44 veces mayor de datos aporta 0,0014 de AUC. La curva de aprendizaje se estabiliza muy por debajo del tamaño disponible, dado que con 5.000 registros ya se alcanza un AUC de 0,6444 y a partir de 50.000 el valor no aumenta.

![Curva de aprendizaje y prevalencia por departamento](docs/anexo_b_curva_aprendizaje.png)

El panel izquierdo emplea escala logarítmica, apropiada para el análisis de rendimientos decrecientes. La línea punteada vertical señala el tamaño de la muestra de Boyacá, y la curva alcanza la meseta antes de ese punto. La respuesta a la pregunta sobre el efecto de disponer de más datos, obtenida por medición y no por supuesto, es que no se producirían cambios apreciables.

El panel derecho aborda la objeción subsiguiente, relativa a la posibilidad de que Boyacá constituyera un departamento atípico y que por ese motivo los datos nacionales no aportaran mejora. La distribución muestra que el departamento se ubica en la zona central, por encima de la media nacional.

Dos observaciones complementarias se derivan del análisis.

- Boyacá no constituye un departamento atípico. Su prevalencia, del 11,01 %, coincide con la media nacional, situada también en 11,01 %. El rango observado abarca desde 5,49 % en Arauca hasta 16,52 % en Bogotá. El entrenamiento con datos nacionales no aportaría casos de naturaleza distinta.
- La incorporación de términos de interacción deteriora el desempeño con volúmenes reducidos de datos y apenas iguala el resultado con 500.000 registros, lo que confirma el carácter aditivo de la señal.

**Conclusión.** El límite del modelo no reside en el tamaño de la muestra sino en el conjunto de variables que recoge el certificado de nacido vivo. La restricción a Boyacá constituye una decisión de alcance defendible y no una limitación de rendimiento.

---

## Limitaciones

- **Poder predictivo moderado por naturaleza del conjunto.** Las variables sociodemográficas del certificado de nacido vivo explican una porción limitada del riesgo. Un AUC próximo a 0,65 constituye el techo realista con estos datos, verificado por dos vías independientes en los Anexos A y B.
- **Alcance geográfico.** El modelo se entrenó y evaluó únicamente sobre Boyacá, sin verificación de su transferencia a otros departamentos.
- **Origen administrativo de los datos.** Los registros proceden de certificados de nacido vivo y no de historias clínicas, por lo que no incorporan comorbilidades maternas, tabaquismo, índice de masa corporal pregestacional ni antecedentes obstétricos detallados, todos ellos predictores reconocidos de bajo peso.
- **Ausencia de calibración de probabilidades.** El modelo ordena adecuadamente el riesgo relativo, pero las probabilidades absolutas no se contrastaron con la frecuencia observada.
- **Carácter de herramienta de apoyo.** El diagnóstico corresponde al profesional de salud.

---

## Ejecución

### Google Colab (opción recomendada)

1. Cargar el archivo `prediccion_bajo_peso_al_nacer_boyaca.ipynb`.
2. Ubicar los archivos CSV en Google Drive según el procedimiento descrito en [`data/README.md`](data/README.md).
3. Seleccionar *Entorno de ejecución → Ejecutar todo*.

La celda de carga monta Drive de forma automática y verifica que los archivos superen los 400.000 registros, comprobación destinada a detectar cargas truncadas.

### Ejecución local

```bash
pip install -r requirements.txt
jupyter notebook
```

Requiere **Python 3.10 a 3.12**, dado que TensorFlow no ofrece soporte para la versión 3.13 ni posteriores.

---

## Estructura del repositorio

```
.
├── prediccion_bajo_peso_al_nacer_boyaca.ipynb   # notebook principal
├── data/README.md                               # obtención de los microdatos
├── docs/                                        # las 13 figuras, PNG a 150 dpi
├── requirements.txt
└── .gitignore
```

Los archivos CSV del DANE, con un peso aproximado de 150 MB, no se versionan. El archivo `data/README.md` documenta el procedimiento de descarga. Las figuras sí se versionan, dado que constituyen el resultado del trabajo y deben poder consultarse sin ejecutar el notebook.

### Índice de figuras

| Archivo | Contenido |
|---|---|
| `eda_01_distribucion_target.png` | Desbalance de clases en 2023 y 2024 |
| `eda_02_variables_numericas.png` | Histogramas y diagramas de caja de las variables numéricas por clase |
| `eda_03_variables_categoricas.png` | Conteo y tasa de bajo peso por categoría |
| `eda_04_correlacion.png` | Matriz de correlación entre predictoras |
| `dl_01_historial_entrenamiento.png` | Pérdida, AUC-ROC y AUC-PR por época |
| `dl_02_confusion_probs.png` | Matriz de confusión y distribución de probabilidades |
| `dl_03_curvas_roc_pr.png` | Curvas ROC y PR de la red neuronal |
| `ml_01_matrices_confusion.png` | Matrices de confusión de XGBoost y del árbol de decisión |
| `ml_02_importancia_xgboost.png` | Importancia de variables por frecuencia y por ganancia |
| `ml_03_curvas_roc_pr.png` | Curvas ROC y PR de los modelos de comparación |
| `comparacion_01_roc_pr_barras.png` | Comparación integral de los tres modelos |
| `op_01_ganancia_lift.png` | Ganancia acumulada y lift |
| `anexo_b_curva_aprendizaje.png` | Curva de aprendizaje y prevalencia por departamento |

---

## Stack tecnológico

`TensorFlow 2.20` · `Keras 3.13` con `FeatureSpace` y API funcional · `XGBoost 3.2` · `scikit-learn` · `pandas` · `matplotlib` · `seaborn`

## Fuentes

- DANE. Estadísticas Vitales (EEVV), catálogo 878: <https://microdatos.dane.gov.co/index.php/catalog/878>
- Keras. Documentación de `FeatureSpace`: <https://keras.io/api/utils/feature_space/>
- OMS. *Low birth weight policy brief*: <https://www.who.int/publications/i/item/WHO-NMH-NHD-14.5>
