# Predicción temprana del abandono escolar con regresión logística y random forest

**Documento teórico y metodológico · Proyecto 1 del portafolio de ciencia de datos**

Autor: Adair Chávez Servín, Universidad Michoacana de San Nicolás de Hidalgo&#32;

Diciembre de 2026

## Resumen

Este proyecto construye un modelo estadístico que identifica, al terminar el primer semestre, a los estudiantes con mayor riesgo de abandonar sus estudios superiores. Se utilizó el conjunto de datos público *Predict Students' Dropout and Academic Success* (UCI Machine Learning Repository), se compararon una regresión logística y un random forest con validación cruzada y se evaluó el modelo elegido sobre un conjunto de prueba independiente. La regresión logística obtuvo un AUC de 0.952, un recall de 0.898 y una precisión de 0.820. La variable más influyente fue el número de unidades curriculares aprobadas en el primer semestre. El análisis sugiere que el avance académico temprano es una señal fuerte y aprovechable para intervenir a tiempo.

## 1. El porqué: problema y contexto

El abandono escolar en la educación superior tiene costos para tres actores. El estudiante pierde tiempo, dinero y oportunidades de desarrollo. La institución pierde recursos invertidos y ve afectados sus indicadores de eficiencia terminal. La sociedad pierde capital humano formado.

Un aspecto central del problema es el tiempo. Cuando una institución confirma que un alumno abandonó, ya no puede ayudarlo. En cambio, si logra identificar señales de riesgo durante los primeros meses, puede ofrecer tutorías, apoyo económico, orientación o seguimiento personalizado. Por eso el problema se plantea como una tarea de **alerta temprana**: predecir el desenlace con la información disponible al cierre del primer semestre.

Este enfoque pertenece al campo de la analítica del aprendizaje (*learning analytics*) y de la minería de datos educativa, que aplican técnicas estadísticas y de aprendizaje automático a datos de estudiantes para apoyar decisiones institucionales.

## 2. El para qué: objetivo e impacto

### 2.1 Objetivo general

Desarrollar y evaluar un modelo de clasificación binaria que estime la probabilidad de que un estudiante abandone sus estudios, usando únicamente información disponible hasta el final del primer semestre.

### 2.2 Objetivos específicos

1. Describir la composición del conjunto de datos y el desenlace de los estudiantes.
2. Comparar un modelo lineal interpretable (regresión logística) con un modelo no lineal de conjunto (random forest).
3. Evaluar el desempeño con métricas apropiadas para un problema de detección de riesgo.
4. Identificar las variables que más contribuyen a la predicción.
5. Documentar las limitaciones del análisis y las condiciones para usarlo con responsabilidad.

### 2.3 Impacto esperado

Un modelo de este tipo permitiría a una institución priorizar recursos limitados de acompañamiento. En lugar de atender a todos los alumnos por igual, podría concentrar tutorías y apoyos en quienes presentan mayor probabilidad de abandono. El proyecto es también una demostración de un flujo completo de ciencia de datos: obtención de datos, preparación, modelado, validación, interpretación y comunicación.

## 3. El cómo: fundamento teórico y metodología

### 3.1 Datos

Se usó el conjunto *Predict Students' Dropout and Academic Success*, publicado en el repositorio de UCI bajo licencia CC BY 4.0 (id 697). Contiene 4,424 estudiantes de distintas licenciaturas de una institución de educación superior de Portugal y registra datos demográficos, socioeconómicos, de ingreso y de desempeño académico en los dos primeros semestres. La variable objetivo (*Target*) tiene tres categorías: *Graduate* (2,209), *Dropout* (1,421) y *Enrolled* (794).

La Figura 1 (`resultados/distribucion.png`) muestra esta distribución.

### 3.2 Definición del problema de clasificación

Se definió una variable binaria Y, donde Y = 1 si el estudiante abandonó y Y = 0 si se graduó. Se excluyeron los estudiantes que seguían inscritos (*Enrolled*), porque su desenlace final todavía no se conoce y asignarles cualquier etiqueta introduciría un sesgo. Quedaron 3,630 observaciones.

Para que el modelo funcione como alerta temprana, **se eliminaron todas las variables del segundo semestre**. Conservarlas habría permitido al modelo usar información posterior al momento en que se quiere decidir, un error conocido como fuga de información (*data leakage*) que infla artificialmente el desempeño.

### 3.3 Modelos

**Regresión logística.** Modela la probabilidad de abandono como una función de las variables explicativas x1, …, xk:

P(Y = 1 | x) = 1 / (1 + e^−(β0 + β1·x1 + … + βk·xk))

Equivalentemente, el logaritmo de los momios (*log-odds*) es una función lineal de las variables: ln\[ p / (1 − p) \] = β0 + β1·x1 + … + βk·xk. Los coeficientes se estiman por máxima verosimilitud. Su principal ventaja es la interpretabilidad: exp(βj) es el cambio multiplicativo en los momios de abandono por cada unidad adicional de xj, manteniendo constantes las demás variables (Hosmer y Lemeshow, 2013).

**Random forest.** Es un conjunto de árboles de decisión entrenados sobre muestras bootstrap de los datos y con selección aleatoria de variables en cada división. La predicción final promedia los votos de los árboles. Reduce la varianza de un árbol individual y captura relaciones no lineales e interacciones sin especificarlas de antemano (Breiman, 2001), a costa de ser más difícil de interpretar.

En ambos modelos se usó `class_weight="balanced"`, que pondera las clases de forma inversamente proporcional a su frecuencia para que el modelo no ignore a la clase minoritaria (los abandonos).

### 3.4 Preparación de variables

- Las variables numéricas se estandarizaron (media 0 y desviación estándar 1), lo cual es importante para la regresión logística.
- Las variables que son códigos de categoría (estado civil, modo de aplicación, curso, nivel educativo y ocupación de los padres, entre otras) se transformaron con codificación *one-hot*. Las categorías con menos de 10 observaciones se agruparon y las categorías no vistas en el entrenamiento se ignoran al predecir.
- Todo el preprocesamiento está dentro de un `Pipeline` de scikit-learn, de modo que se ajusta solo con los datos de entrenamiento en cada partición y no se filtra información del conjunto de prueba (Pedregosa et al., 2011).

### 3.5 Esquema de validación

Los datos se dividieron de forma estratificada en 80% para entrenamiento (2,904 estudiantes) y 20% para prueba (726), con semilla aleatoria 42 para que los resultados sean reproducibles. Estratificar mantiene la misma proporción de abandonos en ambos conjuntos.

Sobre el conjunto de entrenamiento se aplicó **validación cruzada estratificada de 5 pliegues**: los datos se dividen en 5 partes, el modelo se entrena con 4 y se evalúa con la restante, y se repite 5 veces. El promedio de las métricas estima el desempeño esperado en datos nuevos. El modelo final se **eligió con base en la validación cruzada** y no en el conjunto de prueba, que se reservó para una evaluación final imparcial.

### 3.6 Métricas de evaluación

Se definen a partir de la matriz de confusión, donde VP son los abandonos detectados, FP las falsas alarmas, FN los abandonos no detectados y VN los graduados correctamente clasificados:

- **Precisión** = VP / (VP + FP). De los alumnos marcados en riesgo, qué proporción realmente abandonó.
- **Recall** (sensibilidad) = VP / (VP + FN). De los alumnos que abandonaron, qué proporción fue detectada.
- **F1** = 2 · precisión · recall / (precisión + recall). Media armónica de ambas.
- **AUC-ROC.** Área bajo la curva que relaciona la tasa de verdaderos positivos con la de falsos positivos al variar el umbral de decisión. Vale 0.5 para un clasificador aleatorio y 1 para uno perfecto. Es independiente del umbral.

En un sistema de alerta temprana se da especial atención al recall, porque no detectar a un estudiante en riesgo suele ser más costoso que ofrecer apoyo a alguien que no lo necesitaba.

### 3.7 Importancia de variables

Se calculó la **importancia por permutación** sobre el conjunto de prueba: se mezcla aleatoriamente una variable, se mide cuánto cae el AUC y se repite 10 veces. Una caída grande indica que el modelo depende de esa variable. Es un método válido para cualquier modelo, aunque puede subestimar variables correlacionadas entre sí, ya que otras pueden compensar su ausencia.

### 3.8 Procedimiento paso a paso

1. Descargar y leer los datos (`data/data.csv`).
2. Realizar el análisis exploratorio de la variable objetivo.
3. Excluir a los estudiantes inscritos y eliminar las variables del segundo semestre.
4. Dividir en entrenamiento y prueba de forma estratificada.
5. Construir los *pipelines* de preprocesamiento y modelo.
6. Evaluar con validación cruzada de 5 pliegues y elegir el modelo.
7. Medir el desempeño final en el conjunto de prueba.
8. Calcular la importancia por permutación e interpretar.
9. Guardar métricas y gráficas en `resultados/`.

## 4. Resultados

### 4.1 Comparación de modelos

| Modelo | AUC (validación cruzada) | AUC (prueba) | Precisión | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Regresión logística | 0.932 | 0.952 | 0.820 | 0.898 | 0.857 |
| Random forest | 0.928 | 0.946 | 0.828 | 0.866 | 0.847 |

Se eligió la regresión logística por tener el mayor AUC en validación cruzada. La diferencia con el random forest es pequeña (0.004), por lo que no puede afirmarse que uno sea claramente superior. Sin embargo, el modelo logístico es más sencillo e interpretable, lo cual favorece su adopción en un contexto institucional.

### 4.2 Matriz de confusión del modelo elegido

Sobre 726 estudiantes de prueba (Figura 2, `resultados/confusion.png`):

|  | Predicho: graduado | Predicho: abandono |
| --- | --- | --- |
| **Real: graduado** | 386 (VN) | 56 (FP) |
| **Real: abandono** | 29 (FN) | 255 (VP) |

El modelo clasificó correctamente 641 de 726 casos (88.3%). Como referencia, un clasificador que predijera siempre "graduado" acertaría el 60.9%. Detectó 255 de 284 abandonos (recall de 89.8%) y generó 56 falsas alarmas.

### 4.3 Variables más influyentes

La Figura 3 (`resultados/importancia.png`) muestra que las **unidades curriculares aprobadas en el primer semestre** dominan ampliamente: al mezclarla, el AUC cae aproximadamente 0.32. Le siguen, con una influencia mucho menor, las unidades inscritas en el primer semestre, el estar al corriente con el pago de la colegiatura, el curso y las unidades reconocidas (*credited*).

## 5. Interpretación y conclusiones

1. **El avance académico temprano es la señal más fuerte.** Quien aprueba pocas materias durante el primer semestre tiene una probabilidad mucho mayor de abandonar.
2. **Un modelo simple es suficiente.** La regresión logística igualó al random forest, lo que sugiere que la relación entre las variables y el riesgo es en buena medida lineal en la escala de los log-odds.
3. **El modelo es útil como herramienta de priorización.** Con un recall cercano a 0.90 identifica a la gran mayoría de quienes abandonan, y con una precisión de 0.82 la mayoría de las alertas son pertinentes.
4. **Una posible intervención** consiste en revisar, al cierre del primer semestre, a los estudiantes con pocas materias aprobadas respecto de las inscritas y ofrecerles acompañamiento antes del segundo semestre.

## 6. Limitaciones

- **Generalización.** Los datos provienen de una institución en Portugal. Los resultados no pueden trasladarse a México sin validar el modelo con datos locales.
- **Correlación y causalidad.** Que una variable ayude a predecir el abandono no implica que lo cause. Aprobar pocas materias puede ser síntoma de dificultades económicas, laborales o personales y no la causa.
- **Momento de registro de las variables.** Variables como el pago de la colegiatura deben verificarse para confirmar que realmente estén disponibles al terminar el primer semestre. De lo contrario habría fuga de información.
- **Estudiantes inscritos.** Al excluirlos, el modelo no refleja a quienes aún no tienen un desenlace, y el desempeño en una población real podría variar.
- **Umbral de decisión.** Se usó el umbral por defecto de 0.5. Una institución podría ajustarlo según el costo de una falsa alarma frente al de un abandono no detectado.
- **Equidad.** El conjunto incluye variables como el género o la ocupación de los padres. Antes de usar un modelo así habría que auditar si afecta de manera desigual a ciertos grupos, y las decisiones deben apoyar al estudiante y no sancionarlo.

## 7. Trabajo futuro

- Validar el modelo con datos de instituciones mexicanas.
- Probar otros modelos (gradient boosting, regresión regularizada) y calibrar las probabilidades.
- Optimizar el umbral de decisión con base en costos.
- Analizar con técnicas de interpretabilidad adicionales, como los valores SHAP.
- Evaluar la equidad del modelo entre subgrupos.

## Referencias

- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Hosmer, D. W., Lemeshow, S. y Sturdivant, R. X. (2013). *Applied Logistic Regression* (3.ª ed.). Wiley.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Realinho, V., Machado, J., Baptista, L. y Martins, M. V. (2022). Predicting student dropout and academic success. *Data*, 7(11), 146.
- UCI Machine Learning Repository. *Predict Students' Dropout and Academic Success* \[conjunto de datos\]. Licencia CC BY 4.0.
