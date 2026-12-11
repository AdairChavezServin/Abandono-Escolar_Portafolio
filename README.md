# Predicción temprana del abandono escolar

Modelo de clasificación que identifica, al terminar el primer semestre, a los estudiantes con mayor riesgo de abandonar sus estudios superiores. Compara una regresión logística con un random forest y los evalúa con validación cruzada y un conjunto de prueba independiente.

> Proyecto 1 de 3 de mi portafolio de cálculo actuarial.

## Resumen ejecutivo

- **Problema:** detectar a tiempo a los alumnos en riesgo para poder ofrecerles apoyo antes de que abandonen.
- **Datos:** 4,424 estudiantes de una institución de educación superior de Portugal (UCI Machine Learning Repository). Tras excluir a los que siguen inscritos quedan 3,630 observaciones.
- **Enfoque:** clasificación binaria (abandono vs. graduación) usando únicamente información hasta el primer semestre, para evitar fuga de información.
- **Resultado principal:** la regresión logística alcanzó un AUC de 0.952, recall de 0.898 y precisión de 0.820 en el conjunto de prueba.
- **Hallazgo:** las unidades curriculares aprobadas en el primer semestre son, por mucho, la variable más influyente.

| Modelo | AUC (val. cruzada) | AUC (prueba) | Precisión | Recall | F1 |
|---|---|---|---|---|---|
| Regresión logística | 0.932 | 0.952 | 0.820 | 0.898 | 0.857 |
| Random forest | 0.928 | 0.946 | 0.828 | 0.866 | 0.847 |

## Documento teórico

La justificación (porqué y para qué), el marco teórico y la metodología están en [`docs/documento_teorico.pdf`](docs/documento_teorico.pdf).

## Estructura del repositorio

```
abandono-escolar/
├── README.md
├── requirements.txt
├── data/
│   └── data.csv              # se descarga automáticamente (ver abajo)
├── docs/
│   └── documento_teorico.pdf
├── resultados/               # se genera al ejecutar
│   ├── distribucion.png
│   ├── confusion.png
│   ├── roc.png
│   ├── importancia.png
│   └── metricas.csv
└── src/
    └── abandono.py
```

## Requisitos

- Python 3.10 o superior (probado con Python 3.14 en Windows).
- Conexión a internet la primera vez, para descargar los datos.
- Librerías (versiones con las que se probó):

| Librería | Versión |
|---|---|
| pandas | 3.1.2 |
| numpy | 2.5.5 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |

## Cómo ejecutarlo

1. **Clona el repositorio** y entra a la carpeta:

   ```
   git clone https://github.com/[tu-usuario]/abandono-escolar.git
   cd abandono-escolar
   ```

2. **(Opcional) Crea un entorno virtual**:

   ```
   py -m venv .venv
   .venv\Scripts\activate
   ```

   En macOS o Linux: `python3 -m venv .venv` y `source .venv/bin/activate`.

3. **Instala las dependencias**:

   ```
   py -m pip install -r requirements.txt
   ```

   En macOS o Linux: `python3 -m pip install -r requirements.txt`.

4. **Ejecuta el script desde la raíz del proyecto**:

   ```
   py src/abandono.py
   ```

   En macOS o Linux: `python3 src/abandono.py`.

5. **Revisa los resultados.** En la terminal se imprime la tabla de métricas y el modelo elegido. Las gráficas y `metricas.csv` quedan en `resultados/`.

La ejecución tarda aproximadamente un minuto. Las rutas son relativas, así que el proyecto funciona desde cualquier carpeta. La semilla aleatoria está fija en 42, por lo que los resultados son reproducibles.

## Datos

- **Fuente:** [Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success), UCI Machine Learning Repository. Licencia CC BY 4.0.
- **Descarga:** el script baja y descomprime `data.csv` en `data/` la primera vez. Si falla, descarga el archivo desde el enlace anterior y colócalo en `data/data.csv` (el separador es punto y coma).
- **Tamaño:** menos de 1 MB, muy por debajo del límite de GitHub.
- **Cita:** Realinho, V., Machado, J., Baptista, L. y Martins, M. V. (2022). Predicting student dropout and academic success. *Data*, 7(11), 146.

## Metodología resumida

1. Se excluyen los estudiantes inscritos (sin desenlace conocido) y las variables del segundo semestre.
2. División estratificada: 80% entrenamiento y 20% prueba.
3. Preprocesamiento en un `Pipeline`: estandarización de variables numéricas y codificación one-hot de las categóricas.
4. Validación cruzada de 5 pliegues para elegir el modelo.
5. Evaluación final en el conjunto de prueba (AUC, precisión, recall, F1, matriz de confusión).
6. Importancia de variables por permutación.

## Limitaciones

- Los datos son de Portugal; no se pueden generalizar a México sin validarlos con datos locales.
- Las variables predicen, pero no demuestran causalidad.
- Se usó el umbral de decisión por defecto (0.5).
- Conviene auditar la equidad del modelo antes de cualquier uso real.

## Autor
Adair Chávez Servín, Universidad Michoacana de San Nicolás de Hidalgo.
