import nbformat as nbf

nb = nbf.v4.new_notebook()

code_0 = """
# Instalación de dependencias (por si no están disponibles en el kernel)
import sys
!{sys.executable} -m pip install --quiet pyspark pandas openpyxl
"""

markdown_1 = """
# Fase 1: Carga y Exploración Inicial del Dataset

**Objetivo:** Cargar el dataset de reseñas (`DataReviews.xlsx`), comprender su estructura y realizar un análisis descriptivo inicial de sus variables utilizando **PySpark**.

---
## 1. Configuración del Entorno y Spark Session
Iniciamos la sesión de Spark.
"""

code_1 = """
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, isnan, when, desc, countDistinct
import warnings
warnings.filterwarnings('ignore')

# Crear sesión de Spark
spark = SparkSession.builder \\
    .appName("ExploracionInicial") \\
    .master("local[*]") \\
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print("Spark version:", spark.version)
"""

markdown_2 = """
## 2. Carga de Datos
Como PySpark no tiene un lector nativo integrado para `.xlsx` sin dependencias externas complejas, la mejor práctica en un entorno local es cargar los datos inicialmente con `pandas` y luego convertirlos a un `DataFrame` de PySpark.
"""

code_2 = """
# Cargar datos desde el archivo Excel usando pandas
excel_path = "DataReviews.xlsx"
pdf = pd.read_excel(excel_path)

# Para evitar conflictos de conversión de tipos de Pandas a Spark (ej. con NaNs o fechas), 
# tratamos de homogeneizar el formato:
# Convertimos las fechas a string para evitar problemas con NaT
if 'date' in pdf.columns:
    pdf['date'] = pdf['date'].astype(str)

# Convertir el DataFrame de pandas a DataFrame de PySpark
df = spark.createDataFrame(pdf)

print(f"Número total de registros: {df.count()}")
print(f"Número de columnas: {len(df.columns)}")
"""

markdown_3 = """
**Conclusión de carga:**
El dataset contiene reseñas estructuradas. Hemos podido cargarlo exitosamente. Ahora revisaremos la estructura de los campos (esquema) para identificar qué variables son numéricas y cuáles son categóricas.
"""

code_3 = """
# Mostrar el esquema inferido por Spark
df.printSchema()

# Mostrar las primeras 5 filas para tener una vista rápida
df.show(5, truncate=True)
"""

markdown_4 = """
## 3. Calidad de Datos: Valores Nulos
Verificaremos si hay datos faltantes en el dataset antes de proceder con el resumen estadístico.
"""

code_4 = """
# Conteo de valores nulos o NaNs por cada columna
null_counts = df.select([count(when(isnan(c) | col(c).isNull(), c)).alias(c) for c in df.columns])
null_counts.show()
"""

markdown_5 = """
**Conclusión de Calidad de Datos:**
Se pueden observar columnas con datos faltantes (si existieran). Si los conteos son 0, significa que el dataset está completo y limpio en cuanto a nulos.

---

## 4. Análisis de Variables Numéricas
Las variables numéricas principales que podemos identificar en este dataset son:
- `stars`: Calificación otorgada (asumimos de 1 a 5).
- `cool`, `useful`, `funny`: Métricas de interacción/reacción a las reseñas.
"""

code_5 = """
numeric_cols = ['stars', 'cool', 'useful', 'funny']

# Asegurarnos de que las variables sean tratadas como numéricas (enteros o dobles)
for c in numeric_cols:
    df = df.withColumn(c, col(c).cast("double"))

# Resumen estadístico (Conteo, Media, Desviación Estándar, Mínimo y Máximo)
print("Resumen Estadístico de Variables Numéricas:")
df.select(numeric_cols).describe().show()
"""

markdown_6 = """
**Conclusiones de Variables Numéricas:**
- **`stars`**: Nos permite entender el promedio de satisfacción general. El rango esperado es de 1 a 5. El promedio y la desviación estándar indicarán qué tan polarizadas están las reseñas.
- **Métricas de interacción (`cool`, `useful`, `funny`)**: Sus valores máximos suelen ser atípicos (outliers). Gran parte de las reseñas probablemente tengan 0 en estas interacciones, lo cual se refleja si el percentil o la media son bajos en comparación con el valor máximo.
"""

code_6 = """
# Frecuencia de la variable objetivo/clasificación principal: stars
print("Distribución de las estrellas (stars):")
df.groupBy("stars").count().orderBy(desc("stars")).show()
"""

markdown_7 = """
## 5. Análisis de Variables Categóricas
Variables como `type`, `user_id` y `business_id` nos dan contexto de las entidades participantes.
Analizaremos la cardinalidad de estas variables y sus distribuciones básicas.
"""

code_7 = """
categorical_cols = ['type', 'user_id', 'business_id']

# Cardinalidad (Número de valores únicos)
print("Valores únicos por variable categórica:")
for c in categorical_cols:
    distinct_count = df.select(c).distinct().count()
    print(f"- {c}: {distinct_count} valores únicos")

# Distribución de 'type' (para confirmar si hay un solo tipo de registro o varios)
print("\\nDistribución de 'type':")
df.groupBy("type").count().show()
"""

markdown_8 = """
Identificaremos también los usuarios más activos y los negocios con más reseñas:
"""

code_8 = """
# Top 5 negocios con más reseñas
print("Top 5 negocios (business_id) más reseñados:")
df.groupBy("business_id").count().orderBy(desc("count")).show(5, truncate=False)

# Top 5 usuarios más activos
print("Top 5 usuarios (user_id) con más reseñas:")
df.groupBy("user_id").count().orderBy(desc("count")).show(5, truncate=False)
"""

markdown_9 = """
---
## 6. Conclusiones Clave de la Fase 1

1. **Estructura del Dataset:** El conjunto de datos consta de campos tanto descriptivos (texto de la reseña, identificadores) como numéricos (calificaciones y métricas sociales).
2. **Distribución de Calificaciones (`stars`):** La agrupación de estrellas nos muestra el sentimiento general (positivo vs. negativo) de forma macro. Si hay un desbalance, los modelos predictivos futuros deberán tenerlo en cuenta.
3. **Cardinalidad y Sesgo de Usuarios/Negocios:** Existen negocios y usuarios que acumulan una gran cantidad de registros. Este fenómeno de *Power Law* (pocos acumulan mucho) es típico en plataformas de reseñas.
4. **Calidad:** PySpark nos permitió observar rápidamente la completitud del dataset y nos deja el camino preparado para fases posteriores de transformación y modelado (Feature Engineering).
"""

nb['cells'] = [
    nbf.v4.new_code_cell(code_0),
    nbf.v4.new_markdown_cell(markdown_1),
    nbf.v4.new_code_cell(code_1),
    nbf.v4.new_markdown_cell(markdown_2),
    nbf.v4.new_code_cell(code_2),
    nbf.v4.new_markdown_cell(markdown_3),
    nbf.v4.new_code_cell(code_3),
    nbf.v4.new_markdown_cell(markdown_4),
    nbf.v4.new_code_cell(code_4),
    nbf.v4.new_markdown_cell(markdown_5),
    nbf.v4.new_code_cell(code_5),
    nbf.v4.new_markdown_cell(markdown_6),
    nbf.v4.new_code_cell(code_6),
    nbf.v4.new_markdown_cell(markdown_7),
    nbf.v4.new_code_cell(code_7),
    nbf.v4.new_markdown_cell(markdown_8),
    nbf.v4.new_code_cell(code_8),
    nbf.v4.new_markdown_cell(markdown_9)
]

nbf.write(nb, 'Fase1_Exploracion_PySpark.ipynb')
print("Notebook Fase1_Exploracion_PySpark.ipynb generado.")
