# NewsMatch LSH

Mini-proyecto de Algoritmos para Datos Masivos — Universidad de Antioquia, Facultad de Ingeniería. Opción B: búsqueda aproximada de vecinos con MinHash y LSH.

## Objetivo

Detectar parejas de noticias con similitud textual sin calcular Jaccard exacto entre todas las parejas. El programa es una aplicación local de Streamlit con un laboratorio didáctico, búsqueda masiva y experimentos frente a fuerza bruta. No verifica la veracidad de las noticias ni mide similitud semántica.

## Datos

El corpus es sintético: 150 noticias en español, distribuidas en 30 acontecimientos ficticios con cinco versiones cada uno. El generador `scripts/generate_dataset.py` permite reproducirlo.

- `data/news.csv`: corpus de 150 noticias.
- `data/known_pairs.csv`: 300 parejas del mismo acontecimiento, conocidas por construcción.
- `data/demo_news.csv`: seis noticias para el laboratorio.

Las etiquetas de acontecimiento no se utilizan para generar candidatos. Pertenecer al mismo grupo no implica necesariamente superar el umbral de Jaccard.

## Instalación y ejecución

Requisitos: Python 3.11 o superior (probado con 3.13) y `git`.

```bash
git clone https://github.com/Mafthen/Logica3-LSH_Noticias.git
cd Logica3-LSH_Noticias

# Crear y activar un entorno virtual
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows (PowerShell o CMD)

# Instalar dependencias
pip install -r requirements.txt

# Lanzar la aplicación
streamlit run app.py
```

Streamlit abre la aplicación en el navegador, normalmente en `http://localhost:8501`. Si no se abre sola, copiar esa dirección en el navegador. Para detenerla, pulsar `Ctrl + C` en la terminal.

Para comprobar la instalación, ejecutar `python -m pytest -q`; deben pasar las 41 pruebas.

## Algoritmo y uso

1. Normalizar y tokenizar el texto; formar conjuntos de shingles de `k` palabras consecutivas.
2. Construir firmas MinHash con semilla 42 y `H = b × r` funciones hash. Los conjuntos vacíos se excluyen de la búsqueda.
3. Dividir cada firma en `b` bandas de `r` filas y agruparlas en cubos por índice y contenido de banda.
4. Generar parejas únicas que compartan al menos una banda y calcular Jaccard exacto solo sobre ellas.
5. Aceptar las parejas que alcancen el umbral de Jaccard.

**Demostración:** en **Laboratorio LSH**, seleccionar seis noticias, configuración personalizada `b=5`, `r=3`, `k=3` y umbral `0.60`. Inspeccionar los shingles, firmas de 15 valores, bandas, cubos y candidatos. Se esperan dos candidatos: N001–N002 (Jaccard ≈ 0.7292) y N006–N008 (≈ 0.4211). Solo el primero supera el umbral.

**Búsqueda masiva:** analizar el corpus completo. **Experimentos de eficiencia:** seleccionar `k=3`, Jaccard mínimo `0.60`, tres repeticiones y pulsar **Ejecutar experimentos**. Se comparan automáticamente las tres configuraciones y la búsqueda exhaustiva.

## Resultados de referencia

Con las 150 noticias originales, `k=3`, semilla 42, umbral de Jaccard `0.60` y firmas de 100 valores, se esperan 11.175 parejas posibles y 173 parejas similares por fuerza bruta.

| Método | Comparaciones exactas | Similares recuperadas | Perdidas | Recall | Reducción |
|---|---:|---:|---:|---:|---:|
| Fuerza bruta | 11.175 | 173 | 0 | 100 % | 0 % |
| LSH 10×10 | 56 | 51 | 122 | 29,48 % | 99,50 % |
| LSH 20×5 | 219 | 161 | 12 | 93,06 % | 98,04 % |
| LSH 25×4 | 263 | 173 | 0 | 100 % | 97,65 % |

Se recomienda 25×4 para este corpus y umbral, porque recupera todas las parejas similares de referencia evitando 10.912 comparaciones exactas. El recall se calcula respecto a fuerza bruta, no respecto a las 300 parejas relacionadas. La precisión y el F1 que muestra el panel corresponden a los candidatos antes del filtrado exacto.

El panel mide la mediana del tiempo total en milisegundos, incluyendo el preprocesamiento en ambos métodos y la construcción de firmas, índice, candidatos, verificación y ordenación en LSH. Excluye la interfaz y las métricas posteriores. Los tiempos se deben obtener al ejecutar el programa en el equipo de presentación. En un corpus pequeño, fuerza bruta puede ser más rápida aunque LSH reduzca las comparaciones. No se garantiza una mejora temporal ni recall perfecto en otros corpus.

## Escalabilidad

En **Experimentos de eficiencia → Escalabilidad** se repite la comparación con 150, 300, 600, 1.200 y 2.400 noticias (`k=3`, umbral 0,60, una repetición). Hasta 150 se usa el corpus original; los tamaños mayores agregan acontecimientos sintéticos nuevos, cada uno con cinco versiones formadas con oraciones del corpus original (`src/scaling.py`, semilla 42; el corpus de menor tamaño es siempre un prefijo del mayor). Tarda cerca de 40 segundos.

Tiempo total en milisegundos en una ejecución de referencia (varía según el equipo):

| Noticias | Parejas posibles | Fuerza bruta | LSH 10×10 | LSH 20×5 | LSH 25×4 |
|---:|---:|---:|---:|---:|---:|
| 150 | 11.175 | 45 | 240 | 238 | 242 |
| 300 | 44.850 | 207 | 374 | 475 | 372 |
| 600 | 179.700 | 580 | 660 | 843 | 888 |
| 1.200 | 719.400 | 3.124 | 1.438 | 1.406 | 1.721 |
| 2.400 | 2.878.800 | 11.849 | 2.541 | 2.856 | 2.901 |

Fuerza bruta crece con el cuadrado del número de noticias, porque compara todas las parejas. LSH crece casi linealmente, porque firma cada noticia una vez y solo verifica las candidatas. Por eso LSH es más lento con pocas noticias y empieza a ser más rápido entre 600 y 1.200; con 2.400 es unas 4 veces más rápido. El recall de cada configuración se mantiene estable al crecer el corpus (10×10 ≈ 30 %, 20×5 ≈ 93 %, 25×4 ≈ 99 %), pero 25×4 genera más candidatas: 15.015 frente a 5.848 de 20×5 con 2.400 noticias.

## Organización del código

| Archivo | Responsabilidad |
|---|---|
| `app.py` | Interfaz de Streamlit y laboratorios |
| `src/preprocessing.py` | Normalización, tokens y shingles |
| `src/similarity.py` | Jaccard exacto |
| `src/minhash.py` | Firmas y estimación de Jaccard |
| `src/lsh.py` | Bandas, cubos, candidatos y probabilidad |
| `src/search.py` | Flujo de búsqueda y verificación |
| `src/evaluation.py` | Fuerza bruta, métricas y tiempos |
| `src/scaling.py` | Corpus de tamaño creciente y experimento de escalabilidad |
| `src/experiment_view.py` | Panel experimental |
| `test/` | Pruebas automáticas |

## Verificación y alcance

Ejecutar `python -m pytest -q` desde la raíz con el entorno virtual activo. B1: Jaccard = 1/3; B2: cinco trigramas por texto y Jaccard = 0,25; B3: para `b=20`, `r=5`, `s=0.8`, umbral aproximado 0,54928 y probabilidad 0,99964394. B4 se puede explicar teóricamente: para (1,0) y (1,1), el ángulo es 45° y la probabilidad de coincidir de lado es 0,75. No se implementa la familia de hiperplanos aleatorios, porque se eligió exclusivamente MinHash con bandas.

## Uso de herramientas de IA y fuentes

**Herramientas de IA.** Se usó IA como apoyo en algunas partes del código original. En la revisión final se usó Claude (Anthropic) para:

- revisar el proyecto frente al enunciado del profesor;
- redactar las instrucciones de instalación y ejecución de este README;
- simplificar `requirements.txt`;
- escribir el experimento de escalabilidad (`src/scaling.py`) y la opción "Mis propias noticias" del Laboratorio LSH (`src/custom_input.py`), con sus pruebas.

Quien presenta este trabajo puede explicar y modificar cualquier parte del código.

**Qué es propio.** MinHash, bandas, cubos, candidatas, Jaccard exacto y la búsqueda por fuerza bruta están implementados en `src/` sin librerías de LSH ni de similitud. Solo se usa `hashlib` (SHA-256) de la biblioteca estándar para convertir cada shingle en un entero. Las librerías externas se limitan a la interfaz y las pruebas: Streamlit, pandas y pytest.

**Datos.** No se copió ningún conjunto de datos externo. El corpus es sintético y lo genera `scripts/generate_dataset.py`; las noticias son ficticias, escritas para este proyecto.

**Fuentes teóricas.**

- Leskovec, J., Rajaraman, A. y Ullman, J. *Mining of Massive Datasets*, cap. 3 (Finding Similar Items): shingles, MinHash, LSH por bandas, umbral aproximado (1/b)^(1/r) y probabilidad 1 − (1 − s^r)^b.
- Material del curso Algoritmos para Datos Masivos, Universidad de Antioquia, tema VI.
