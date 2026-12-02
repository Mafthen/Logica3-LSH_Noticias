# Logica3-LSH_Noticias
Detector de noticias similares mediante MinHash y LSH. Mini-proyecto de Algoritmos para Datos Masivos. - UdeA

## Ejecución en Windows

Extrae el ZIP completo y abre PowerShell en la carpeta que contiene `app.py`. Con Python 3.12 instalado, ejecuta:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Abre [NewsMatch LSH](http://localhost:8501) si Streamlit no abre el navegador automáticamente. Para detenerlo, pulsa **Ctrl+C** en PowerShell.

## Bloque 1

- **Laboratorio LSH.** Elige **Demostración (6 noticias)** para recorrer los shingles, las firmas MinHash, las bandas y los cubos. Cada candidata muestra las bandas que comparte y su Jaccard exacto. Las configuraciones predefinidas conservan 100 valores por firma. La opción **Personalizada** permite escoger `b` y `r`, con longitud de firma igual a `b × r`.
- **Búsqueda masiva.** Configura los parámetros y pulsa **Buscar parejas**. El formulario muestra las candidatas verificadas y las parejas que alcanzan el Jaccard mínimo en el corpus de 150 noticias.
- **Caso B3.** Para `b = 20`, `r = 5` y similitud teórica `s = 0,8`, el umbral aproximado es `0,54928` y la probabilidad de ser candidato es `0,99964`.

El laboratorio y la búsqueda masiva comparten `src/search.py`. El módulo genera los shingles y las firmas con semilla 42, agrupa las firmas por banda mediante `src/lsh.py` y calcula Jaccard exacto una vez por pareja candidata. El núcleo usa la biblioteca estándar. Streamlit y pandas se usan en la interfaz, y pytest ejecuta las pruebas.

| Ejecución | Parámetros | Resultado |
| --- | --- | --- |
| Laboratorio | 6 noticias, `k = 3`, `b = 5`, `r = 3` | 15 parejas posibles y 2 candidatas, `N001–N002` y `N006–N008`. |
| Búsqueda masiva | 150 noticias, `k = 3`, `b = 20`, `r = 5`, Jaccard mínimo `0,50` | 11 175 parejas posibles, 219 candidatas verificadas y 192 parejas que alcanzan el umbral. |

Las parejas que alcanzan un Jaccard alto pueden quedar fuera si sus firmas no comparten ninguna banda. El umbral aproximado del banding describe la curva teórica de candidatura. El umbral de Jaccard determina cuáles candidatas aparecen como similares.

Esta entrega cubre el bloque 1. La comparación exhaustiva y la evaluación experimental corresponden al bloque 2.
