
from pathlib import Path

import pandas as pd
import streamlit as st


from src.preprocessing import (
    normalize_text,
    tokenize,
    shingle_windows,
    get_shingles
)

from src.similarity import jaccard
from src.minhash import MinHasher, estimate_similarity

st.set_page_config(
    page_title="NewsMatch LSH",
    page_icon="📰",
    layout="wide"
)

# Ubicación de los archivos del proyecto
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


# Cargar los archivos CSV
@st.cache_data
def load_dataset():
    news = pd.read_csv(DATA_DIR / "news.csv")
    pairs = pd.read_csv(DATA_DIR / "known_pairs.csv")
    demo = pd.read_csv(DATA_DIR / "demo_news.csv")

    return news, pairs, demo


news, pairs, demo = load_dataset()


# Encabezado principal
st.title("📰 NewsMatch LSH")

st.subheader(
    "Detector de noticias similares mediante MinHash y LSH"
)

st.caption(
    "Universidad de Antioquia | Algoritmos para Datos Masivos"
)

st.info(
    "Este proyecto utiliza noticias ficticias "
    "creadas con fines académicos."
)


# Estadísticas generales
col1, col2, col3, col4 = st.columns(4)

col1.metric("Noticias", len(news))

col2.metric(
    "Acontecimientos",
    news["group_id"].nunique()
)

col3.metric("Parejas conocidas", len(pairs))

col4.metric(
    "Parejas posibles",
    f"{len(news) * (len(news) - 1) // 2:,}"
)


tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Explorador de noticias",
    "Parejas conocidas",
    "Dataset de demostración",
    "Preprocesamiento",
    "Comparador Jaccard",
    "Laboratorio MinHash"
])


with tab1:

    st.header("Explorador del dataset")

    groups = ["Todos"] + sorted(
        news["group_id"].unique().tolist()
    )

    selected_group = st.selectbox(
        "Selecciona un acontecimiento",
        groups
    )

    filtered_news = news

    if selected_group != "Todos":
        filtered_news = news[
            news["group_id"] == selected_group
        ]

    st.dataframe(
        filtered_news,
        use_container_width=True,
        hide_index=True
    )

    selected_id = st.selectbox(
        "Selecciona una noticia para leerla",
        filtered_news["id"].tolist()
    )

    selected_news = filtered_news[
        filtered_news["id"] == selected_id
    ].iloc[0]

    st.subheader(selected_news["title"])

    st.caption(
        f"ID: {selected_news['id']} | "
        f"Grupo: {selected_news['group_id']} | "
        f"Versión: {selected_news['version']}"
    )

    st.write(selected_news["text"])


with tab2:

    st.header("Parejas conocidas previamente")

    st.write(
        "Estas parejas pertenecen al mismo acontecimiento "
        "y se utilizarán únicamente para evaluar "
        "los algoritmos."
    )

    st.dataframe(
        pairs,
        use_container_width=True,
        hide_index=True
    )


with tab3:

    st.header("Dataset de demostración")

    st.write(
        "Estas seis noticias se utilizarán para "
        "visualizar los algoritmos paso a paso."
    )

    st.dataframe(
        demo,
        use_container_width=True,
        hide_index=True
    )

    for _, row in demo.iterrows():

        with st.expander(
            f"{row['id']} - {row['title']}"
        ):
            st.write(row["text"])

            st.caption(
                f"Grupo: {row['group_id']} | "
                f"Versión: {row['version']}"
            )



with tab4:

    st.header("Laboratorio de preprocesamiento")

    st.write(
        "Visualiza cómo una noticia se transforma "
        "en un conjunto de shingles de palabras."
    )

    source = st.radio(
        "Origen del texto",
        [
            "Dataset de noticias",
            "Ingresar texto manualmente"
        ],
        horizontal=True
    )

    if source == "Dataset de noticias":

        news_id = st.selectbox(
            "Selecciona una noticia",
            news["id"].tolist(),
            key="preprocessing_news"
        )

        selected = news[
            news["id"] == news_id
        ].iloc[0]

        original_text = selected["text"]

        st.subheader(selected["title"])

        st.caption(
            f"Noticia: {news_id}"
        )

        st.write(original_text)

    else:

        original_text = st.text_area(
            "Escribe o pega una noticia",
            value=(
                "La universidad anunció nuevas "
                "becas para estudiantes."
            ),
            height=150
        )

    k = st.slider(
        "Tamaño del shingle (k)",
        min_value=1,
        max_value=5,
        value=3
    )

    normalized = normalize_text(original_text)
    tokens = tokenize(original_text)
    windows = shingle_windows(original_text, k)
    shingles = get_shingles(original_text, k)

    col1, col2, col3 = st.columns(3)

    col1.metric("Palabras", len(tokens))
    col2.metric("Ventanas", len(windows))
    col3.metric("Shingles únicos", len(shingles))

    st.divider()

    st.subheader("1. Texto normalizado")

    st.write(normalized)

    st.subheader("2. Tokens")

    tokens_df = pd.DataFrame({
        "Posición": range(len(tokens)),
        "Token": tokens
    })

    st.dataframe(
        tokens_df,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("3. Ventana deslizante")

    if windows:

        position = st.number_input(
            "Posición de la ventana",
            min_value=0,
            max_value=len(windows) - 1,
            value=0,
            step=1
        )

        st.code(
            f"tokens[{position}:{position + k}]"
        )

        st.write(
            "Palabras seleccionadas:",
            tokens[position:position + k]
        )

        st.success(
            "Shingle generado: "
            + " ".join(windows[position])
        )

    else:

        st.warning(
            "El texto no contiene suficientes "
            "palabras para generar shingles."
        )

    st.subheader("4. Conjunto de shingles únicos")

    shingles_df = pd.DataFrame({
        "Shingle": [
            " ".join(shingle)
            for shingle in sorted(shingles)
        ]
    })

    st.dataframe(
        shingles_df,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Los shingles se almacenan como un conjunto "
        "para eliminar elementos repetidos."
    )



with tab5:

    st.header("Comparador de noticias con Jaccard")

    st.write(
        "Compara dos noticias mediante sus conjuntos "
        "de shingles de palabras."
    )

    source_jaccard = st.radio(
        "Origen de los textos",
        [
            "Dataset de noticias",
            "Ingresar textos manualmente",
            "Caso B2 del profesor"
        ],
        horizontal=True,
        key="jaccard_source"
    )

    left, right = st.columns(2)

    if source_jaccard == "Dataset de noticias":

        news_ids = news["id"].tolist()

        with left:

            id_a = st.selectbox(
                "Selecciona la noticia A",
                news_ids,
                index=0,
                key="jaccard_a"
            )

            row_a = news[
                news["id"] == id_a
            ].iloc[0]

            text_a = row_a["text"]

            st.subheader(row_a["title"])

            st.caption(
                f"Grupo: {row_a['group_id']} | "
                f"Versión: {row_a['version']}"
            )

            st.write(text_a)

        with right:

            id_b = st.selectbox(
                "Selecciona la noticia B",
                news_ids,
                index=1,
                key="jaccard_b"
            )

            row_b = news[
                news["id"] == id_b
            ].iloc[0]

            text_b = row_b["text"]

            st.subheader(row_b["title"])

            st.caption(
                f"Grupo: {row_b['group_id']} | "
                f"Versión: {row_b['version']}"
            )

            st.write(text_b)

    elif source_jaccard == "Ingresar textos manualmente":

        with left:

            text_a = st.text_area(
                "Texto A",
                value=(
                    "La universidad anunció nuevas "
                    "becas para estudiantes."
                ),
                height=180,
                key="jaccard_text_a"
            )

        with right:

            text_b = st.text_area(
                "Texto B",
                value=(
                    "La universidad anunció nuevas "
                    "becas para estudiantes de ingeniería."
                ),
                height=180,
                key="jaccard_text_b"
            )

    else:

        text_a = (
            "la nube permite alquilar recursos por demanda"
        )

        text_b = (
            "la nube permite rentar recursos por demanda"
        )

        with left:

            st.subheader("Texto A")
            st.write(text_a)

        with right:

            st.subheader("Texto B")
            st.write(text_b)

    st.divider()

    config1, config2 = st.columns(2)

    with config1:

        if source_jaccard == "Caso B2 del profesor":

            k_jaccard = 3
            st.info("Caso B2: k = 3")

        else:

            k_jaccard = st.slider(
                "Tamaño del shingle",
                min_value=1,
                max_value=5,
                value=3,
                key="jaccard_k"
            )

    with config2:

        threshold = st.slider(
            "Umbral de similitud",
            min_value=0.0,
            max_value=1.0,
            value=0.60,
            step=0.05,
            key="jaccard_threshold"
        )

    # Obtener los conjuntos de shingles

    shingles_a = get_shingles(text_a, k_jaccard)
    shingles_b = get_shingles(text_b, k_jaccard)

    # Operaciones entre conjuntos

    intersection = shingles_a & shingles_b
    union = shingles_a | shingles_b

    only_a = shingles_a - shingles_b
    only_b = shingles_b - shingles_a

    # Calcular Jaccard exacto

    score = jaccard(shingles_a, shingles_b)

    st.divider()

    st.subheader("Resultados de la comparación")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Shingles de A", len(shingles_a))
    m2.metric("Shingles de B", len(shingles_b))
    m3.metric("Intersección", len(intersection))
    m4.metric("Unión", len(union))

    st.subheader(f"Similitud de Jaccard: {score:.2%}")

    st.progress(score)

    if not shingles_a or not shingles_b:

        st.warning(
            "Uno o ambos textos no tienen suficientes "
            "palabras para generar shingles."
        )

    elif score >= threshold:

        st.success(
            "Las noticias alcanzan el umbral "
            "de similitud seleccionado."
        )

    else:

        st.info(
            "Las noticias no alcanzan el umbral "
            "de similitud seleccionado."
        )

    # Mostrar cómo se obtuvo el resultado

    st.subheader("Cálculo paso a paso")

    if union:

        st.latex(
            r"J(A,B)=\frac{|A\cap B|}{|A\cup B|}"
            + rf"=\frac{{{len(intersection)}}}"
            + rf"{{{len(union)}}}={score:.4f}"
        )

    else:

        st.write(
            "La unión está vacía. "
            "Por convención, Jaccard es 0."
        )

    st.divider()

    # Visualizar los conjuntos

    st.subheader("Distribución de los shingles")

    col_a, col_common, col_b = st.columns(3)

    with col_a:

        st.markdown("**Exclusivos de A**")

        st.metric("Cantidad", len(only_a))

        st.dataframe(
            pd.DataFrame({
                "Shingle": [
                    " ".join(s)
                    for s in sorted(only_a)
                ]
            }),
            hide_index=True,
            use_container_width=True
        )

    with col_common:

        st.markdown("**Compartidos**")

        st.metric("Cantidad", len(intersection))

        st.dataframe(
            pd.DataFrame({
                "Shingle": [
                    " ".join(s)
                    for s in sorted(intersection)
                ]
            }),
            hide_index=True,
            use_container_width=True
        )

    with col_b:

        st.markdown("**Exclusivos de B**")

        st.metric("Cantidad", len(only_b))

        st.dataframe(
            pd.DataFrame({
                "Shingle": [
                    " ".join(s)
                    for s in sorted(only_b)
                ]
            }),
            hide_index=True,
            use_container_width=True
        )

    if source_jaccard == "Caso B2 del profesor":

        st.divider()

        if (
            len(shingles_a) == 5
            and len(shingles_b) == 5
            and abs(score - 0.25) < 1e-9
        ):

            st.success(
                "Caso B2 superado correctamente."
            )

        else:

            st.error(
                "El resultado no coincide "
                "con el caso B2 esperado."
            )



with tab6:

    st.header("Laboratorio de MinHash")

    st.write(
        "Genera firmas de tamaño fijo y compara "
        "la similitud estimada con Jaccard exacto."
    )

    mh_source = st.radio(
        "Origen de los textos",
        [
            "Dataset de noticias",
            "Ingresar textos manualmente",
            "Caso B2 del profesor"
        ],
        horizontal=True,
        key="minhash_source"
    )

    left, right = st.columns(2)

    if mh_source == "Dataset de noticias":

        mh_ids = news["id"].tolist()

        with left:

            mh_id_a = st.selectbox(
                "Noticia A",
                mh_ids,
                index=0,
                key="minhash_news_a"
            )

            mh_row_a = news[
                news["id"] == mh_id_a
            ].iloc[0]

            mh_text_a = mh_row_a["text"]

            st.subheader(mh_row_a["title"])

            st.write(mh_text_a)

        with right:

            mh_id_b = st.selectbox(
                "Noticia B",
                mh_ids,
                index=1,
                key="minhash_news_b"
            )

            mh_row_b = news[
                news["id"] == mh_id_b
            ].iloc[0]

            mh_text_b = mh_row_b["text"]

            st.subheader(mh_row_b["title"])

            st.write(mh_text_b)

    elif mh_source == "Ingresar textos manualmente":

        with left:

            mh_text_a = st.text_area(
                "Texto A",
                value=(
                    "La universidad anunció nuevas "
                    "becas para estudiantes."
                ),
                height=150,
                key="minhash_text_a"
            )

        with right:

            mh_text_b = st.text_area(
                "Texto B",
                value=(
                    "La universidad anunció nuevas "
                    "becas para estudiantes de ingeniería."
                ),
                height=150,
                key="minhash_text_b"
            )

    else:

        mh_text_a = (
            "la nube permite alquilar recursos por demanda"
        )

        mh_text_b = (
            "la nube permite rentar recursos por demanda"
        )

        with left:

            st.subheader("Texto A")
            st.write(mh_text_a)

        with right:

            st.subheader("Texto B")
            st.write(mh_text_b)

    st.divider()

    st.subheader("Configuración de MinHash")

    config1, config2, config3 = st.columns(3)

    with config1:

        if mh_source == "Caso B2 del profesor":

            mh_k = 3

            st.info("Shingles de tamaño 3")

        else:

            mh_k = st.slider(
                "Tamaño del shingle",
                min_value=1,
                max_value=5,
                value=3,
                key="minhash_k"
            )

    with config2:

        mh_num_hashes = st.selectbox(
            "Número de funciones hash",
            [20, 50, 100, 200, 1000],
            index=2,
            key="minhash_num_hashes"
        )

    with config3:

        st.metric("Semilla", 42)

    # Generar conjuntos de shingles

    mh_shingles_a = get_shingles(
        mh_text_a, mh_k
    )

    mh_shingles_b = get_shingles(
        mh_text_b, mh_k
    )

    if not mh_shingles_a or not mh_shingles_b:

        st.warning(
            "Uno o ambos textos no tienen suficientes "
            "palabras para generar una firma MinHash."
        )

    else:

        # Crear las funciones hash

        hasher = MinHasher(
            num_hashes=mh_num_hashes,
            seed=42
        )

        # Generar las firmas

        mh_sig_a = hasher.signature(
            mh_shingles_a
        )

        mh_sig_b = hasher.signature(
            mh_shingles_b
        )

        # Calcular las similitudes

        mh_exact = jaccard(
            mh_shingles_a,
            mh_shingles_b
        )

        mh_estimated = estimate_similarity(
            mh_sig_a,
            mh_sig_b
        )

        mh_error = abs(
            mh_exact - mh_estimated
        )

        mh_matches = sum(
            a == b
            for a, b in zip(
                mh_sig_a, mh_sig_b
            )
        )

        st.divider()

        st.subheader("Resultados")

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Jaccard exacto",
            f"{mh_exact:.2%}"
        )

        m2.metric(
            "Estimación MinHash",
            f"{mh_estimated:.2%}"
        )

        m3.metric(
            "Error absoluto",
            f"{mh_error * 100:.2f} pp"
        )

        m4.metric(
            "Coincidencias",
            f"{mh_matches}/{mh_num_hashes}"
        )

        # Gráfica comparativa

        comparison_df = pd.DataFrame({
            "Método": [
                "Jaccard exacto",
                "MinHash"
            ],
            "Similitud": [
                mh_exact,
                mh_estimated
            ]
        })

        st.bar_chart(
            comparison_df.set_index("Método")
        )

        st.latex(
            rf"\widehat{{J}}(A,B)="
            rf"\frac{{{mh_matches}}}"
            rf"{{{mh_num_hashes}}}"
            rf"={mh_estimated:.4f}"
        )

        st.divider()

        st.subheader(
            "1. Visualización de una función hash"
        )

        mh_index = st.number_input(
            "Selecciona una función hash",
            min_value=1,
            max_value=mh_num_hashes,
            value=1,
            step=1,
            key="minhash_function_index"
        ) - 1

        mh_coef_a, mh_coef_b = (
            hasher.coefficients[mh_index]
        )

        st.latex(
            r"h_i(x)=(a_ix+b_i)\bmod p"
        )

        st.write(
            f"Función seleccionada: h{mh_index + 1}"
        )

        with st.expander(
            "Ver coeficientes de la función hash"
        ):

            st.code(
                f"a = {mh_coef_a}\n"
                f"b = {mh_coef_b}\n"
                f"p = {hasher.PRIME}"
            )

        mh_values_a = hasher.hash_values(
            mh_shingles_a,
            mh_index
        )

        mh_values_b = hasher.hash_values(
            mh_shingles_b,
            mh_index
        )

        table_a, table_b = st.columns(2)

        with table_a:

            st.markdown("**Noticia A**")

            st.dataframe(
                pd.DataFrame([
                    {
                        "Shingle": " ".join(s),
                        "Valor hash": str(value),
                        "Mínimo": (
                            value == mh_sig_a[mh_index]
                        )
                    }
                    for s, value in mh_values_a
                ]),
                hide_index=True,
                use_container_width=True
            )

            st.success(
                f"Mínimo: {mh_sig_a[mh_index]}"
            )

        with table_b:

            st.markdown("**Noticia B**")

            st.dataframe(
                pd.DataFrame([
                    {
                        "Shingle": " ".join(s),
                        "Valor hash": str(value),
                        "Mínimo": (
                            value == mh_sig_b[mh_index]
                        )
                    }
                    for s, value in mh_values_b
                ]),
                hide_index=True,
                use_container_width=True
            )

            st.success(
                f"Mínimo: {mh_sig_b[mh_index]}"
            )

        if mh_sig_a[mh_index] == mh_sig_b[mh_index]:

            st.success(
                "Los valores mínimos coinciden "
                "en esta posición."
            )

        else:

            st.info(
                "Los valores mínimos son diferentes "
                "en esta posición."
            )

        st.divider()

        st.subheader(
            "2. Comparación de las firmas completas"
        )

        mh_signature_df = pd.DataFrame({
            "Función hash": [
                f"h{i + 1}"
                for i in range(mh_num_hashes)
            ],
            "Firma A": [
                str(value)
                for value in mh_sig_a
            ],
            "Firma B": [
                str(value)
                for value in mh_sig_b
            ],
            "Coinciden": [
                a == b
                for a, b in zip(
                    mh_sig_a, mh_sig_b
                )
            ]
        })

        mh_only_matches = st.checkbox(
            "Mostrar únicamente las coincidencias",
            key="minhash_only_matches"
        )

        if mh_only_matches:

            mh_signature_df = mh_signature_df[
                mh_signature_df["Coinciden"]
            ]

        st.dataframe(
            mh_signature_df,
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Cada posición contiene el menor valor "
            "obtenido al aplicar una función hash "
            "sobre todos los shingles de la noticia."
        )

        st.info(
            "MinHash proporciona una estimación "
            "probabilística de Jaccard. En el siguiente "
            "módulo, estas firmas serán divididas en "
            "bandas para generar candidatos mediante LSH."
        )
