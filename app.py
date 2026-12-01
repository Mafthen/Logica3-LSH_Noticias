
from pathlib import Path

import pandas as pd
import streamlit as st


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


# Pestañas de la aplicación
tab1, tab2, tab3 = st.tabs([
    "Explorador de noticias",
    "Parejas conocidas",
    "Dataset de demostración"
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
