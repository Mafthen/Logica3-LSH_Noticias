
import streamlit as st

st.set_page_config(
    page_title="NewsMatch LSH",
    page_icon="📰",
    layout="wide"
)

st.title("📰 NewsMatch LSH")

st.subheader("Detector de noticias similares")

st.markdown("""
Mini-proyecto de Algoritmos para Datos Masivos.

Universidad de Antioquia - Facultad de Ingeniería.

Esta aplicación implementará la búsqueda aproximada
de vecinos mediante MinHash y Locality Sensitive Hashing.
""")

st.success("El entorno de trabajo está funcionando correctamente.")
