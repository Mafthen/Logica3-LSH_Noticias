"""Panel de experimentos para la aplicación Streamlit existente."""
import pandas as pd
import streamlit as st
from src.evaluation import run_experiment


def render_experiments(news, pairs):
    st.header("Experimentos de eficiencia")
    st.write("Fuerza bruta frente a LSH 10×10, 20×5 y 25×4. Semilla 42.")
    with st.form("benchmark_form_v2"):
        c1, c2, c3 = st.columns(3)
        k = c1.slider("Palabras por shingle", 1, 5, 3)
        threshold = c2.slider("Jaccard mínimo", 0.05, 1.0, 0.60, 0.05)
        repeats = c3.selectbox("Repeticiones por método", [3, 5, 7])
        submitted = st.form_submit_button("Ejecutar experimentos")
    if submitted:
        try:
            with st.spinner("Comparando los cuatro métodos..."):
                st.session_state["benchmark_v2"] = run_experiment(
                    dict(zip(news["id"], news["text"])), k, threshold, repeats,
                    list(zip(pairs["id_a"], pairs["id_b"])))
        except (ValueError, RuntimeError) as error:
            st.session_state.pop("benchmark_v2", None)
            st.error(str(error))
    result = st.session_state.get("benchmark_v2")
    if result is None:
        st.info("Pulsa Ejecutar experimentos para comenzar.")
        return
    st.caption(f"Última ejecución: k={result['k']} · umbral={result['threshold']:.2f} · {result['repeats']} repeticiones.")
    a, b, c = st.columns(3)
    a.metric("Noticias válidas", result["n"])
    b.metric("Parejas posibles", result["total_pairs"])
    c.metric("Similares por fuerza bruta", result["reference_count"])
    if result["excluded"]:
        st.warning(f"Noticias excluidas por falta de shingles: {result['excluded']}")
    df = pd.DataFrame(result["results"]).set_index("method")
    df.index.name = "Método"
    st.subheader("1. Comparaciones y recuperación")
    counts = df[["candidates", "verified", "tp", "fp", "fn"]].rename(columns={
        "candidates": "Comparaciones exactas", "verified": "Similares verificadas",
        "tp": "TP", "fp": "FP candidatos", "fn": "FN"})
    st.dataframe(counts)
    st.caption("En fuerza bruta todas las parejas son candidatas. FP son candidatos descartados por Jaccard, no falsos positivos del resultado final.")
    st.bar_chart(counts[["Comparaciones exactas"]])
    st.bar_chart(counts[["Similares verificadas"]])
    st.subheader("2. Calidad de los candidatos")
    quality = df[["precision", "recall", "f1", "reduction"]].rename(columns={
        "precision": "Precisión candidatos", "recall": "Recall", "f1": "F1 candidatos", "reduction": "Reducción"})
    st.dataframe(quality.style.format("{:.2%}", na_rep="N/A"))
    st.caption("La referencia son las parejas que alcanzan el mismo umbral por fuerza bruta.")
    st.bar_chart(quality[["Recall", "Reducción"]])
    st.subheader("3. Tiempos totales (ms)")
    timing = df[["total_ms"]].rename(columns={"total_ms": "Mediana (ms)"})
    st.dataframe(timing.style.format("{:.3f}"))
    st.bar_chart(timing)
    st.caption("Ambos métodos incluyen preprocesamiento. LSH incluye firmas, cubos, candidatos, Jaccard y ordenación de candidatos. No se mide la interfaz ni las métricas. No se reutiliza el índice.")
    st.subheader("4. Parejas conocidas del mismo acontecimiento")
    st.write(f"Parejas conocidas entre noticias válidas: {result['known_count']}")
    st.dataframe(df[["known_found"]].rename(columns={"known_found": "Parejas conocidas verificadas"}))
    st.caption("Pertenecer al mismo acontecimiento no garantiza alcanzar el umbral de similitud textual. Estas etiquetas no intervienen en la búsqueda.")
    st.subheader("5. Parejas similares perdidas")
    for method, missing in result["missing"].items():
        with st.expander(f"{method}: {len(missing)} parejas perdidas"):
            st.dataframe(pd.DataFrame(missing, columns=["Noticia A", "Noticia B"]), hide_index=True)
    st.subheader("6. Conclusión experimental")
    if not result["reference_count"]:
        st.warning("No hay parejas de referencia: recall no definido. Cambia el umbral.")
        return
    best = max(result["results"][1:], key=lambda row: (row["recall"], -row["candidates"], -row["total_ms"]))
    st.success(f"Configuración recomendada: {best['method']}")
    st.write(f"Recupera {best['verified']} de {result['reference_count']} parejas ({best['recall']:.2%}) y evita {best['reduction']:.2%} de las comparaciones exactas. Se prioriza recall, luego menos candidatos y luego menor tiempo.")
    brute_time = result["results"][0]["total_ms"]
    if best["total_ms"] < brute_time:
        st.write("En esta ejecución LSH también es más rápido en tiempo total.")
    elif best["total_ms"] > brute_time:
        st.write("En esta ejecución fuerza bruta es más rápida en tiempo total, aunque LSH evita comparaciones. Construir las firmas tiene un costo.")
    else:
        st.write("En esta ejecución ambos tiempos totales son iguales.")
