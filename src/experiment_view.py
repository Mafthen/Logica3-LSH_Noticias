"""Panel de experimentos para la aplicación Streamlit existente."""
import pandas as pd
import streamlit as st
from src.evaluation import run_experiment
from src.scaling import DEFAULT_SIZES, run_scaling_experiment


def _render_comparison(news, pairs):
    st.header("Experimentos de eficiencia")
    st.write("Fuerza bruta frente a LSH 10×10, 20×5 y 25×4. Semilla 42.")
    with st.form("benchmark_form_v2"):
        c1, c2, c3 = st.columns(3)
        k = c1.slider("Palabras por shingle", 1, 5, 3)
        threshold = c2.slider("Jaccard mínimo", 0.05, 1.0, 0.60, 0.05)
        repeats = c3.selectbox("Repeticiones por método", [3, 5, 7])
        submitted = st.form_submit_button("Ejecutar experimentos", type="primary")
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


def render_experiments(news, pairs):
    comparison, scaling = st.tabs(["Comparación con el corpus", "Escalabilidad"])
    with comparison:
        _render_comparison(news, pairs)
    with scaling:
        render_scaling(news)


def render_scaling(news):
    st.header("Escalabilidad: ¿cuándo conviene LSH?")
    st.write(
        "Con 150 noticias, fuerza bruta puede ganar en tiempo. Aquí se repite la comparación con corpus "
        "cada vez más grandes. Hasta 150 se usa el corpus original; los demás agregan acontecimientos "
        "sintéticos nuevos (cinco versiones cada uno) formados con oraciones del corpus original."
    )
    with st.form("scaling_form"):
        c1, c2, c3 = st.columns(3)
        sizes = c1.multiselect("Tamaños del corpus", [150, 300, 600, 1200, 2400], list(DEFAULT_SIZES))
        k = c2.slider("Palabras por shingle ", 1, 5, 3)
        threshold = c3.slider("Jaccard mínimo ", 0.05, 1.0, 0.60, 0.05)
        st.caption("Con los cinco tamaños tarda cerca de 40 segundos; fuerza bruta domina ese tiempo. Una repetición por método.")
        submitted = st.form_submit_button("Ejecutar escalabilidad", type="primary")
    if submitted:
        if not sizes:
            st.error("Selecciona al menos un tamaño.")
        else:
            try:
                with st.spinner("Comparando fuerza bruta y LSH en cada tamaño..."):
                    st.session_state["scaling_v1"] = run_scaling_experiment(
                        dict(zip(news["id"], news["text"])), sorted(sizes), k, threshold)
            except (ValueError, RuntimeError) as error:
                st.session_state.pop("scaling_v1", None)
                st.error(str(error))
    rows = st.session_state.get("scaling_v1")
    if rows is None:
        st.info("Pulsa Ejecutar escalabilidad para comenzar.")
        return
    df = pd.DataFrame(rows)
    st.subheader("1. Tiempo total (ms) según el tamaño")
    times = df.pivot(index="n", columns="method", values="total_ms")
    st.line_chart(times)
    st.dataframe(times.style.format("{:.0f}"))
    st.caption("Fuerza bruta compara todas las parejas (crece con n²). LSH firma cada noticia una vez (crece con n) y solo verifica candidatas.")
    st.subheader("2. Comparaciones exactas y recall")
    detail = df[df["method"] != "Fuerza bruta"].rename(columns={
        "n": "Noticias", "method": "Método", "candidates": "Comparaciones exactas",
        "verified": "Similares verificadas", "reference_count": "Similares (fuerza bruta)",
        "recall": "Recall", "reduction": "Reducción", "speedup": "Aceleración"})
    st.dataframe(
        detail[["Noticias", "Método", "Comparaciones exactas", "Similares verificadas",
                "Similares (fuerza bruta)", "Recall", "Reducción", "Aceleración"]]
        .style.format({"Recall": "{:.2%}", "Reducción": "{:.2%}", "Aceleración": "{:.2f}×"}),
        hide_index=True)
    st.caption("Aceleración = tiempo de fuerza bruta / tiempo de LSH. Mayor que 1 significa que LSH es más rápido.")
    st.subheader("3. Lo que se observa")
    for method, group in df[df["method"] != "Fuerza bruta"].groupby("method"):
        faster = group[group["speedup"] > 1].sort_values("n")
        if faster.empty:
            st.write(f"- **{method}**: no supera a fuerza bruta en ninguno de los tamaños probados.")
        else:
            first = faster.iloc[0]
            last = group.sort_values("n").iloc[-1]
            st.write(f"- **{method}**: supera a fuerza bruta desde {int(first['n'])} noticias y llega a {last['speedup']:.1f}× con {int(last['n'])}.")
