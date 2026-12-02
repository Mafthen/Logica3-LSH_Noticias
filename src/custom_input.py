"""Convierte texto pegado por el usuario en noticias para el laboratorio LSH."""

MAX_CUSTOM_NEWS = 40


def parse_custom_news(raw_text: str, max_items: int = MAX_CUSTOM_NEWS):
    """Cada línea no vacía es una noticia con id U1, U2, ...

    Devuelve (filas, recortado). Las filas tienen las mismas columnas que
    data/news.csv, para que el laboratorio las trate igual que el dataset.
    """
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    truncated = len(lines) > max_items
    rows = []
    for number, text in enumerate(lines[:max_items], start=1):
        title = text if len(text) <= 40 else text[:40].rstrip() + "…"
        rows.append({"id": f"U{number}", "title": title, "text": text,
                     "group_id": "propia", "version": "propia"})
    return rows, truncated
