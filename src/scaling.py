"""Experimento de escalabilidad: fuerza bruta frente a LSH con corpus cada vez más grandes."""
import random
import re
from collections.abc import Mapping

from .evaluation import run_experiment

DEFAULT_SIZES = (150, 300, 600, 1200, 2400)


def _sentences(texts: Mapping[str, str]) -> list[str]:
    """Oraciones únicas de los textos base, en orden de aparición."""
    seen = {}
    for text in texts.values():
        for sentence in re.split(r"(?<=\.)\s+", text.strip()):
            if sentence:
                seen.setdefault(sentence, None)
    return list(seen)


def _versions(s1, s2, s3, extra):
    """Las mismas cinco versiones por acontecimiento de scripts/generate_dataset.py."""
    return [
        " ".join([s1, s2, s3]),
        " ".join([s1, s2, s3, extra]),
        " ".join([s1, extra, s3]),
        " ".join([s2, s1, s3]),
        " ".join([s1, s3]),
    ]


def build_scaled_corpus(base_texts: Mapping[str, str], n: int, seed: int = 42) -> dict[str, str]:
    """Devuelve exactamente n noticias.

    Si n no supera el corpus base, toma las primeras n. Si lo supera, conserva todo
    el corpus base y agrega acontecimientos nuevos: cada uno combina cuatro oraciones
    del corpus base y produce cinco versiones. Es determinista: el corpus de tamaño
    n es un prefijo del de cualquier tamaño mayor.
    """
    if type(n) is not int or n < 1:
        raise ValueError("n debe ser un entero positivo.")
    corpus = dict(list(base_texts.items())[:n])
    if n <= len(base_texts):
        return corpus
    pool = _sentences(base_texts)
    if len(pool) < 4:
        raise ValueError("El corpus base necesita al menos cuatro oraciones distintas.")
    rng = random.Random(seed)
    used = set(corpus.values())
    while len(corpus) < n:
        for text in _versions(*rng.sample(pool, 4)):
            if len(corpus) == n:
                break
            if text not in used:
                used.add(text)
                corpus[f"S{len(corpus) + 1:05d}"] = text
    return corpus


def run_scaling_experiment(base_texts, sizes=DEFAULT_SIZES, k=3, threshold=0.6, repeats=1):
    """Ejecuta la comparación completa para cada tamaño y devuelve una fila por método y tamaño."""
    if not sizes:
        raise ValueError("Se necesita al menos un tamaño.")
    rows = []
    for n in sizes:
        result = run_experiment(build_scaled_corpus(base_texts, n), k, threshold, repeats)
        brute_ms = result["results"][0]["total_ms"]
        for row in result["results"]:
            rows.append({
                "n": result["n"], "total_pairs": result["total_pairs"],
                "reference_count": result["reference_count"], "method": row["method"],
                "candidates": row["candidates"], "verified": row["verified"],
                "recall": row["recall"], "reduction": row["reduction"],
                "total_ms": row["total_ms"], "speedup": brute_ms / row["total_ms"],
            })
    return rows
