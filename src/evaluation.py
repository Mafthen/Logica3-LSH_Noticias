"""Comparación reproducible de la búsqueda exhaustiva y el LSH existente."""
from itertools import combinations
from statistics import median
from time import perf_counter

from src.preprocessing import get_shingles
from src.similarity import jaccard
from src.search import search_similar_news

CONFIGS = ((10, 10), (20, 5), (25, 4))


def brute_force(texts, k=3, threshold=0.6):
    """Preprocesa y compara todas las parejas de noticias analizables."""
    shingles = {doc: get_shingles(text, k) for doc, text in texts.items()}
    shingles = {doc: features for doc, features in shingles.items() if features}
    matches = {
        (a, b) for a, b in combinations(sorted(shingles), 2)
        if jaccard(shingles[a], shingles[b]) >= threshold
    }
    return matches, set(shingles)


def quality_metrics(reference, candidates, total):
    """Métricas de la selección de candidatos, antes del filtro exacto."""
    tp = len(reference & candidates)
    fp = len(candidates - reference)
    fn = len(reference - candidates)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "reduction": 1 - len(candidates) / total if total else None,
    }


def run_experiment(texts, k=3, threshold=0.6, repeats=3, known_pairs=None):
    """Incluye el preprocesamiento en ambos tiempos; excluye UI y métricas."""
    if type(k) is not int or k < 1 or not 0 < threshold <= 1:
        raise ValueError("k debe ser positivo y el umbral debe estar en (0, 1].")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("Las repeticiones deben ser un entero positivo.")

    brute_times = []
    for _ in range(repeats):
        start = perf_counter()
        reference, valid = brute_force(texts, k, threshold)
        brute_times.append((perf_counter() - start) * 1000)
    n = len(valid)
    if n < 2:
        raise ValueError("Se necesitan al menos dos noticias con shingles.")
    total = n * (n - 1) // 2
    known = {tuple(sorted((a, b))) for a, b in (known_pairs or ())
             if a in valid and b in valid and a != b}
    rows = [{
        "method": "Fuerza bruta", "candidates": total,
        "verified": len(reference), "tp": len(reference),
        "fp": total - len(reference), "fn": 0,
        "precision": len(reference) / total,
        "recall": 1.0 if reference else None,
        "f1": 2 * len(reference) / (total + len(reference)),
        "reduction": 0.0, "total_ms": median(brute_times),
        "known_found": len(reference & known),
    }]
    missing = {}
    for b, r in CONFIGS:
        times = []
        for _ in range(repeats):
            start = perf_counter()
            result = search_similar_news(texts, k=k, bands=b,
                                         rows_per_band=r, threshold=threshold, seed=42)
            times.append((perf_counter() - start) * 1000)
        candidates = {match.pair for match in result.candidates}
        verified = {match.pair for match in result.matches}
        if set(result.shingles) != valid or verified != candidates & reference:
            raise RuntimeError("LSH y fuerza bruta no coinciden en la verificación exacta.")
        method = f"LSH {b}x{r}"
        rows.append({"method": method, "candidates": len(candidates),
                     "verified": len(verified), **quality_metrics(reference, candidates, total),
                     "total_ms": median(times), "known_found": len(verified & known)})
        missing[method] = sorted(reference - verified)
    return {"n": n, "excluded": len(texts) - n, "total_pairs": total,
            "reference_count": len(reference), "known_count": len(known),
            "k": k, "threshold": threshold, "repeats": repeats,
            "results": rows, "missing": missing}
