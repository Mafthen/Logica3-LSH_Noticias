
def jaccard(a: set, b: set) -> float:
    """Calcula la similitud de Jaccard entre dos conjuntos."""

    union = a | b

    if not union:
        return 0.0

    intersection = a & b

    return len(intersection) / len(union)
