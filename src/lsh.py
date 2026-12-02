
from collections import defaultdict
from itertools import combinations


def validate_config(
    bands: int,
    rows: int
) -> None:
    """Valida los parámetros de LSH."""

    if bands < 1 or rows < 1:
        raise ValueError(
            "Las bandas y filas deben ser positivas"
        )


def split_bands(
    signature: tuple[int, ...],
    bands: int,
    rows: int
) -> list[tuple[int, ...]]:
    """Divide una firma MinHash en bandas."""

    validate_config(bands, rows)

    if len(signature) != bands * rows:
        raise ValueError(
            "La longitud de la firma debe ser b * r"
        )

    return [
        signature[i * rows:(i + 1) * rows]
        for i in range(bands)
    ]


def build_buckets(
    signatures: dict[str, tuple[int, ...]],
    bands: int,
    rows: int
) -> dict[tuple[int, tuple[int, ...]], list[str]]:
    """Agrupa las noticias en cubos por banda."""

    validate_config(bands, rows)

    buckets = defaultdict(list)

    for doc_id, signature in signatures.items():

        for index, band in enumerate(
            split_bands(signature, bands, rows)
        ):

            key = (index, band)

            buckets[key].append(doc_id)

    return dict(buckets)


def candidate_pairs(
    buckets: dict[tuple[int, tuple[int, ...]], list[str]]
) -> set[tuple[str, str]]:
    """Genera parejas candidatas desde los cubos."""

    candidates = set()

    for members in buckets.values():

        for a, b in combinations(
            sorted(set(members)), 2
        ):

            candidates.add((a, b))

    return candidates


def candidate_probability(
    s: float,
    bands: int,
    rows: int
) -> float:
    """Calcula la probabilidad teórica de ser candidato."""

    validate_config(bands, rows)

    if not 0 <= s <= 1:
        raise ValueError(
            "La similitud debe estar entre 0 y 1"
        )

    return 1 - (1 - s ** rows) ** bands


def approximate_threshold(
    bands: int,
    rows: int
) -> float:
    """Calcula el umbral aproximado de LSH."""

    validate_config(bands, rows)

    return (1 / bands) ** (1 / rows)
