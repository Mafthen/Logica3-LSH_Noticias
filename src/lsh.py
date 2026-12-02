
from collections import defaultdict
from itertools import combinations
from math import expm1, log1p


Band = tuple[int, ...]
Pair = tuple[str, str]
Buckets = dict[tuple[int, Band], list[str]]


def validate_config(
    bands: int,
    rows: int
) -> None:
    """Valida los parámetros de LSH."""

    if type(bands) is not int or type(rows) is not int or bands < 1 or rows < 1:
        raise ValueError(
            "Las bandas y filas deben ser enteros positivos"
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
) -> Buckets:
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


def candidate_pairs(buckets: Buckets) -> set[Pair]:
    """Genera parejas candidatas desde los cubos."""
    return set(candidate_bands(buckets))


def candidate_bands(buckets: Buckets) -> dict[Pair, list[int]]:
    """Identifica las bandas compartidas por cada pareja única."""
    candidates = defaultdict(list)
    for (band_index, _), members in buckets.items():
        for pair in combinations(sorted(set(members)), 2):
            candidates[pair].append(band_index)
    return {pair: sorted(band_ids) for pair, band_ids in candidates.items()}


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

    band_probability = s**rows
    if band_probability == 1:
        return 1.0
    if band_probability == 0:
        return 0.0
    return -expm1(bands * log1p(-band_probability))


def approximate_threshold(
    bands: int,
    rows: int
) -> float:
    """Calcula el umbral aproximado de LSH."""

    validate_config(bands, rows)

    return (1 / bands) ** (1 / rows)
