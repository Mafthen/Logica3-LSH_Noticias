"""Búsqueda masiva con MinHash, LSH por bandas y verificación exacta."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import comb

from .lsh import Buckets, Pair, build_buckets, candidate_bands, validate_config
from .minhash import MinHasher
from .preprocessing import get_shingles
from .similarity import jaccard


@dataclass(frozen=True)
class Match:
    pair: Pair
    similarity: float
    bands: tuple[int, ...]


@dataclass(frozen=True)
class SearchResult:
    shingles: dict[str, set[tuple[str, ...]]]
    signatures: dict[str, tuple[int, ...]]
    buckets: Buckets
    candidates: tuple[Match, ...]
    matches: tuple[Match, ...]
    skipped_ids: tuple[str, ...]
    possible_pairs: int


def search_similar_news(
    texts: Mapping[str, str],
    *,
    k: int = 3,
    bands: int = 20,
    rows_per_band: int = 5,
    threshold: float = 0.5,
    seed: int = 42,
) -> SearchResult:
    """Firma los textos y calcula Jaccard exacto una vez por pareja candidata."""
    if type(k) is not int or k < 1:
        raise ValueError("El tamaño del shingle debe ser un entero positivo.")
    if not 0 <= threshold <= 1:
        raise ValueError("El umbral de Jaccard debe estar entre 0 y 1.")

    validate_config(bands, rows_per_band)
    minhasher = MinHasher(num_hashes=bands * rows_per_band, seed=seed)
    shingles = {}
    skipped = []
    for news_id, text in texts.items():
        features = get_shingles(text, k)
        if features:
            shingles[news_id] = features
        else:
            skipped.append(news_id)

    signatures = {
        news_id: minhasher.signature(features)
        for news_id, features in shingles.items()
    }
    buckets = build_buckets(signatures, bands, rows_per_band)
    candidates = [
        Match((left, right), jaccard(shingles[left], shingles[right]), tuple(band_ids))
        for (left, right), band_ids in candidate_bands(buckets).items()
    ]
    candidates.sort(key=lambda match: (-match.similarity, match.pair))
    return SearchResult(
        shingles=shingles,
        signatures=signatures,
        buckets=buckets,
        candidates=tuple(candidates),
        matches=tuple(match for match in candidates if match.similarity >= threshold),
        skipped_ids=tuple(sorted(skipped)),
        possible_pairs=comb(len(texts), 2),
    )
