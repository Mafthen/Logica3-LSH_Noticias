
import pytest

from src.minhash import (
    MinHasher,
    estimate_similarity
)

from src.preprocessing import get_shingles
from src.similarity import jaccard


def test_signature_length():

    shingles = get_shingles(
        "la nube permite alquilar recursos"
    )

    hasher = MinHasher(100)

    assert len(
        hasher.signature(shingles)
    ) == 100


def test_reproducibility():

    shingles = get_shingles(
        "la nube permite alquilar recursos"
    )

    hasher_a = MinHasher(100, 42)
    hasher_b = MinHasher(100, 42)

    assert (
        hasher_a.signature(shingles)
        == hasher_b.signature(shingles)
    )


def test_identical():

    hasher = MinHasher()

    shingles = get_shingles(
        "la nube permite alquilar recursos"
    )

    signature = hasher.signature(shingles)

    assert estimate_similarity(
        signature, signature
    ) == 1.0


def test_disjoint():

    hasher = MinHasher()

    a = hasher.signature({
        ("perro",),
        ("gato",)
    })

    b = hasher.signature({
        ("sol",),
        ("luna",)
    })

    assert estimate_similarity(a, b) == 0.0


def test_approximation_b2():

    a = get_shingles(
        "la nube permite alquilar recursos por demanda"
    )

    b = get_shingles(
        "la nube permite rentar recursos por demanda"
    )

    hasher = MinHasher(1000, 42)

    estimated = estimate_similarity(
        hasher.signature(a),
        hasher.signature(b)
    )

    assert estimated == pytest.approx(
        jaccard(a, b),
        abs=0.08
    )


def test_hash_values():

    hasher = MinHasher(5)

    shingles = get_shingles(
        "la universidad anunció nuevas becas"
    )

    signature = hasher.signature(shingles)

    for i in range(5):

        values = hasher.hash_values(
            shingles, i
        )

        assert signature[i] == min(
            value
            for _, value in values
        )


def test_invalid_inputs():

    with pytest.raises(ValueError):
        MinHasher(0)

    with pytest.raises(ValueError):
        MinHasher().signature(set())

    with pytest.raises(ValueError):
        estimate_similarity((1, 2), (1,))

    with pytest.raises(ValueError):
        estimate_similarity((), ())

    with pytest.raises(ValueError):
        MinHasher(5).hash_values(
            {("hola",)}, 5
        )
