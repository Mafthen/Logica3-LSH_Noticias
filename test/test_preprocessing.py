
import pytest

from src.preprocessing import (
    normalize_text,
    tokenize,
    shingle_windows,
    get_shingles
)


def test_normalization():

    assert normalize_text(
        "¡Hola, MUNDO!  Año 2026."
    ) == "hola mundo año 2026"

    assert normalize_text("cafe\u0301") == "café"


def test_tokenization():

    assert tokenize("La nube permite.") == [
        "la", "nube", "permite"
    ]


def test_b2_shingles():

    text_a = (
        "la nube permite alquilar recursos por demanda"
    )

    text_b = (
        "la nube permite rentar recursos por demanda"
    )

    a = get_shingles(text_a, 3)
    b = get_shingles(text_b, 3)

    assert len(a) == len(b) == 5

    assert a & b == {
        ("la", "nube", "permite"),
        ("recursos", "por", "demanda")
    }

    assert len(a | b) == 8


def test_repeated_shingles():

    assert len(
        shingle_windows("hola hola hola", 2)
    ) == 2

    assert get_shingles(
        "hola hola hola", 2
    ) == {("hola", "hola")}


def test_empty_or_short():

    assert get_shingles("") == set()

    assert get_shingles(
        "dos palabras", 3
    ) == set()


def test_invalid_k():

    with pytest.raises(ValueError):
        get_shingles("hola mundo", 0)
