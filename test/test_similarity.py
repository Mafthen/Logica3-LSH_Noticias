
import pytest

from src.preprocessing import get_shingles
from src.similarity import jaccard


def test_b1():

    a = {"a", "b", "c", "d"}
    b = {"c", "d", "e", "f"}

    assert jaccard(a, b) == pytest.approx(1 / 3)


def test_b2():

    a = get_shingles(
        "la nube permite alquilar recursos por demanda",
        3
    )

    b = get_shingles(
        "la nube permite rentar recursos por demanda",
        3
    )

    assert len(a) == len(b) == 5

    assert jaccard(a, b) == pytest.approx(0.25)


def test_identical():

    assert jaccard(
        {"a", "b"}, {"a", "b"}
    ) == 1.0


def test_disjoint():

    assert jaccard(
        {"a"}, {"b"}
    ) == 0.0


def test_empty():

    assert jaccard(set(), set()) == 0.0

    assert jaccard(set(), {"a"}) == 0.0

    assert jaccard({"a"}, set()) == 0.0


def test_symmetry():

    a = {"a", "b", "c"}
    b = {"b", "c"}

    assert jaccard(a, b) == jaccard(b, a)
