
import pytest

from src.lsh import (
    split_bands,
    build_buckets,
    candidate_bands,
    candidate_pairs,
    candidate_probability,
    approximate_threshold
)


def test_split_bands():

    signature = (1, 2, 3, 4, 5, 6)

    assert split_bands(
        signature, 3, 2
    ) == [(1, 2), (3, 4), (5, 6)]


def test_buckets():

    signatures = {
        "A": (1, 2, 3, 4),
        "B": (1, 2, 5, 6)
    }

    buckets = build_buckets(
        signatures, 2, 2
    )

    assert buckets[(0, (1, 2))] == ["A", "B"]

    assert buckets[(1, (3, 4))] == ["A"]


def test_candidates():

    signatures = {
        "A": (1, 2, 3, 4),
        "B": (1, 2, 5, 6),
        "C": (8, 9, 5, 6),
        "D": (10, 11, 12, 13)
    }

    buckets = build_buckets(
        signatures, 2, 2
    )

    assert candidate_pairs(buckets) == {
        ("A", "B"),
        ("B", "C")
    }


def test_no_cross_band_collision():

    signatures = {
        "A": (1, 2, 3, 4),
        "B": (3, 4, 1, 2)
    }

    buckets = build_buckets(
        signatures, 2, 2
    )

    assert candidate_pairs(buckets) == set()


def test_deduplication():

    signatures = {
        "B": (1, 2, 3, 4),
        "A": (1, 2, 3, 4)
    }

    buckets = build_buckets(
        signatures, 2, 2
    )

    assert candidate_pairs(buckets) == {
        ("A", "B")
    }
    assert candidate_bands(buckets) == {("A", "B"): [0, 1]}


def test_b3():
    assert len(split_bands(tuple(range(100)), 20, 5)) == 20

    assert approximate_threshold(
        20, 5
    ) == pytest.approx(
        0.549, abs=0.001
    )

    assert candidate_probability(
        0.8, 20, 5
    ) == pytest.approx(
        0.99964, abs=0.00001
    )


def test_probability_limits():

    assert candidate_probability(
        0, 20, 5
    ) == 0

    assert candidate_probability(
        1, 20, 5
    ) == 1


def test_invalid_config():

    with pytest.raises(ValueError):
        split_bands((1, 2, 3), 2, 2)

    with pytest.raises(ValueError):
        build_buckets({}, 0, 2)

    with pytest.raises(ValueError):
        approximate_threshold(20, 0)

    with pytest.raises(ValueError):
        candidate_probability(1.1, 20, 5)
    with pytest.raises(ValueError):
        build_buckets({}, True, 2)


def test_empty_index():

    buckets = build_buckets({}, 20, 5)

    assert candidate_pairs(buckets) == set()
