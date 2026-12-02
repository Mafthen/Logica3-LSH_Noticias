import csv
from pathlib import Path

import pytest

from src.preprocessing import get_shingles
from src.search import search_similar_news
from src.similarity import jaccard


DATA = Path(__file__).resolve().parents[1] / "data"


def read_texts(filename):
    with (DATA / filename).open(encoding="utf-8-sig", newline="") as source:
        return {row["id"]: row["text"] for row in csv.DictReader(source)}


def test_exact_verification_runs_once_per_candidate_and_includes_threshold(monkeypatch):
    calls = []

    def record_jaccard(left, right):
        calls.append((left, right))
        return jaccard(left, right)

    monkeypatch.setattr("src.search.jaccard", record_jaccard)
    texts = {"Z": "rojo azul", "A": "Rojo, azul", "B": "rojo verde", "X": "cielo"}
    result = search_similar_news(texts, k=1, bands=20, rows_per_band=1, threshold=1.0)

    assert result.possible_pairs == 6
    assert len(calls) == len(result.candidates) == 3
    assert len({(frozenset(a), frozenset(b)) for a, b in calls}) == 3
    assert [match.pair for match in result.candidates] == [("A", "Z"), ("A", "B"), ("B", "Z")]
    assert [match.similarity for match in result.candidates] == pytest.approx([1, 1 / 3, 1 / 3])
    assert [match.pair for match in result.matches] == [("A", "Z")]
    assert len(result.matches[0].bands) == 20


def test_empty_and_short_texts_are_not_signed():
    result = search_similar_news({"short": "uno", "empty": ""}, k=2, bands=2, rows_per_band=2)

    assert result.skipped_ids == ("empty", "short")
    assert result.signatures == {}
    assert result.candidates == result.matches == ()
    assert result.possible_pairs == 1
    assert search_similar_news({}).possible_pairs == 0


@pytest.mark.parametrize("options", [{"k": 0}, {"threshold": -0.1}, {"threshold": float("nan")}])
def test_invalid_search_parameters_are_rejected_even_for_empty_input(options):
    with pytest.raises(ValueError):
        search_similar_news({}, **options)


def test_six_demo_news_use_the_same_pipeline_as_the_search():
    texts = read_texts("demo_news.csv")
    result = search_similar_news(texts, bands=5, rows_per_band=3)

    assert len(texts) == len(result.signatures) == 6
    assert result.possible_pairs == 15
    assert all(len(signature) == 15 for signature in result.signatures.values())
    assert [match.pair for match in result.candidates] == [("N001", "N002"), ("N006", "N008")]


def test_mass_search_runs_on_the_repository_corpus():
    texts = read_texts("news.csv")
    result = search_similar_news(texts)

    assert len(result.signatures) == len(texts) == 150
    assert result.possible_pairs == 11175
    assert len(result.candidates) == 219
    assert len(result.matches) == 192
    features = {news_id: get_shingles(text) for news_id, text in texts.items()}
    for match in result.candidates:
        left, right = match.pair
        assert match.similarity == jaccard(features[left], features[right])
        assert (match in result.matches) == (match.similarity >= 0.5)
