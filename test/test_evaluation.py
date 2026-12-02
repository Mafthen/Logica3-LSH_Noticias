import pytest
from src.evaluation import brute_force, quality_metrics, run_experiment

TEXTS = {"A": "la nube permite alquilar recursos", "B": "la nube permite alquilar recursos", "C": "el perro juega con su pelota", "D": "hola"}


def test_brute_force():
    reference, valid = brute_force(TEXTS)
    assert reference == {("A", "B")}
    assert valid == {"A", "B", "C"}


def test_metrics():
    metrics = quality_metrics({("A", "B"), ("A", "C")}, {("A", "B"), ("B", "C")}, 3)
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (1, 1, 1)
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0.5
    assert metrics["reduction"] == pytest.approx(1 / 3)


def test_empty_metrics():
    m = quality_metrics(set(), set(), 3)
    assert m["precision"] is m["recall"] is m["f1"] is None
    assert m["reduction"] == 1.0


def test_experiment():
    result = run_experiment(TEXTS, repeats=1, known_pairs=[("B", "A"), ("A", "D")])
    assert (result["n"], result["excluded"], result["total_pairs"], result["reference_count"]) == (3, 1, 3, 1)
    assert result["known_count"] == 1
    assert len(result["results"]) == 4
    for row in result["results"][1:]:
        assert row["verified"] == row["candidates"] == row["known_found"] == 1
        assert row["recall"] == 1.0
        assert row["total_ms"] >= 0


def test_no_reference():
    result = run_experiment({"A": "rojo azul verde", "B": "sol luna cielo"}, repeats=1)
    assert result["reference_count"] == 0
    assert all(row["recall"] is None for row in result["results"])


def test_invalid_parameters():
    for kwargs in ({"k": 0}, {"threshold": 0}, {"repeats": 0}):
        with pytest.raises(ValueError):
            run_experiment(TEXTS, **kwargs)
    with pytest.raises(ValueError):
        run_experiment({"A": "hola"})
