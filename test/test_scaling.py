import pytest
from src.scaling import build_scaled_corpus, run_scaling_experiment

BASE = {
    f"N{i}": " ".join(f"palabra{i}x{j} otra{i}x{j} mas{i}x{j} fin{i}x{j}." for j in range(3))
    for i in range(6)
}


def test_smaller_than_base_takes_first_items():
    assert list(build_scaled_corpus(BASE, 2)) == ["N0", "N1"]


def test_exact_size_unique_and_base_preserved():
    corpus = build_scaled_corpus(BASE, 40)
    assert len(corpus) == 40
    assert len(set(corpus.values())) == 40
    assert all(corpus[key] == text for key, text in BASE.items())


def test_deterministic_and_nested():
    small = build_scaled_corpus(BASE, 20)
    large = build_scaled_corpus(BASE, 40)
    assert large == build_scaled_corpus(BASE, 40)
    assert all(large[key] == text for key, text in small.items())


def test_invalid_parameters():
    with pytest.raises(ValueError):
        build_scaled_corpus(BASE, 0)
    with pytest.raises(ValueError):
        build_scaled_corpus({"A": "una sola oracion."}, 5)
    with pytest.raises(ValueError):
        run_scaling_experiment(BASE, sizes=[])


def test_scaling_experiment_rows():
    rows = run_scaling_experiment(BASE, sizes=[6, 30])
    assert len(rows) == 8
    assert {row["n"] for row in rows} == {6, 30}
    assert [row["total_pairs"] for row in rows if row["method"] == "Fuerza bruta"] == [15, 435]
    for row in rows:
        assert row["total_ms"] >= 0 and row["speedup"] > 0
        assert row["recall"] is None or 0 <= row["recall"] <= 1
