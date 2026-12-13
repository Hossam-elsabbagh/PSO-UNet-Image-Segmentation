import numpy as np
import pytest

from enhanced import optimizers
from src.optimizers import DEFAULTS, optimize as historical_optimize


@pytest.mark.parametrize("method", DEFAULTS)
def test_default_queries_match_archive(method):
    def score(point):
        assert np.isfinite(point).all()
        assert ((0 <= point) & (point <= 1)).all()
        return -np.sum((point - [.2, .4, .7]) ** 2)

    result = optimizers.optimize(method, score, seed=42, budget=23)
    assert result == historical_optimize(method, score, seed=42, budget=23)
    assert len(result["queries"]) == 23
    assert result["score"] == max(row["score"] for row in result["queries"])
    assert result["score"] == score(np.asarray(result["point"]))


@pytest.mark.parametrize(
    ("method", "settings", "message"),
    [
        ("GA", {"elites": 6}, "elites"),
        ("GA", {"tournament": 7}, "tournament"),
        ("GA", {"elites": -1}, "elites"),
        ("ACO", {"q": 0}, "ACO q"),
        ("ACO", {"q": float("nan")}, "ACO q"),
        ("ACO", {"xi": -1}, "ACO xi"),
        ("PSO", {"toplogy": "ring"}, "Unknown"),
    ],
)
def test_invalid_settings_fail_before_search(monkeypatch, method, settings, message):
    def unexpected(*args, **kwargs):
        pytest.fail("The legacy optimizer received invalid settings")

    monkeypatch.setattr(optimizers, "_historical_optimize", unexpected)
    with pytest.raises(ValueError, match=message):
        optimizers.optimize(method, lambda _: 0, seed=42, budget=20, settings=settings)


def test_batch_acor_uses_one_archive_center_per_ant_and_exact_budget():
    seed = 42
    population = 4
    rng = np.random.default_rng(seed)
    initial = rng.random((population, 3))

    def score(point):
        return -np.sum((point - [.2, .4, .7]) ** 2)

    archive = initial[np.argsort([-score(point) for point in initial])]
    weights = np.exp(-0.5 * (np.arange(population) / (0.5 * population)) ** 2)
    expected = []
    for _ in range(3):
        center = archive[rng.choice(population, p=weights / weights.sum())]
        spread = 0.85 * np.abs(archive - center).sum(axis=0) / (population - 1)
        expected.append(np.clip(rng.normal(center, spread), 0, 1))

    result = optimizers.optimize("ACO", score, seed=seed, budget=7, population=population,
                                 settings={"archive_update": "batch"})
    observed = np.array([row["point"] for row in result["queries"][population:]])
    np.testing.assert_array_equal(observed, expected)
    assert len(result["queries"]) == 7
    assert result["score"] == max(row["score"] for row in result["queries"])
    assert result["score"] == score(np.asarray(result["point"]))
