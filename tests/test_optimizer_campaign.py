import numpy as np
import pytest

from src.optimizers import DEFAULTS, optimize


@pytest.mark.parametrize("method", DEFAULTS)
def test_exact_budget_and_reproducible_bounded_queries(method):
    center = np.array([.2, .4, .7])

    def objective(point):
        assert np.isfinite(point).all() and ((0 <= point) & (point <= 1)).all()
        return 1 - np.mean((point - center) ** 2)

    first = optimize(method, objective, seed=523, budget=47)
    second = optimize(method, objective, seed=523, budget=47)
    assert first == second
    assert len(first["queries"]) == 47
    scores = [q["best"] for q in first["queries"]]
    assert scores == sorted(scores)
    assert first["score"] == pytest.approx(objective(np.asarray(first["point"])))
    assert first["score"] >= .92
