"""Validation entry point for the bounded historical optimizers."""
from math import isfinite
from numbers import Integral, Real

import numpy as np

from src.optimizers import DEFAULTS
from src.optimizers import optimize as _historical_optimize


def _batch_acor(objective, *, seed, budget, population, params):
    """Rank the archive once per ant batch and update it after all new evaluations."""
    rng = np.random.default_rng(seed)
    queries = []
    best = None
    best_score = -float("inf")
    with np.errstate(over="ignore"):
        weights = np.exp(-.5 * (np.arange(population) / (params["q"] * population)) ** 2)
    probabilities = weights / weights.sum()

    def evaluate(point):
        nonlocal best, best_score
        if params.get("repair") == "reflect":
            point = 1 - np.abs(1 - np.mod(point, 2))
        point = np.clip(point, 0, 1)
        if not np.isfinite(point).all():
            raise ValueError("ACO proposed a nonfinite point")
        score = float(objective(point))
        if not isfinite(score):
            raise ValueError("Objective must be finite")
        if score > best_score:
            best, best_score = point.tolist(), score
        queries.append({"point": point.tolist(), "score": score, "best": best_score})
        return point, score

    archive = [evaluate(point) for point in rng.random((population, 3))]
    archive.sort(key=lambda entry: -entry[1])
    while len(queries) < budget:
        ranked = np.array([point for point, _ in archive])
        batch = []
        for _ in range(min(population, budget - len(queries))):
            center = ranked[rng.choice(population, p=probabilities)]
            spread = params["xi"] * np.abs(ranked - center).sum(axis=0) / (population - 1)
            batch.append(evaluate(rng.normal(center, np.maximum(spread, 1e-4))))
        archive = sorted(archive + batch, key=lambda entry: -entry[1])[:population]
    return {"point": best, "score": best_score, "queries": queries}


def optimize(method, objective, *, seed, budget, population=6, settings=None):
    """Maximize a finite objective under the historical three-dimensional search."""
    if method not in DEFAULTS:
        raise ValueError(f"Unknown optimizer {method!r}")
    if (not isinstance(population, Integral) or not isinstance(budget, Integral)
            or not 4 <= population <= budget):
        raise ValueError("Require integer population and budget with 4 <= population <= budget")
    overrides = {} if settings is None else dict(settings)
    allowed = DEFAULTS[method].keys() | {"repair"}
    if method == "ACO":
        allowed.add("archive_update")
    unknown = overrides.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown {method} settings: {', '.join(sorted(unknown))}")
    params = DEFAULTS[method] | overrides
    if params.get("repair", "clip") not in {"clip", "reflect"}:
        raise ValueError("Repair must be clip or reflect")
    for key, value in params.items():
        if isinstance(DEFAULTS[method].get(key), Real):
            if not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{method} {key} must be finite and numeric")
    if method == "GA":
        elites, tournament = params["elites"], params["tournament"]
        if not isinstance(elites, Integral) or not 0 <= elites < population:
            raise ValueError("GA elites must be an integer in [0, population)")
        if not isinstance(tournament, Integral) or not 1 <= tournament <= population:
            raise ValueError("GA tournament must be an integer in [1, population]")
    if method == "ACO":
        if params["q"] <= 0:
            raise ValueError("ACO q must be positive")
        if params["xi"] < 0:
            raise ValueError("ACO xi must be nonnegative")
        update = params.get("archive_update", "online")
        if update == "batch":
            return _batch_acor(objective, seed=seed, budget=budget, population=population, params=params)
        if update != "online":
            raise ValueError("ACO archive_update must be online or batch")
        overrides.pop("archive_update", None)
    return _historical_optimize(
        method, objective, seed=seed, budget=budget, population=population, settings=overrides
    )
