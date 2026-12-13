"""Bounded continuous optimizers for a shared, maximized objective.

Each solver consumes exactly the requested number of queries. Initialization and
acceptance are method specific. All coordinates are repaired to the unit cube.
"""
import math

import numpy as np

DEFAULTS = {
    "PSO": dict(w=.7, c1=1.5, c2=1.5, vmax=.35, topology="global"),
    "GWO": dict(schedule=1., repair="clip"),
    "ACO": dict(q=.5, xi=.85),
    "ABC": dict(limit=5, phi=1., bias=1.),
    "FA": dict(beta=1., gamma=1., alpha=.2, decay=.95),
    "WOA": dict(schedule=1., spiral=1.),
    "BA": dict(fmin=0., fmax=2., loudness=.9, pulse=.5, alpha=.95, gamma=.9, local=.1),
    "CS": dict(discovery=.25, step=.05, levy=1.5),
    "GA": dict(tournament=3, crossover=.9, mutation=.3333, sigma=.12, blend=.2, elites=1),
    "DE": dict(f=.7, cr=.9, strategy="rand", dither=0.),
    "HS": dict(hmcr=.9, par=.3, bandwidth=.08, decay=1.),
    "RANDOM": {},
}
VARIANTS = {
    "PSO": "inertia PSO with clamped velocity",
    "GWO": "three-leader grey wolf with a linearly decreasing coefficient by default",
    "ACO": "continuous ACOR with a ranked Gaussian solution archive",
    "ABC": "employed and onlooker phases with abandonment scouts",
    "FA": "best brighter peer per firefly per sweep (one-peer variant)",
    "WOA": "encircling, random-whale search and logarithmic spiral",
    "BA": "frequency and velocity, local pulse walk and loudness acceptance",
    "CS": "Mantegna Levy flight, random nest competition and random abandonment",
    "GA": "real-coded generational tournament GA with BLX crossover and elitism",
    "DE": "DE/rand/1/bin or DE/best/1/bin",
    "HS": "continuous harmony memory and pitch adjustment",
    "RANDOM": "uniform random search in normalized space",
}
REFERENCES = {
    "PSO": "https://doi.org/10.1109/ICNN.1995.488968",
    "GWO": "https://doi.org/10.1016/j.advengsoft.2013.12.007",
    "ACO": "https://doi.org/10.1016/j.ejor.2006.06.046",
    "ABC": "https://doi.org/10.1007/s10898-007-9149-x",
    "FA": "https://doi.org/10.1007/978-3-642-04944-6_14",
    "WOA": "https://doi.org/10.1016/j.advengsoft.2016.01.008",
    "BA": "https://arxiv.org/abs/1004.4170",
    "CS": "https://arxiv.org/abs/1003.1594",
    "GA": "https://doi.org/10.7551/mitpress/1090.001.0001",
    "DE": "https://doi.org/10.1023/A:1008202821328",
    "HS": "https://doi.org/10.1177/003754970107600201",
}


def optimize(method, objective, *, seed, budget, population=6, settings=None):
    """Evaluate 3D points and return all queries, keeping global best independently."""
    if method not in DEFAULTS or not 4 <= population <= budget:
        raise ValueError("Use a supported method and 4 <= population <= budget")
    params = DEFAULTS[method] | (settings or {})
    rng = np.random.default_rng(seed)
    n = population
    history = []
    best = None
    best_score = -math.inf

    def evaluate(point):
        nonlocal best, best_score
        if params.get("repair") == "reflect":
            point = 1 - np.abs(1 - np.mod(point, 2))
        point = np.clip(point, 0, 1)
        val = float(objective(point))
        if not math.isfinite(val):
            raise ValueError("Objective must be finite")
        if val > best_score:
            best, best_score = point.copy(), val
        history.append({"point": point.tolist(), "score": val, "best": best_score})
        return point, val

    init = [evaluate(rng.random(3)) for _ in range(n)]
    x = np.array([point for point, _ in init])
    scores = np.array([score for _, score in init])
    velocity = np.zeros_like(x)
    personal, personal_scores = x.copy(), scores.copy()
    stalls = np.zeros(n, dtype=int)
    loud = np.full(n, params.get("loudness", 1.))
    pulse = np.zeros(n)
    iteration = 0

    def greedy(i, point):
        p, val = evaluate(point)
        if val > scores[i]:
            x[i], scores[i] = p, val
            stalls[i] = 0
        else:
            stalls[i] += 1

    def neighbor(i):
        j = rng.choice([j for j in range(n) if j != i])
        dim = rng.integers(3)
        p = x[i].copy()
        p[dim] += rng.uniform(-params["phi"], params["phi"]) * (x[i, dim] - x[j, dim])
        return p

    while len(history) < budget:
        t = (len(history) - n) / max(1, budget - n - 1)
        if method == "ABC":
            for i in range(n):
                if len(history) < budget:
                    greedy(i, neighbor(i))
            weights = np.maximum(scores - scores.min(), .001) ** params["bias"]
            for i in rng.choice(n, size=n, p=weights / weights.sum()):
                if len(history) < budget:
                    greedy(i, neighbor(i))
            for i in np.flatnonzero(stalls >= params["limit"]):
                if len(history) < budget:
                    x[i], scores[i] = evaluate(rng.random(3))
                    stalls[i] = 0
        elif method == "CS":
            beta = params["levy"]
            sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
                     (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
            remaining = budget - len(history)
            abandoning = min(n - 1, max(1, round(params["discovery"] * n)), remaining // 2)
            for i in rng.permutation(n)[:min(n, remaining - abandoning)]:
                flight = rng.normal(0, sigma, 3) / np.maximum(abs(rng.normal(size=3)), 1e-12) ** (1 / beta)
                greedy(rng.integers(n), x[i] + params["step"] * flight)
            for i in np.argsort(scores)[:abandoning]:
                x[i], scores[i] = evaluate(rng.random(3))
        elif method == "GA":
            ranking = np.argsort(-scores)
            children = [(x[i].copy(), scores[i]) for i in ranking[:params["elites"]]]

            def parent():
                ids = rng.choice(n, size=params["tournament"], replace=False)
                return x[ids[np.argmax(scores[ids])]]

            while len(children) < n and len(history) < budget:
                a, b = parent(), parent()
                mix = rng.uniform(-params["blend"], 1 + params["blend"], size=3)
                child = mix * a + (1 - mix) * b if rng.random() < params["crossover"] else a.copy()
                child += (rng.random(3) < params["mutation"]) * rng.normal(0, params["sigma"], 3)
                children.append(evaluate(child))
            if len(children) == n:
                x = np.array([p for p, _ in children])
                scores = np.array([v for _, v in children])
        else:
            previous = x.copy()
            previous_scores = scores.copy()
            leaders = previous[np.argsort(-scores)[:3]]
            for i in range(min(n, budget - len(history))):
                if method == "PSO":
                    if params["topology"] == "ring":
                        nearby = [(i - 1) % n, i, (i + 1) % n]
                        guide = personal[max(nearby, key=lambda j: personal_scores[j])]
                    else:
                        guide = best
                    velocity[i] = np.clip(
                        params["w"] * velocity[i] + params["c1"] * rng.random(3) * (personal[i] - x[i])
                        + params["c2"] * rng.random(3) * (guide - x[i]), -params["vmax"], params["vmax"])
                    proposed = x[i] + velocity[i]
                    x[i], scores[i] = evaluate(proposed)
                    velocity[i][proposed != x[i]] = 0.
                    if scores[i] > personal_scores[i]:
                        personal[i], personal_scores[i] = x[i].copy(), scores[i]
                elif method == "GWO":
                    a = 2 * (1 - t) ** params["schedule"]
                    gain = a * (2 * rng.random((3, 3)) - 1)
                    shrink = 2 * rng.random((3, 3))
                    point = np.mean(leaders - gain * abs(shrink * leaders - previous[i]), axis=0)
                    x[i], scores[i] = evaluate(point)
                elif method == "ACO":
                    ranked = x[np.argsort(-scores)]
                    weights = np.exp(-.5 * (np.arange(n) / (params["q"] * n)) ** 2)
                    indices = rng.choice(n, size=3, p=weights / weights.sum())
                    center = ranked[indices, np.arange(3)]
                    spread = params["xi"] * abs(ranked - center).sum(axis=0) / (n - 1)
                    greedy(int(np.argmin(scores)), rng.normal(center, np.maximum(spread, 1e-4)))
                elif method == "FA":
                    j = int(np.argmax(previous_scores))
                    delta = previous[j] - previous[i]
                    noise = params["alpha"] * params["decay"] ** iteration * (rng.random(3) - .5)
                    point = previous[i] + params["beta"] * np.exp(-params["gamma"] * (delta @ delta)) * delta + noise
                    x[i], scores[i] = evaluate(point)
                elif method == "WOA":
                    a = 2 * (1 - t) ** params["schedule"]
                    gain = a * rng.uniform(-1, 1)
                    if rng.random() < .5:
                        guide = best if abs(gain) < 1 else previous[rng.integers(n)]
                        point = guide - gain * abs(2 * rng.random() * guide - previous[i])
                    else:
                        l = rng.uniform(-1, 1)
                        point = best + abs(best - previous[i]) * np.exp(params["spiral"] * l) * np.cos(2 * np.pi * l)
                    x[i], scores[i] = evaluate(point)
                elif method == "BA":
                    freq = rng.uniform(params["fmin"], params["fmax"])
                    velocity[i] += (x[i] - best) * freq
                    point = x[i] + velocity[i]
                    if rng.random() > pulse[i]:
                        point = best + params["local"] * loud.mean() * rng.uniform(-1, 1, 3)
                    p, val = evaluate(point)
                    if val > scores[i] and rng.random() < loud[i]:
                        x[i], scores[i] = p, val
                        loud[i] *= params["alpha"]
                        pulse[i] = params["pulse"] * (1 - np.exp(-params["gamma"] * (iteration + 1)))
                elif method == "DE":
                    ids = rng.choice([k for k in range(n) if k != i], 3, replace=False)
                    a, b, c = previous[ids]
                    base = a if params["strategy"] == "rand" else leaders[0]
                    weight = params["f"] + rng.uniform(-params["dither"], params["dither"])
                    crossover = rng.random(3) < params["cr"]
                    crossover[rng.integers(3)] = True
                    greedy(i, np.where(crossover, base + weight * (b - c), previous[i]))
                elif method == "HS":
                    use_memory = rng.random(3) < params["hmcr"]
                    pitch = rng.random(3) < params["par"]
                    memory = x[rng.integers(n, size=3), np.arange(3)]
                    bandwidth = params["bandwidth"] * params["decay"] ** iteration
                    point = np.where(use_memory, memory + pitch * rng.uniform(-bandwidth, bandwidth, 3), rng.random(3))
                    greedy(int(np.argmin(scores)), point)
                else:
                    evaluate(rng.random(3))
        iteration += 1
    return {"point": best.tolist(), "score": best_score, "queries": history}
