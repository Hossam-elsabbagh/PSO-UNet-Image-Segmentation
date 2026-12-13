"""Reproduce the equal-query synthetic comparison without loading model code."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from enhanced.optimizers import optimize


SEARCH_SEEDS = (42, 137, 271)
CHECK_SEEDS = (619, 823, 991)
POPULATION = 6
BUDGET = 60


def sphere(point):
    return -float(np.sum((point - np.array([.22, .51, .79])) ** 2))


def rastrigin(point):
    coordinates = 10.24 * (point - .5)
    return -float(np.sum(coordinates ** 2 + 10 * (1 - np.cos(2 * np.pi * coordinates))))


OBJECTIVES = {"shifted_sphere": sphere, "rastrigin": rastrigin}


def aggregate(rows):
    for method in dict.fromkeys(row["method"] for row in rows):
        method_rows = [row for row in rows if row["method"] == method]
        variants = tuple(dict.fromkeys(row["variant"] for row in method_rows))
        means = {
            (split, variant, objective): float(np.mean([
                row["regret"] for row in method_rows
                if (row["split"], row["variant"], row["objective"]) == (split, variant, objective)
            ]))
            for split in ("selection", "check")
            for variant in variants
            for objective in OBJECTIVES
        }
        selected = min(variants, key=lambda variant: sum(
            means["selection", variant, objective]
            / max(means["selection", "default", objective], 1e-15)
            for objective in OBJECTIVES
        ))
        for variant in variants:
            for objective in OBJECTIVES:
                cohort = [row for row in method_rows
                          if row["variant"] == variant and row["objective"] == objective
                          and row["split"] == "check"]
                yield {
                    "method": method,
                    "variant": variant,
                    "selected_on_selection_seeds": variant == selected,
                    "objective": objective,
                    "selection_mean_regret": means["selection", variant, objective],
                    "check_mean_regret": means["check", variant, objective],
                    "check_sd_regret": float(np.std([row["regret"] for row in cohort], ddof=1)),
                    "check_mean_duplicates": float(np.mean([row["duplicates"] for row in cohort])),
                    "check_mean_query_spread": float(np.mean([row["query_spread"] for row in cohort])),
                }


def csv_write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(protocol_path, output):
    history_protocol = protocol_path.read_bytes()
    historical = json.loads(history_protocol)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "objectives": list(OBJECTIVES),
        "selection_seeds": SEARCH_SEEDS,
        "check_seeds": CHECK_SEEDS,
        "population": POPULATION,
        "budget": BUDGET,
        "numpy": np.__version__,
        "historical_protocol_sha256": hashlib.sha256(history_protocol).hexdigest(),
        "optimizer_source_sha256": hashlib.sha256(
            (Path(__file__).resolve().parent.parent / "src/optimizers.py").read_bytes()
        ).hexdigest(),
        "enhanced_optimizer_sha256": hashlib.sha256(
            Path(__file__).with_name("optimizers.py").read_bytes()
        ).hexdigest(),
        "selection_rule": "minimize sum of per-objective mean regret ratios to own default",
    }
    (output / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    rows = []
    with (output / "traces.jsonl").open("w", encoding="utf-8") as trace:
        for method, defaults in historical["defaults"].items():
            variants = {"default": defaults}
            if method != "RANDOM":
                variants.update({f"variant_{index}": defaults | controls
                                 for index, controls in enumerate(historical["broad"][method], 1)})
            if method == "ACO":
                variants["batch"] = defaults | {"archive_update": "batch"}
            for variant, settings in variants.items():
                for objective, score in OBJECTIVES.items():
                    for split, seeds in (("selection", SEARCH_SEEDS), ("check", CHECK_SEEDS)):
                        for seed in seeds:
                            result = optimize(method, score, seed=seed, budget=BUDGET,
                                              population=POPULATION, settings=settings)
                            queries = result["queries"]
                            points = np.asarray([query["point"] for query in queries])
                            row = {
                                "method": method, "variant": variant, "objective": objective,
                                "split": split, "seed": seed, "queries": len(queries),
                                "duplicates": len(queries) - len({tuple(point) for point in points}),
                                "query_spread": float(points.std(axis=0).mean()),
                                "initial_best_regret": -queries[POPULATION - 1]["best"],
                                "regret": -result["score"],
                            }
                            rows.append(row)
                            trace.write(json.dumps({
                                **row, "settings": settings, "trace": queries
                            }, allow_nan=False) + "\n")
    csv_write(output / "runs.csv", rows)
    csv_write(output / "summary.csv", list(aggregate(rows)))
    print(f"{len(rows)} synthetic runs, {sum(row['queries'] for row in rows)} queries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new output directory")
    parser.add_argument("--historical-protocol", type=Path,
                        default=Path("results/optimizer_campaign/protocol.json"))
    args = parser.parse_args()
    run(args.historical_protocol, args.output)


if __name__ == "__main__":
    main()
