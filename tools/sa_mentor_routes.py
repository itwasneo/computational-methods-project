"""Plot independently checked best/worst single-start NN tours from a pilot shard."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tsp_hpc.analysis import read_shards
from tsp_hpc.problem.instances import load_instance
from tsp_hpc.problem.objective import edge_cost, validate_solution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("instance", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    instance = load_instance(args.instance).instance
    data = read_shards([args.shard])
    if data.diagnostics:
        raise ValueError(f"shard has diagnostics: {data.diagnostics}")
    candidates = []
    for row in data.trials.itertuples():
        if not row.usable or row.algorithm != "nn" or row.instance_id != instance.instance_id:
            continue
        trial = data.trial(row.attempt_id)
        starts = trial["requested_plan"]["search"]["budget"]["start_cities"]
        if len(starts) != 1:
            continue
        result = trial["result"]
        tour = np.array(result["best_tour"], dtype=np.int64)
        cost = validate_solution(instance, tour, result["best_cost"])
        candidates.append((cost, starts[0], tour))
    if len(candidates) != instance.n_cities or len({entry[1] for entry in candidates}) != instance.n_cities:
        raise ValueError("expected exactly one usable run for every NN start")
    candidates.sort(key=lambda entry: (entry[0], entry[1]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for axis, title, (cost, start, tour) in zip(axes, ("Best NN start", "Worst NN start"),
                                                (candidates[0], candidates[-1])):
        coords = instance.coordinates
        path = coords[tour]
        axis.plot(path[:, 0], path[:, 1], "-o", label="visited edges")
        axis.plot(path[[-1, 0], 0], path[[-1, 0], 1], "--", color="crimson", label="closing edge")
        for city, (x, y) in enumerate(coords):
            axis.annotate(str(city), (x, y), xytext=(3, 3), textcoords="offset points")
        closing = edge_cost(instance, int(tour[-1]), int(tour[0]))
        axis.set_title(f"{title}: {start}, cost {cost:.6f}\nclosing edge {closing:.6f}")
        axis.set_aspect("equal", adjustable="datalim")
        axis.legend()
        print(f"{title}: start={start}, cost={cost:.9f}, closing_edge={closing:.9f}, tour={tour.tolist()}")
    with args.output.open("xb") as output:
        fig.savefig(output, format="png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
