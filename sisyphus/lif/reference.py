"""Run an abstract population or the matched ring sweep."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import numpy as np
from .abstract import Parameters, simulate
from .network import edges
from .analysis import collective, figure


def run(p, folder, plot=True):
    data = simulate(p)
    metrics, stats = collective(
        data["time"],
        data["spikes"],
        edges(p.n, p.topology, p.columns, radius=p.radius),
        p.delay + 2 * p.dt,
    )
    if plot:
        folder.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(folder / "population.npz", **data, **metrics)
        (folder / "summary.json").write_text(
            json.dumps(dict(parameters=asdict(p), **stats), indent=2)
        )
        figure(
            data["time"],
            data["spikes"],
            data["voltage"],
            "Instability",
            metrics,
            f"{p.n} sites  /  {p.topology}     ·     coupling {p.strength:g}     ·     delay {p.delay:g} s",
            folder / "population.png",
        )
    return dict(
        strength=p.strength,
        delay=p.delay,
        order=stats["mean_order"],
        adjacent=stats["mean_adjacent_cos"],
        events=int(data["spikes"].sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--sweep", action="store_true", help="Use the fixed 20-condition ring sweep"
    )
    for name, value in asdict(Parameters()).items():
        parser.add_argument("--" + name, default=value, type=int if value is None else type(value))
    args = vars(parser.parse_args())
    folder = args.pop("folder")
    sweep = args.pop("sweep")
    p = Parameters(**args)
    if not sweep:
        print(run(p, folder))
        return
    folder.mkdir(parents=True, exist_ok=False)
    rows = []
    for w in (0.0, 0.05, 0.15, 0.35, 0.55):
        for d in (0.02, 0.12, 0.28, 0.46):
            rows.append(
                run(
                    replace(p, strength=w, delay=d),
                    folder / f"{w:g}-{d:g}",
                    (w, d) in {(0.0, 0.02), (0.15, 0.12), (0.35, 0.02), (0.35, 0.46)},
                )
            )
    (folder / "sweep.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
