"""A registered-shape CPU timing projection without scientific fitting readouts."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from cls_tutorial.device import configure
from cls_tutorial.dpc import design
from cls_tutorial.measurements import replace_response
from cls_tutorial.mechanisms import replace_anchor
from cls_tutorial.plant import make_plant
from cls_tutorial.recipe import Recipe
from cls_tutorial.surrogate import fit_surrogate

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ladder", type=Path, default=Path(__file__).with_name("ladder.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    target = configure()
    plant = make_plant()
    rng = np.random.default_rng(215)
    q, a, y = [rng.normal(size=(10000, width)) for width in (64, 3, 64)]
    timing_data = SimpleNamespace(q=q, a=a, y=q + 0.002 * y)
    initials = plant.initials(90901)
    profiles = []
    specification = json.loads(args.ladder.read_text())
    for candidate in specification["recipes"]:
        recipe = Recipe(**candidate)
        t = perf_counter()
        model = fit_surrogate(plant, timing_data, 44901, recipe, timing_epochs=3)
        train_seconds = perf_counter() - t
        record = {
            "name": recipe.name, "three_epoch_seconds": train_seconds, "backend": str(target),
            "train_pair_500_projection": train_seconds * 1000 / 3,
        }
        total = record["train_pair_500_projection"] + 55
        if total <= 840:
            for key, map_ in (
                ("same", model),
                ("response", replace_response(model, plant.K_old, plant.B)),
                ("anchor", replace_anchor(model, plant)),
            ):
                t = perf_counter()
                result = design(map_, plant, initials, 44902, steps=32)
                record[key + "_32_seconds"] = perf_counter() - t
                record[key + "_status"] = result.status
            total += (
                2 * record["same_32_seconds"] + 2 * record["response_32_seconds"] + record["anchor_32_seconds"]
            ) * 1000 / 32
        record["forecast_seconds"] = total
        record["budget_candidate"] = total <= 840 and all(
            record.get(key + "_status") == "complete" for key in ("same", "response", "anchor")
        )
        profiles.append(record)
        args.output.write_text(json.dumps(profiles, indent=2) + "\n")
        print(record, flush=True)


if __name__ == "__main__":
    main()
