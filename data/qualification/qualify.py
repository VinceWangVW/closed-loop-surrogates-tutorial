"""Try the timing-eligible portion of the preordered ladder on solver data only."""

from argparse import ArgumentParser
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from cls_tutorial import experiment as ex
from cls_tutorial.recipe import Recipe

def main():
    inputs = Path(__file__).parent
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ladder", type=Path, default=inputs / "ladder.json")
    parser.add_argument("--profile", type=Path, default=inputs / "synthetic_profile.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    ladder = json.loads(args.ladder.read_text())["recipes"]
    profile = {r["name"]: r for r in json.loads(args.profile.read_text())}
    backend = ex.configure_cpu()
    reference_start = perf_counter()
    sc = ex.scenario(evaluation_seed=35101)
    reference_seconds = perf_counter() - reference_start
    now = lambda: datetime.now(timezone.utc).isoformat()
    receipt = {
        "begin_utc": now(), "fidelity_list": ladder, "device": str(backend),
        "profiles_sha256": sha256(args.profile.read_bytes()).hexdigest(),
        "truth_cost": sc.reference.cost, "truth_reference_trials": sc.reference_trials,
        "reference_seconds": reference_seconds, "seeds": [2027, 2028, 2029], "attempts": [],
        "selected": None,
    }


    def save():
        temp = out.with_suffix(".tmp")
        temp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        temp.replace(out)


    save()
    for candidate in ladder:
        estimated = profile[candidate["name"]]
        if not estimated["budget_candidate"]:
            continue
        recipe = Recipe(**candidate)
        attempt = {"recipe": asdict(recipe), "trials": [], "passed": False}
        receipt["attempts"].append(attempt)
        for seed in receipt["seeds"]:
            t = perf_counter()
            fitted = ex.learn(sc, None, seed, *ex.solver_data(sc.plant, seed), recipe=recipe)
            learn_sec = perf_counter() - t
            t = perf_counter()
            designed = ex.fit_policy(sc, fitted, fitted.model, steps=ex.WALKTHROUGH_STEPS)
            design_sec = perf_counter() - t
            row = {
                "seed": seed, "split_seeds": [fitted.training.seed, fitted.validation.seed],
                "initialization_seed": ex.stream(seed, 2), "optimizer_seed": ex.stream(seed, 3),
                "c": fitted.c, "one_step": fitted.error, "J": designed.truth.cost,
                "guarded": int(designed.truth.diverged_rows.sum()), "status": designed.fit.status,
                "outcome": designed.classification, "learn_seconds": learn_sec, "design_seconds": design_sec,
            }
            row["passed"] = (
                row["status"] == "complete" and row["outcome"] == "near-optimal" and row["guarded"] == 0
                and row["c"] is not None and 0.8 <= row["c"] <= 1.2
            )
            attempt["trials"].append(row)
            save()
            print({"candidate": recipe.name, **row}, flush=True)
            if not row["passed"]:
                attempt["disposition"] = "Scientific rule fails even if remaining seeds pass"
                break
        if all(row["passed"] for row in attempt["trials"]) and len(attempt["trials"]) == 3:
            limit = 2 * max(t["learn_seconds"] for t in attempt["trials"])
            limit += 2 * max(t["design_seconds"] for t in attempt["trials"])
            limit += (2 * estimated["response_32_seconds"] + estimated["anchor_32_seconds"]) * 1000 / 32 + 55
            attempt["qualification_forecast_seconds"] = limit
            if limit <= 855:
                attempt["passed"] = True
                receipt["selected"] = asdict(recipe)
                break
            attempt["disposition"] = "Solver timings exceed runtime screen"
        save()
    receipt["end_utc"] = now()
    save()
    assert receipt["selected"] is not None, "No ladder candidate passed"


if __name__ == "__main__":
    main()
