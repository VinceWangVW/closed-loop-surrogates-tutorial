"""Confirm the closest borderline candidate with full solver-only work units."""

from argparse import ArgumentParser
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from cls_tutorial import experiment as ex
from cls_tutorial.mechanisms import replace_anchor
from cls_tutorial.recipe import Recipe


def timed(call, *args, **kwargs):
    start = perf_counter()
    result = call(*args, **kwargs)
    return result, perf_counter() - start


def now():
    return datetime.now(timezone.utc).isoformat()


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
    recipe = Recipe(**next(row for row in ladder if row["name"] == "compact-64-1111"))
    backend = ex.configure_cpu()
    scenario, reference_seconds = timed(ex.scenario, evaluation_seed=35101)
    receipt = {
        "begin_utc": now(), "recipe": asdict(recipe), "backend": str(backend),
        "truth_cost": scenario.reference.cost, "truth_reference_trials": scenario.reference_trials,
        "reference_seconds": reference_seconds, "seeds": [2027, 2028, 2029],
        "trials": [], "extra_design_seconds": {}, "passed": False,
        "profile_sha256": sha256(args.profile.read_bytes()).hexdigest(),
    }

    def save():
        temp = out.with_suffix(".tmp")
        temp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        temp.replace(out)

    save()
    fitted_cases = []
    for seed in receipt["seeds"]:
        fitted, learn_seconds = timed(
            ex.learn, scenario, None, seed, *ex.solver_data(scenario.plant, seed), recipe=recipe,
        )
        policy, design_seconds = timed(
            ex.fit_policy, scenario, fitted, fitted.model, steps=ex.WALKTHROUGH_STEPS,
        )
        row = {
            "seed": seed, "split_seeds": [fitted.training.seed, fitted.validation.seed],
            "initialization_seed": ex.stream(seed, 2), "optimizer_seed": ex.stream(seed, 3),
            "c": fitted.c, "one_step": fitted.error, "J": policy.truth.cost,
            "guarded": int(policy.truth.diverged_rows.sum()), "status": policy.fit.status,
            "outcome": policy.classification, "learn_seconds": learn_seconds,
            "design_seconds": design_seconds,
        }
        row["passed"] = (
            row["status"] == "complete" and row["outcome"] == "near-optimal" and row["guarded"] == 0
            and row["c"] is not None and 0.8 <= row["c"] <= 1.2
        )
        receipt["trials"].append(row)
        print(row, flush=True)
        fitted_cases.append(fitted)
        if not row["passed"]:
            receipt["disposition"] = "Scientific rule fails even if remaining seeds pass"
            receipt["end_utc"] = now()
            save()
            return
        save()

    first, second, _ = fitted_cases
    for name, fit, model in (
        ("response_one", first, ex.true_response(scenario, first)),
        ("anchor", first, replace_anchor(first.model, scenario.plant)),
        ("response_two", second, ex.true_response(scenario, second)),
    ):
        policy, seconds = timed(ex.fit_policy, scenario, fit, model, steps=ex.WALKTHROUGH_STEPS)
        receipt["extra_design_seconds"][name] = {"wall_seconds": seconds, "status": policy.fit.status}
        print(name, receipt["extra_design_seconds"][name], flush=True)
        save()

    trials = receipt["trials"]
    total = (2 * max(row["learn_seconds"] for row in trials)
             + 2 * max(row["design_seconds"] for row in trials)
             + sum(item["wall_seconds"] for item in receipt["extra_design_seconds"].values())
             + reference_seconds + 25.0)
    receipt["conservative_default_seconds"] = total
    receipt["passed"] = total <= 900 and all(
        values["status"] == "complete" for values in receipt["extra_design_seconds"].values()
    )
    receipt["disposition"] = "Qualified under complete-work-unit timing" if receipt["passed"] else "Budget or rehearsal failed"
    receipt["end_utc"] = now()
    save()
    print(receipt["disposition"], total, flush=True)


if __name__ == "__main__":
    main()
