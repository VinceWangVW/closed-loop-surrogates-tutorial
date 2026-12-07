"""Generate the four-tier scan or load its checked local receipt."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from . import experiment as ex
from .plant import SIGMAS


REPOSITORY = Path(__file__).resolve().parents[2]
SCAN_PATH = REPOSITORY / "data" / "scan"
SCIENTIFIC_SOURCES = (
    "compact_fno.py", "paper_fno.py", "recipe.py", "settings.py", "surrogate.py",
    "device.py", "dpc.py", "data.py", "plant.py", "measurements.py", "experiment.py", "scan.py",
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_fingerprints():
    code = Path(__file__).resolve().parent
    return {path: digest(code / path) for path in SCIENTIFIC_SOURCES}


def planned(sigma=None):
    return [(s, seed) for s in SIGMAS if sigma is None or s == sigma for seed in ex.SCAN_SEEDS]


def run(sc, reuse=None, *, sigma=None, checkpoint=None):
    """Compute every registered case. Optional tier checkpoints are for offline use."""
    rows = []
    for tier, seed in planned(sigma):
        fitted = reuse if reuse is not None and (reuse.sigma, reuse.seed) == (tier, seed) else None
        row = ex.run_scan_case(sc, tier, seed, learned=fitted)
        rows.append(row)
        if checkpoint is not None:
            checkpoint(rows)
    return rows


def _validate(rows):
    if [(row["sigma"], row["seed"]) for row in rows] != planned():
        raise ValueError("Offline scan receipt does not cover all registered cases in order")
    return rows


def load(path=SCAN_PATH):
    manifest = json.loads((path / "manifest.json").read_text())
    rows = path / "rows.json"
    if digest(rows) != manifest["rows_sha256"] or source_fingerprints() != manifest["sources"]:
        raise ValueError("Offline scan provenance differs from the locked experiment")
    return _validate(json.loads(rows.read_text()))


def summary(rows, archived):
    """Compare the tutorial medians and controller counts with the paper’s FNO slice."""
    result = []
    for sigma in SIGMAS:
        rows_here = [r for r in rows if r["sigma"] == sigma]
        fitted = [r for r in rows_here if r["outcome"] != "fit failed"]
        near = sum(r["outcome"] == "near-optimal" for r in fitted)
        inter = sum(r["outcome"] == "intermediate" for r in fitted)
        tied = sum(r["outcome"] == "incumbent tie" for r in fitted)
        harm = sum(r["outcome"] in {"harmful", "diverged"} for r in fitted)
        safe = [r for r in fitted if r["outcome"] in {"near-optimal", "intermediate", "incumbent tie"}]
        paper = archived.loc[archived["sigma"].eq(sigma)].iloc[0]
        result.append({
            "tier": paper["tier"],
            "sigma": sigma,
            "Tutorial c": pd.Series([r["c"] for r in rows_here], dtype=float).median(),
            "Paper FNO c": paper["c_median"],
            "Tutorial harmful": harm,
            "Tutorial safe suboptimal": inter,
            "Tutorial near-optimal": near,
            "Tutorial incumbent tie": tied,
            "Tutorial fit failures": len(rows_here) - len(fitted),
            "Tutorial diverged": sum(r["outcome"] == "diverged" for r in fitted),
            "Tutorial safe admitted": sum(r["gate"] == "deploy" for r in safe),
            "Tutorial harmful admitted": sum(
                r["gate"] == "deploy" and r["outcome"] in {"harmful", "diverged"} for r in fitted
            ),
            "Paper harmful": int(paper["harmful"]),
            "Paper diverged": int(paper["diverged"]),
            "Paper safe suboptimal": int(paper["safe_suboptimal"]),
            "Paper incumbent tie": int(paper["old_policy_tie"]),
            "Paper near-optimal": int(paper["near_optimal"]),
        })
    return pd.DataFrame(result)


def display_table(rows, archived):
    comparison = summary(rows, archived)
    labels = ["harmful", "safe suboptimal", "near-optimal", "incumbent tie"]
    result = comparison[["tier", "sigma", "Tutorial c", "Paper FNO c"]].copy().round(5)
    for cohort in ("Tutorial", "Paper"):
        outcomes = comparison[[f"{cohort} {label}" for label in labels]]
        result[f"{cohort} DPC (H/S/N/T)"] = outcomes.astype(str).agg(" / ".join, axis=1)
    result["Tutorial fit failures"] = comparison["Tutorial fit failures"]
    result["Safe gains admitted"] = comparison["Tutorial safe admitted"]
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--sigma", type=float, choices=SIGMAS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from .settings import RECIPE

    backend = ex.configure_cpu()
    start = perf_counter()
    scenario = ex.scenario()

    def checkpoint(rows):
        receipt = {
            "recipe": asdict(RECIPE), "sources": source_fingerprints(), "backend": str(backend),
            "elapsed_seconds": perf_counter() - start, "rows": rows,
        }
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        temp.replace(args.output)
        print(rows[-1], flush=True)

    run(scenario, sigma=args.sigma, checkpoint=checkpoint)


if __name__ == "__main__":
    main()
