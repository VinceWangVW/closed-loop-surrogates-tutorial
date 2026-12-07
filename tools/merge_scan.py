"""Build the checked default scan cache from complete offline scan receipts."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

from cls_tutorial import scan
from cls_tutorial.settings import RECIPE


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=scan.SCAN_PATH)
    args = parser.parse_args()

    sources = scan.source_fingerprints()
    recipe = json.loads(json.dumps(asdict(RECIPE)))
    by_case = {}
    runs = []
    for path in args.receipts:
        receipt = json.loads(path.read_text())
        if receipt["recipe"] != recipe or receipt["sources"] != sources:
            raise ValueError(f"{path} differs from the frozen experiment")
        cases = [(row["sigma"], row["seed"]) for row in receipt["rows"]]
        if len(set(cases)) != len(cases) or set(cases) & by_case.keys():
            raise ValueError(f"Duplicate cases in {path}")
        by_case.update(zip(cases, receipt["rows"], strict=True))
        runs.append({
            "receipt": path.name, "sha256": scan.digest(path),
            "elapsed_seconds": receipt["elapsed_seconds"], "cases": cases,
            "backend": receipt["backend"],
        })
    if set(by_case) != set(scan.planned()):
        raise ValueError("Receipts must cover the registered four-tier study exactly")
    rows = [by_case[case] for case in scan.planned()]
    args.output.mkdir(parents=True, exist_ok=True)
    output_rows = args.output / "rows.json"
    output_rows.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    manifest = {
        "recipe": recipe, "rows_sha256": scan.digest(output_rows),
        "sources": sources, "runs": runs,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    scan.load(args.output)


if __name__ == "__main__":
    main()
