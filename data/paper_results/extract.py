"""Copy the exact public-paper rows and columns needed for the tutorial slides."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

COMMIT = "e73c9aa441fc6a9165079eb690c83c7fc634eb32"
REPOSITORY = "https://github.com/VinceWangVW/closed-loop-surrogates"
TIERS = ("LOG0", "LOG2", "LOG3", "LOG4")
ARMS = ("natural", "repair_response", "repair_state")
RULES = ("always_old", "always_LR", "always_DPC", "practical_protection", "D0_LR",
         "rho_LR", "unchecked_corrected_LR", "debiased_DPC", "debiased_LR")
HEADLINES = (
    "intervention.DPC.repair_response.near_registered",
    "intervention.DPC.repair_state.near_registered",
    "theory.response.hits",
    "theory.response.total",
    "theory.redesigned_anchor.hits",
    "theory.redesigned_anchor.total",
)


class Extractor:
    def __init__(self, source, output, manuscript=None):
        self.checkout = source
        self.output = output
        self.manifest = {"repository": REPOSITORY, "commit": COMMIT,
                         "derived_figures": {}, "files": {}}
        self._digests = {}
        output.mkdir(parents=True, exist_ok=True)
        if manuscript is not None:
            with ZipFile(manuscript) as archive:
                tex = archive.read("main.tex")
            self.manifest["manuscript"] = {
                "version": "v12",
                "archive": manuscript.name,
                "archive_sha256": sha256(manuscript.read_bytes()).hexdigest(),
                "main_tex_sha256": sha256(tex).hexdigest(),
            }

    def blob(self, path):
        raw = subprocess.check_output(
            ["git", "-C", str(self.checkout), "show", f"{COMMIT}:{path}"])
        self._digests[path] = sha256(raw).hexdigest()
        return raw

    def records(self, path):
        return list(csv.DictReader(StringIO(self.blob(path).decode("utf-8-sig"))))

    def save_table(self, filename, rows, columns, sources, note):
        with (self.output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows([row[k] for k in columns] for row in rows)
        self.record(filename, sources, note, len(rows))

    def record(self, filename, sources, note, n):
        self.manifest["files"][filename] = {
            "sources": [{"path": path, "sha256": self._digests[path]} for path in sources],
            "sha256": sha256((self.output / filename).read_bytes()).hexdigest(),
            "records": n,
            "selection": note,
        }

    def curves(self):
        source = "results/figures/E11_1D_analysis/measures.csv"
        rows = [r for r in self.records(source) if r["controller"] == "DPC" and r["tier"] in TIERS]
        assert len(rows) == 576
        self.save_table(
            "fresh_seed_curves.csv", rows,
            ("unit_id", "cluster_id", "platform", "backbone", "tier", "sigma", "controller",
             "c__truth", "e1__free"), (source,), "All DPC rows in LOG0, LOG2, LOG3 and LOG4.")
        reference = "results/figures/E11/units.csv"
        selection = [r for r in self.records(reference) if (
            r["controller"] == "DPC" and r["platform"] == "P1" and
            r["backbone"] == "FNO" and r["tier"] in TIERS)]
        assert len(selection) == 48
        self.save_table(
            "p1_fno_outcomes.csv", selection,
            ("unit_id", "cluster_id", "platform", "backbone", "tier", "sigma", "controller",
             "ruler_b__truth", "truth_diverged__truth", "harmful__truth", "j__truth",
             "j_old__truth", "j_ref__truth"), (reference,), "The 48 P1 FNO DPC outcomes from the same four fresh-seed tiers.")
        self.manifest["derived_figures"]["response_curve"] = {
            "recipe": "Figure 2(a): pool all three operator families, then compute median and 0.25/0.75 quantiles of c in each platform/tier.",
            "upstream_script": "paper/figures/make_mechanism.py",
        }
        self.manifest["derived_figures"]["one_step_curve"] = {
            "recipe": "Figure 2(b): divide each one-step error by the LOG0 median in its own platform/family before computing platform/tier pooled median and quartiles.",
            "upstream_script": "paper/figures/make_mechanism.py",
        }

    def interventions(self):
        measures = "results/figures/E10/B/measures.csv"
        units = "results/figures/E10/B/units.csv"
        keys = ("unit_id__metadata", "controller__metadata")
        y = {tuple(r[k] for k in keys): r["e1__truth"] for r in self.records(measures)}
        rows = [dict(r, e1__truth=y[tuple(r[k] for k in keys)]) for r in self.records(units)
                if r["controller__metadata"] == "DPC" and r["arm__design"] in ARMS]
        assert len(rows) == 192
        self.save_table(
            "intervention_outcomes.csv", rows, (*keys, "cluster_id__metadata",
            "platform__metadata", "backbone__metadata", "arm__design",
            "ruler_b__truth", "e1__truth"), (units, measures),
            "Primary intervention cohort DPC only, three arms. Outcomes from units; one-step errors from the measures join at (unit_id, controller).")
        self.manifest["derived_figures"]["interventions"] = {
            "recipe": "Figure 2(d): count each original categorical outcome under each of the three interventions. Optional held-out-error companion uses raw e1; pair by cluster/family.",
            "upstream_script": "paper/figures/make_mechanism.py",
        }

    def gates(self):
        source = "results/figures/E11_1D_analysis/figures_data/cross_tier_matching.csv"
        rows = [r for r in self.records(source) if r["scope"] == "ALL"
                and r["variant"] in ("main", "sigma")]
        assert len(rows) == 22
        self.save_table(
            "matched_gates.csv", rows, ("scope", "method", "variant", "reading", "platforms",
            "n_models", "n_clusters", "deployments", "total_harmful__truth", "rho_harmful__truth",
            "comparator_expected_harmful__truth", "rho_safe_released__truth", "safe_total__truth",
            "comparison_pass__truth"), (source,),
            "All-platform cross-tier comparisons; main is the ten-check family by method. The nominal-sigma comparator is included separately, as in Figure 3(c). Ties are represented by expected counts.")
        self.manifest["derived_figures"]["matched_gate"] = {
            "recipe": "Figure 3(c): absolute harmful admissions for the gate and expected counts for the matched checks, with neural FQE restricted to P2–P4.",
            "upstream_script": "paper/figures/make_prediction.py",
        }

    def deployment(self):
        source = "results/figures/E11_1D_analysis/figures_data/rule_risk_and_loss.csv"
        rows = [r for r in self.records(source) if (
            r["scope"] == "ALL" and r["sigma"] == "positive" and r["rule"] in RULES)]
        assert len(rows) == len(RULES)
        self.save_table(
            "deployment_rules.csv", rows, ("rule", "scope", "sigma", "positive_sigma_clusters",
            "positive_sigma_models", "deployment_count", "positive_sigma_deployment_fraction",
            "harmful_clusters__truth", "allowed_harmful_clusters",
            "upper95_positive_sigma_denominator__truth", "fraction_of_improvement_to_reference__truth"), (source,),
            "The exact nine Figure 4(c) rules among excited fresh-seed clusters. The paper Figure 4(c) omits the smaller-rho rule.")
        self.manifest["derived_figures"]["deployment_rules"] = {
            "recipe": "Ninth rule highlighted; x = square root of raw harmful cluster count, y = 100 times raw fraction of attainable improvement. Tick labels are raw counts.",
            "upstream_script": "paper/figures/make_mitigation.py",
        }

    def theory(self):
        source = "results/figures/E11T/reprice/full/prices.csv"
        rows = [r for r in self.records(source) if (
            r["method"] == "DPC" and r["official_harmful"] == "True" and r["status"] == "complete"
            and (r["gain_source"], r["model"]) in {
                ("natural_gain", "native"), ("redesigned_gain", "corrected")})]
        assert len(rows) == 369
        self.save_table(
            "theory_harmful_prices.csv", rows,
            ("unit", "platform", "backbone", "tier", "status", "official_harmful", "gain_source",
             "model", "method", "D", "finite_raw_A", "finite_raw_Bx", "finite_raw_Bw", "finite_raw_Q"),
            (source,), "All complete harmful DPC repricings used in the paper's theory scatter.")
        self.manifest["derived_figures"]["theory_dominance"] = {
            "recipe": "Figure 8: plot finite_raw_A / D and (finite_raw_Bx + finite_raw_Bw) / D. Clip display to [−0.58,1.58] as in the plotting script. Use the declared v12 dominance criterion, which includes interaction in the comparison.",
            "upstream_script": "paper/figures/make_theory.py",
        }

    def checked_headlines(self):
        source = "results/paper_expected/paper_number_checks.csv"
        indexed = {}
        for r in self.records(source):
            if r["key"] in HEADLINES:
                assert r["status"] == "match"
                indexed.setdefault(r["key"], r)
        assert set(indexed) == set(HEADLINES)
        self.save_table("manuscript_headlines.csv", list(indexed.values()),
                        ("location", "key", "paper_value", "computed", "status", "source"),
                        (source,), "The first matching v12 comparison for each intervention and theory count displayed on the slides.")

    def run(self):
        self.curves()
        self.interventions()
        self.gates()
        self.deployment()
        self.theory()
        self.checked_headlines()
        for meta in self.manifest["derived_figures"].values():
            self.blob(meta["upstream_script"])
            meta["upstream_script_sha256"] = self._digests[meta["upstream_script"]]
        (self.output / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper_checkout", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--manuscript", type=Path, help="Original v12 LaTeX source ZIP.")
    args = parser.parse_args()
    Extractor(args.paper_checkout, args.output, args.manuscript).run()
    print(f"Extracted committed paper rows from {COMMIT} into {args.output}")


if __name__ == "__main__":
    main()
