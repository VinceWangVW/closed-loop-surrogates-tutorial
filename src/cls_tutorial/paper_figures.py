"""Slide-size comparisons from small, checksummed subsets of the paper's results."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

PAPER_DATA = Path(__file__).resolve().parents[2] / "data" / "paper_results"
TIERS = ("LOG0", "LOG2", "LOG3", "LOG4")
ARMS = ("natural", "repair_response", "repair_state")
ARM_LABELS = ("Natural DPC", "Response only", "Anchor only")
TRUE, SUR, DEB, QUERY, HARM, LOG = "#1a1a1a", "#3B6FB6", "#14866D", "#E07A1F", "#C0392B", "#a0a0a0"
SAFE, TIE = "#cfcfcf", "#ececec"
PLAT = {"P1": "#332288", "P2": "#DDAA33", "P3": "#44AA99", "P4": "#AA3377"}
CHECKS = {
    "e1": "One-step error", "e10": "Ten-step error", "ens_log": "Ensemble on logs",
    "ens_rollout": "Ensemble on rollout", "ope_design": "Design-model OPE",
    "ope_cross": "Cross-ensemble OPE", "lstd": "Quadratic FQE",
    "nn_fqe": "Neural FQE*", "action_deviation": "Action deviation", "PE": "Excitation index",
}


def _read(file):
    return pd.read_csv(PAPER_DATA / file, float_precision="round_trip")


def _axes(title, cohort, *, large=False, left=0.13, bottom=0.19):
    fig, ax = plt.subplots(figsize=(32 / 3, 6) if large else (8, 4.5))
    fig.subplots_adjust(left=left, right=0.96, top=0.78, bottom=bottom)
    fig.text(0.045, 0.93, title, fontsize=18, weight="bold", ha="left", color=TRUE,
             fontfamily="DejaVu Sans")
    fig.text(0.045, 0.865, cohort, fontsize=10.5, ha="left", color="#56575c",
             fontfamily="DejaVu Sans")
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e9e9ed", linewidth=0.8)
    ax.tick_params(length=3, labelsize=10)
    return fig, ax


def p1_fno_scan():
    """The original 48 paper outcomes under the paper's matched-method reference."""
    outcomes = _read("p1_fno_outcomes.csv")
    curves = _read("fresh_seed_curves.csv")
    curves = curves[(curves.platform == "P1") & (curves.backbone == "FNO")]
    merged = outcomes.merge(curves[["unit_id", "c__truth", "e1__free"]],
                            on="unit_id", validate="one_to_one")
    assert len(merged) == 48
    rows = []
    for tier in TIERS:
        group = merged[merged.tier == tier]
        outcome = group["ruler_b__truth"]
        assert len(group) == 12 and group.sigma.nunique() == 1
        rows.append({
            "tier": tier, "sigma": group.sigma.iloc[0], "n": len(group),
            "c_median": group["c__truth"].median(),
            "one_step_error_median": group["e1__free"].median(),
            "harmful": int(group["harmful__truth"].sum()),
            "diverged": int(group["truth_diverged__truth"].sum()),
            "safe_suboptimal": int((outcome == "safe_suboptimal").sum()),
            "old_policy_tie": int((outcome == "old_policy_tie").sum()),
            "near_optimal": int((outcome == "near_optimal").sum()),
        })
    return pd.DataFrame(rows)


def _intervention_counts():
    records = _read("intervention_outcomes.csv")
    return (pd.crosstab(records["arm__design"], records["ruler_b__truth"])
            .reindex(ARMS, fill_value=0))


def _theory_groups():
    records = _read("theory_harmful_prices.csv")
    natural = records[(records.gain_source == "natural_gain") & (records.model == "native")]
    redesigned = records[(records.gain_source == "redesigned_gain") & (records.model == "corrected")]
    return natural, redesigned


def _dominant(group, term):
    response = group["finite_raw_A"].to_numpy()
    anchor = group["finite_raw_Bx"].to_numpy() + group["finite_raw_Bw"].to_numpy()
    selected, other = (response, anchor) if term == "response" else (anchor, response)
    interaction = group["finite_raw_Q"].to_numpy()
    misestimate = group.D.to_numpy()
    return int(np.count_nonzero(
        (misestimate < 0)
        & (-selected > np.maximum.reduce([np.zeros_like(other), -other, -interaction]))
        & (-selected >= -misestimate / 2)
    ))


def headlines():
    """Return archived count/proportion pairs used in the narrative and figures."""
    source = _read("manuscript_headlines.csv").set_index("key")["computed"].astype(int)
    interventions = _intervention_counts()
    natural, redesigned = _theory_groups()
    names = ("repair_response", "repair_state")
    intervention = {
        arm: {"near": int(interventions.loc[arm, "near_optimal"]),
              "n": int(interventions.loc[arm].sum()),
              "harmful": int(interventions.loc[arm, "harmful"])}
        for arm in names
    }
    for arm in names:
        assert intervention[arm]["near"] == source[f"intervention.DPC.{arm}.near_registered"]
    theory = {
        "natural": {"dominant": _dominant(natural, "response"), "n": len(natural)},
        "redesign": {"dominant": _dominant(redesigned, "anchor"), "n": len(redesigned)},
    }
    assert theory["natural"] == {
        "dominant": source["theory.response.hits"], "n": source["theory.response.total"]}
    assert theory["redesign"] == {
        "dominant": source["theory.redesigned_anchor.hits"], "n": source["theory.redesigned_anchor.total"]}
    matched = _read("matched_gates.csv")
    matches = {}
    for method in ("LR", "DPC"):
        rows = matched[(matched.method == method) & (matched.variant == "main")]
        all_platforms = rows[rows.reading != "nn_fqe"]
        base = all_platforms.iloc[0]
        matches[method] = {
            "gate_admitted_harmful": int(base["rho_harmful__truth"]),
            "harmful_designs": int(base["total_harmful__truth"]),
            "gate_deployments": int(base.deployments),
            "min_comparator_harmful": float(rows["comparator_expected_harmful__truth"].min()),
            "max_comparator_harmful": float(rows["comparator_expected_harmful__truth"].max()),
        }
    rules = _read("deployment_rules.csv").set_index("rule")
    deployment = {
        key: {
            "harmful_clusters": int(rules.loc[key, "harmful_clusters__truth"]),
            "clusters": int(rules.loc[key, "positive_sigma_clusters"]),
            "deployed": int(rules.loc[key, "deployment_count"]),
            "models": int(rules.loc[key, "positive_sigma_models"]),
            "improvement_fraction": float(rules.loc[key, "fraction_of_improvement_to_reference__truth"]),
        }
        for key in ("debiased_LR", "rho_LR", "unchecked_corrected_LR", "debiased_DPC")
    }
    return {"intervention": intervention, "gate": matches, "deployment": deployment, "theory": theory}


def _curve(column, title, ylabel):
    records = _read("fresh_seed_curves.csv")
    if column == "normalized_error":
        baseline = (records[records.tier == "LOG0"].groupby(["platform", "backbone"])["e1__free"]
                    .median().rename("baseline"))
        records = records.join(baseline, on=["platform", "backbone"], validate="many_to_one")
        records[column] = records["e1__free"] / records["baseline"]
    fig, ax = _axes(title, "Fresh seeds · finite-readout median and interquartile range · 36 fits per tier and PDE")
    x = np.arange(len(TIERS))
    for platform, color in PLAT.items():
        group = records[records.platform == platform]
        stats = group.groupby("tier")[column].quantile([0.25, 0.5, 0.75]).unstack().reindex(TIERS)
        ax.fill_between(x, stats[0.25], stats[0.75], color=color, alpha=0.13, linewidth=0)
        ax.plot(x, stats[0.5], "-o", label=platform, color=color, linewidth=2.2,
                markersize=5.5, markeredgecolor="white", markeredgewidth=0.5)
    ax.axhline(1, color=TRUE, alpha=0.5, linewidth=0.9, linestyle=":")
    ax.set_xticks(x, ("Routine · LOG0", "Low · LOG2", "Mid · LOG3", "High · LOG4"))
    ax.set_xlabel("Log excitation tier", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlim(-0.15, 3.15)
    ax.set_ylim(*((-0.12, 1.13) if column == "c__truth" else (0.60, 1.40)))
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.111), frameon=False, ncols=4,
              fontsize=10, borderaxespad=0, labelspacing=0.25, handlelength=1.7)
    return fig


def response_curve():
    """Paper Figure 2(a), pooling the three families per PDE."""
    return _curve("c__truth", "Response agreement generally rises with excitation", r"Response agreement $c$")


def one_step_curve():
    """Paper Figure 2(b), relative to each platform-and-family LOG0 median."""
    return _curve("normalized_error", "One-step prediction error changes little",
                  "Error / routine-log median")


def interventions():
    """Paper Figure 2(d), the 64 paired classification outcomes."""
    fig, ax = _axes("Response repair restores near-optimal DPC",
                    "Primary cohort · 64 paired designs whose natural gain missed the near-optimal cutoff",
                    left=0.23, bottom=0.21)
    counts = _intervention_counts()
    y = np.arange(3)
    left = np.zeros(3)
    for key, color, label in (
        ("harmful", HARM, "Harmful"), ("safe_suboptimal", SAFE, "Safe, suboptimal"),
        ("old_policy_tie", TIE, "No change"), ("near_optimal", DEB, "Near-optimal"),
    ):
        values = counts[key].to_numpy() if key in counts else np.zeros(3)
        ax.barh(y, values, left=left, height=0.55, color=color, linewidth=0, label=label)
        for i, width in enumerate(values):
            if width >= 5:
                ax.text(left[i] + width / 2, y[i], str(int(width)), va="center", ha="center",
                        color="white" if key in ("harmful", "near_optimal") else TRUE, fontsize=10)
        left += values
    near = counts["near_optimal"].to_numpy()
    for i, value in enumerate(near):
        ax.text(66, y[i], f"{value}/64", va="center", color=DEB, fontsize=10, weight="bold")
    ax.text(66, -0.68, "Near-optimal", color=DEB, fontsize=9, weight="bold")
    ax.set_yticks(y, ARM_LABELS)
    ax.invert_yaxis()
    ax.set_ylim(2.5, -0.85)
    ax.set_xlim(0, 80)
    ax.set_xticks([0, 16, 32, 48, 64])
    ax.set_xlabel("Designs (out of 64)", fontsize=11)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.01, -0.24), frameon=False, ncols=4,
              fontsize=8.7, handlelength=1.5, columnspacing=1.2)
    return fig


def intervention_errors():
    """Paper Figure 2(c), separate from the control outcome chart."""
    fig, ax = _axes("Anchor repair lowers one-step error",
                    "The same 64 primary-cohort designs · lines link each design across interventions")
    records = _read("intervention_outcomes.csv")
    paired = records.pivot(index=["cluster_id__metadata", "backbone__metadata"],
                            columns="arm__design", values="e1__truth")[list(ARMS)]
    assert paired.shape == (64, 3) and not paired.isna().any().any()
    for values in paired.to_numpy():
        ax.plot(range(3), values, color="#9d9da0", alpha=0.3, linewidth=0.65)
    for x, col, color in zip(range(3), ARMS, (LOG, SUR, DEB)):
        values = paired[col]
        ax.scatter(np.full(len(values), x), values, color=color, s=16, linewidths=0, alpha=0.6)
        ax.scatter(x, values.median(), marker="D", s=70, color=TRUE,
                   edgecolors="white", linewidth=0.9, zorder=5)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{100 * value:g}%"))
    ax.set_xticks(range(3), ARM_LABELS)
    ax.set_xlim(-0.25, 2.25)
    ax.set_ylabel("Held-out one-step error", fontsize=11)
    return fig


def matched_gate():
    """Paper Figure 3(c), comparing the ten published checks at matched releases."""
    fig, ax = _axes("The debiased gate lets through fewer harmful designs",
                    "Fresh seeds, excited logs · deployment counts matched across tiers within each PDE and family",
                    large=True, left=0.28, bottom=0.19)
    records = _read("matched_gates.csv")
    main = records[records.variant == "main"]
    count_key = "comparator_expected_harmful__truth"
    methods = ("LR", "DPC")
    sequence = main.groupby("reading")[count_key].mean().sort_values(ascending=False).index
    checks = list(sequence) + ["gate"]
    y = np.arange(len(checks))
    gate_labels = []
    for method, marker, color, offset in zip(methods, ("o", "D"), (TRUE, LOG), (-0.17, 0.17)):
        subset = main[main.method == method].set_index("reading").loc[sequence]
        ax.scatter(subset[count_key], y[:-1] + offset, marker=marker, color=color, s=41,
                   linewidths=0, label=method)
        broad = subset.loc["e1"]
        hits = int(broad["rho_harmful__truth"])
        total = int(broad["total_harmful__truth"])
        ax.scatter(hits, y[-1] + offset, marker=marker, color=DEB, s=60, linewidths=0)
        gate_labels.append(f"{method} {hits}/{total}")
    ax.text(7, y[-1], " · ".join(gate_labels), va="center", fontsize=9.5,
            weight="bold", color=DEB)
    ax.set_yticks(y, [CHECKS.get(x, r"Debiased gate $\rho$") for x in checks])
    ax.get_yticklabels()[-1].set_color(DEB)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_ylim(len(checks) - 0.45, -0.7)
    ax.set_xlim(-1, 140)
    ax.set_xticks([0, 25, 50, 75, 100, 125])
    ax.set_xlabel("Harmful admissions (expected count for ties)", fontsize=11)
    ax.grid(False)
    ax.grid(axis="x", color="#e9e9ed", linewidth=0.8)
    ax.legend(loc="lower right", frameon=False, fontsize=10, ncols=2)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.text(0.045, 0.065, "* Neural FQE covers P2–P4. The gate denominators shown cover P1–P4.",
             ha="left", color="#56575c", fontsize=9)
    return fig


def deployment_rules():
    """Paper Figure 4(c), the original nine harm–improvement pairs."""
    fig, ax = _axes("Checked redesign keeps the harm rate low",
                    "Fresh seeds, excited logs · the paper’s checked rule deploys redesigned LR",
                    large=True, left=0.13)
    rules = _read("deployment_rules.csv").set_index("rule")
    checked = rules.loc["debiased_LR"]
    harm = int(checked["harmful_clusters__truth"])
    n = int(checked.positive_sigma_clusters)
    improvement = 100 * checked["fraction_of_improvement_to_reference__truth"]
    names = {
        "always_old": ("Keep incumbent", LOG, "o", (6, 7), "left"),
        "always_LR": ("Always LR", LOG, "o", (14, 0), "left"),
        "always_DPC": ("Always DPC", LOG, "o", (-1, -15), "right"),
        "practical_protection": ("Ensemble-disagreement gate", "#707070", "s", (-28, -24), "right"),
        "D0_LR": ("Original-readout gate", "#707070", "s", (-26, 26), "right"),
        "rho_LR": (r"Gate $\rho$ on natural LR", SUR, "s", (8, -3), "left"),
        "unchecked_corrected_LR": ("Redesigned LR, no checks", "#7FBFAE", "D", (8, 8), "left"),
        "debiased_DPC": ("Redesigned DPC", "#7FBFAE", "D", (8, -10), "left"),
        "debiased_LR": (f"Checked redesign\n{harm}/{n}  ·  {improvement:.0f}%", DEB, "*", (7, -8), "left"),
    }
    allowed = rules["allowed_harmful_clusters"].iloc[0]
    ax.axvspan(-0.22, np.sqrt(allowed), color=DEB, alpha=0.08, linewidth=0)
    ax.text(0.13, 94, f"≤{allowed} allowed", ha="left", color=DEB, fontsize=9)
    labeled_with_leaders = {"D0_LR", "always_LR", "practical_protection"}
    leader = {"arrowstyle": "-", "color": "#6b6b6b", "lw": 0.8, "shrinkA": 4, "shrinkB": 4}
    for key, (label, color, marker, offset, align) in names.items():
        row = rules.loc[key]
        x = np.sqrt(row["harmful_clusters__truth"])
        y = 100 * row["fraction_of_improvement_to_reference__truth"]
        ax.scatter(x, y, s=155 if marker == "*" else 49, color=color, marker=marker,
                   linewidths=0, zorder=3)
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                    ha=align, va="center", color=DEB if key == "debiased_LR" else TRUE,
                    fontsize=9.5, weight="bold" if key == "debiased_LR" else "normal",
                    arrowprops=leader if key in labeled_with_leaders else None)
    ax.set_xlim(-0.48, np.sqrt(145))
    ax.set_ylim(-6, 102)
    ticks = (0, 1, 6, 10, 50, 100)
    ax.set_xticks(np.sqrt(ticks), ticks)
    ax.set_xlabel(f"Harmful clusters (out of {rules.positive_sigma_clusters.iloc[0]}; square-root scale)",
                  fontsize=11)
    ax.set_ylabel("Attainable improvement (%)", fontsize=11)
    return fig


def theory_dominance():
    """Paper Figure 8, preserved harmful rows and depicted share coordinates."""
    fig, ax = _axes("What drives price error in harmful designs?",
                    "Fresh-seed harmful DPC designs · every harmful redesign was P2 DeepONet",
                    large=True, left=0.13)
    natural, redesigned = _theory_groups()
    ax.axvline(0.5, color=LOG, linestyle=":", linewidth=1.0, alpha=0.8)
    ax.axhline(0.5, color=LOG, linestyle=":", linewidth=1.0, alpha=0.8)
    for group, color, marker, label, size in (
        (natural, SUR, "o", "Natural designs on log-trained surrogate", 23),
        (redesigned, DEB, "D", "Redesigns on debiased surrogate", 38),
    ):
        response = group["finite_raw_A"] / group.D
        anchor = (group["finite_raw_Bx"] + group["finite_raw_Bw"]) / group.D
        shown_response = np.clip(response, -0.58, 1.58)
        shown_anchor = np.clip(anchor, -0.58, 1.58)
        optimistic = group.D < 0
        ax.scatter(shown_response[optimistic], shown_anchor[optimistic], label=label,
                   color=color, marker=marker, s=size, linewidths=0, alpha=0.72)
        if (~optimistic).any():
            ax.scatter(shown_response[~optimistic], shown_anchor[~optimistic], label="Positive prediction error",
                       facecolor="white", edgecolor=color, marker=marker, s=size)
    ax.text(-0.55, 1.51, f"{_dominant(redesigned, 'anchor')}/{len(redesigned)} anchor-dominated",
            va="top", ha="left", color=DEB, fontsize=12, weight="bold")
    ax.text(1.52, 0.40, f"{_dominant(natural, 'response')}/{len(natural)} response-dominated",
            va="bottom", ha="right", color=SUR, fontsize=12, weight="bold")
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("Share carried by response term", fontsize=11)
    ax.set_ylabel("Share carried by anchor term", fontsize=11)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.legend(loc="upper right", frameon=False, fontsize=9.5)
    fig.text(0.045, 0.045, "Out-of-range points sit at the edges. Dominance requires negative prediction error and accounts for interaction.",
             ha="left", color="#56575c", fontsize=9)
    return fig
