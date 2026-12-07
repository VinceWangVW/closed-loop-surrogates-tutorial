"""Single-purpose slide figures for the live P1 walkthrough."""

from collections import Counter

import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator, PercentFormatter
import numpy as np
import pandas as pd

from .plant import DT, HORIZON, NEAR_RATIO, SIGMAS

SUR = "#3B6FB6"
DEB = "#14866D"
QUERY = "#E07A1F"
HARM = "#C0392B"
P1 = "#332288"
INK = "#191A20"
MUTED = "#56575E"
GRID = "#E8E9EF"
OFF = "#F3F4F8"
GRAY = "#92949C"
PALE = ("#F1F0FA", "#EBF2FC", "#FDF0E3", "#E8F5EF")
TIER_NAMES = ("LOG0", "LOG2", "LOG3", "LOG4")
TIER_LABELS = ("LOG0\n0", "LOG2\n.0025", "LOG3\n.0158", "LOG4\n.04")


def _slide(title, subtitle):
    fig = plt.figure(figsize=(9.6, 5.4), facecolor="white")
    fig.text(0.055, 0.925, title, fontsize=23, weight="bold", color=INK)
    if subtitle:
        fig.text(0.055, 0.865, subtitle, fontsize=12, color=MUTED)
    return fig


def _axes(fig, bounds=(0.14, 0.18, 0.80, 0.60), grid="y"):
    ax = fig.add_axes(bounds)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#B3B5BF")
    ax.tick_params(labelsize=12, length=3, colors=INK)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    return ax


def overview():
    """Show the data-to-plant chain and its three research questions."""
    fig = _slide("From feedback logs to closed-loop control",
                 "A reaction–diffusion plant as a test of the full workflow")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    labels = (
        ("Closed-loop logs", "Incumbent feedback", P1),
        ("Neural surrogate", "One-step dynamics", SUR),
        ("Designed gain", "NeuroMANCER DPC", QUERY),
        ("True plant", "Closed-loop cost", DEB),
    )
    for index, ((heading, detail, color), background) in enumerate(zip(labels, PALE, strict=True)):
        left = 0.055 + index * 0.232
        ax.add_patch(FancyBboxPatch((left, 0.48), 0.196, 0.22, boxstyle="round,pad=.008,rounding_size=.012",
                                    facecolor=background, edgecolor="none"))
        ax.plot([left + 0.018, left + 0.068], [0.658, 0.658], color=color, lw=3,
                solid_capstyle="round")
        ax.text(left + 0.018, 0.605, heading, fontsize=13.0, weight="bold", color=INK)
        ax.text(left + 0.018, 0.540, detail, fontsize=10.8, color=MUTED)
        if index != len(labels) - 1:
            ax.add_patch(FancyArrowPatch((left + 0.207, 0.59), (left + 0.225, 0.59),
                                         arrowstyle="-|>", linewidth=1.4,
                                         mutation_scale=11, color=GRAY))
    questions = (
        ("Q1  Mechanism", "Why does the\nnatural gain fail?", SUR),
        ("Q2  Prediction", "Can logs screen a gain\nbefore deployment?", QUERY),
        ("Q3  Mitigation", "Can redesign recover\nperformance?", DEB),
    )
    for index, (heading, question, color) in enumerate(questions):
        left = 0.055 + index * 0.31
        ax.text(left, 0.323, heading, fontsize=13.3, weight="bold", color=color)
        ax.text(left, 0.251, question, fontsize=11.5, color=INK, va="top", linespacing=1.32)
    return fig


def action_coverage(plant, logs_by_sigma, design_bank, reference_gain):
    """Compare conditional logging bands with independently defined reference queries."""
    fig = _slide("Where the controller asks for predictions",
                 "Logged deviations and queries from the DPC gain designed on the known plant")
    ax = _axes(fig, bounds=(0.14, 0.20, 0.80, 0.57))
    colors = ("#6B6D74", "#7365AC", SUR, P1)
    states = [np.linalg.norm(logs_by_sigma[sigma].q, axis=1) for sigma in SIGMAS]
    cuts = np.unique(np.quantile(np.concatenate(states), np.linspace(0, 1, 13)))
    for sigma, color, norms in zip(SIGMAS, colors, states, strict=True):
        log = logs_by_sigma[sigma]
        deviations = np.linalg.norm(log.a - log.q @ plant.K_old.T, axis=1)
        indexes = np.searchsorted(cuts[1:-1], norms, side="right")
        points = []
        for index in range(len(cuts) - 1):
            selected = indexes == index
            if selected.sum() >= 12:
                low, middle, high = np.quantile(deviations[selected], (0.05, 0.5, 0.95))
                points.append((np.median(norms[selected]), low, middle, high))
        if points:
            xp, low, middle, high = np.asarray(points).T
            ax.fill_between(xp, low, high, color=color, alpha=0.12, linewidth=0)
            ax.plot(xp, middle, color=color, linewidth=1.75, label=rf"$\sigma={sigma:g}$")

    reference_states = np.asarray(design_bank)
    reference_norms = np.linalg.norm(reference_states, axis=1)
    biggest = np.argsort(reference_norms)[-64:]
    offsets = reference_states[biggest] @ (reference_gain - plant.K_old).T
    ax.scatter(reference_norms[biggest], np.linalg.norm(offsets, axis=1), marker="x",
               color=QUERY, linewidths=1.45, alpha=0.8, s=27, label="Reference queries", zorder=5)
    ax.set_yscale("symlog", linthresh=0.03)
    ax.set_ylim(bottom=-0.007)
    ax.set_xlabel(r"State norm $\|q\|_2$", fontsize=13)
    ax.set_ylabel(r"Action deviation $\|a-K_{\mathrm{old}}q\|_2$", fontsize=13)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=5, frameon=False, fontsize=10.2,
              borderaxespad=0, columnspacing=1.3, handletextpad=0.5)
    fig.text(0.14, 0.048, "Lines sit at bin medians. Shading gives the central 90%. Crosses use the 64 largest-norm design states.",
             color=MUTED, fontsize=9.6)
    return fig


def _guarded_field(plant, initial, gain):
    field = np.full((HORIZON + 1, len(plant.grid)), np.nan)
    if gain is None:
        return field, None
    q = np.asarray(initial, dtype=np.float64).copy()
    limit = 10 * np.linalg.norm(q)
    field[0] = plant.to_field(q[None, :])[0]
    for step in range(1, HORIZON + 1):
        q = plant.step(q, q @ np.asarray(gain).T)
        if not np.isfinite(q).all() or np.linalg.norm(q) > limit:
            return field, step
        field[step] = plant.to_field(q[None, :])[0]
    return field, None


def closed_loop_fields(plant, initial, natural_gain, solver_gain):
    """Show three true P1 trajectories from the same initial state and color scale."""
    fig = _slide("Three controllers on the same plant", "First fixed test state and common field color scale")
    gains = (plant.K_old, natural_gain, solver_gain)
    labels = ("Incumbent", "Natural DPC", "Solver-trained DPC")
    paths = [_guarded_field(plant, initial, gain) for gain in gains]
    scale = max(float(np.abs(paths[0][0][np.isfinite(paths[0][0])]).max()), 1e-6)
    norm = SymLogNorm(linthresh=0.02 * scale, vmin=-scale, vmax=scale)
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad=OFF)
    for index, ((field, stop), label, gain) in enumerate(zip(paths, labels, gains, strict=True)):
        ax = fig.add_axes([0.085 + index * 0.302, 0.28, 0.262, 0.43])
        image = ax.imshow(field.T, origin="lower", interpolation="nearest", aspect="auto",
                          extent=(-DT / 2, DT * (HORIZON + 0.5), 0, 1), cmap=cmap, norm=norm)
        ax.set(xlim=(0, DT * HORIZON), xticks=[0, 0.25, 0.5], yticks=[0, 0.5, 1])
        ax.set_title(label, fontsize=13, weight="bold", pad=11)
        ax.tick_params(labelsize=11, length=3)
        ax.set_xlabel("Time", fontsize=12)
        if index == 0:
            ax.set_ylabel("Position", fontsize=12)
        else:
            ax.set_yticklabels([])
        if stop is not None:
            ax.axvline(stop * DT, ls="--", color=HARM, linewidth=1.4)
            ax.text(0.96, 0.95, f"Guard at {stop * DT:.2f}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=10, weight="bold", color=HARM,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 2.5})
        if gain is None:
            ax.text(0.5, 0.5, "Gain unavailable", transform=ax.transAxes,
                    ha="center", va="center", fontsize=12, color=MUTED)
    color_ax = fig.add_axes([0.28, 0.118, 0.44, 0.026])
    bar = fig.colorbar(image, cax=color_ax, orientation="horizontal", extend="both",
                       ticks=[-scale, 0, scale], format="%.2g")
    bar.ax.tick_params(labelsize=10, length=3)
    fig.text(0.5, 0.038, "Field amplitude, symmetric log scale. Gray marks an unavailable gain "
             "or time after the divergence guard.", ha="center", fontsize=9.5, color=MUTED)
    return fig


def scan_response(rows, paper):
    """Plot individual tutorial trials, their medians, and the paper's P1 FNO medians."""
    fig = _slide("Action-response agreement across logging tiers",
                 "The paper comparison uses only its P1 FNO runs")
    ax = _axes(fig, bounds=(0.14, 0.19, 0.80, 0.58))
    tutorial = pd.DataFrame(rows)
    archive = paper.set_index("sigma").loc[list(SIGMAS)]
    seeds = sorted(tutorial.seed.unique())
    jitter = np.linspace(-0.13, 0.13, len(seeds)) if len(seeds) > 1 else np.zeros(len(seeds))
    offsets = dict(zip(seeds, jitter, strict=True))
    median = []
    absent = 0
    for index, sigma in enumerate(SIGMAS):
        group = tutorial[tutorial.sigma == sigma]
        finite = group[np.isfinite(pd.to_numeric(group.c, errors="coerce"))]
        absent += len(group) - len(finite)
        median.append(finite.c.median())
        ax.scatter([index + offsets[s] for s in finite.seed], finite.c, s=45,
                   facecolors="white", edgecolors=SUR, linewidths=1.4, zorder=4,
                   label="Tutorial trials" if index == 0 else None)
    x = range(len(SIGMAS))
    ax.plot(x, median, color=SUR, marker="D", markersize=5, linewidth=2, label="Tutorial median", zorder=5)
    ax.plot(x, archive.c_median, color=P1, marker="o", markersize=5, linestyle="--",
            linewidth=2, label="Paper median", zorder=5)
    ax.axhline(0, color=GRAY, lw=0.9, ls=":")
    ax.axhline(1, color=GRAY, lw=0.9, ls=":")
    ax.set(xticks=list(x), xticklabels=TIER_LABELS, xlim=(-0.35, 3.35))
    ax.set_xlabel(r"Excitation $\sigma$", fontsize=13)
    ax.set_ylabel(r"Action-response agreement $c$", fontsize=13)
    ax.legend(loc="best", fontsize=10.5, frameon=False, ncol=2)
    note = r"$c=1$ is exact projected agreement. Each archived median summarizes 12 designs."
    if absent:
        note += f"  Undefined tutorial agreements: {absent}."
    fig.text(0.14, 0.035, note, fontsize=9.8, color=MUTED)
    return fig


def scan_outcomes(rows, paper):
    """Compare the share of true-plant DPC outcomes within each cohort and tier."""
    fig = _slide("Natural DPC outcomes across logging tiers",
                 "Within each tier, compare the tutorial and the paper’s P1 FNO cohort")
    ax = _axes(fig, bounds=(0.12, 0.22, 0.83, 0.55))
    tutorial = pd.DataFrame(rows)
    archive = paper.set_index("sigma")
    bins = ("Near-optimal", "Other safe", "Harmful or diverged", "Fit unavailable")
    colors = (DEB, QUERY, HARM, GRAY)
    legend = {}
    for index, sigma in enumerate(SIGMAS):
        ours = Counter(tutorial[tutorial.sigma == sigma].outcome)
        paper_row = archive.loc[sigma]
        n = int(paper_row.n)
        pgood, psafe = int(paper_row.near_optimal), int(paper_row.safe_suboptimal + paper_row.old_policy_tie)
        pharm = int(paper_row.harmful)
        n_ours = sum(ours.values())
        oc = (ours["near-optimal"], ours["intermediate"] + ours["incumbent tie"],
              ours["harmful"] + ours["diverged"])
        cohorts = (
            (oc + (n_ours - sum(oc),), n_ours, -0.177, "T"),
            ((pgood, psafe, pharm, n - pgood - psafe - pharm), n, 0.177, "P"),
        )
        for counts, total, offset, key in cohorts:
            if not total:
                continue
            bottom = 0
            for count, label, color in zip(counts, bins, colors, strict=True):
                if not count:
                    continue
                share = count / total
                handle = ax.bar(index + offset, share, width=0.30, bottom=bottom, color=color, edgecolor="white")
                legend[label] = handle
                ax.text(index + offset, bottom + share / 2, str(count), ha="center", va="center",
                        color=INK if label == "Other safe" else "white",
                        fontsize=9, weight="bold")
                bottom += share
            ax.text(index + offset, 1.025, f"{key} {total}", ha="center", va="bottom",
                    color=MUTED, fontsize=9.5)
    ax.set(xticks=list(range(len(SIGMAS))), xticklabels=TIER_LABELS, ylim=(0, 1.12))
    ax.set_xlabel(r"Excitation $\sigma$", fontsize=13)
    ax.set_ylabel("Fraction of DPC designs", fontsize=13)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    keys = [label for label in bins if label in legend]
    ax.legend([legend[key] for key in keys], keys, loc="upper left", bbox_to_anchor=(0, -0.24),
              ncol=len(keys), fontsize=9.3, frameon=False, handlelength=1.1, columnspacing=1.15)
    fig.text(0.94, 0.078, "T  Tutorial   P  Paper", color=MUTED, fontsize=9.5, ha="right")
    return fig


def walkthrough_costs(scenario, designs):
    """Compare finite safe costs while marking divergence and failed fits separately."""
    fig = _slide("What changes the cost on the plant?",
                 "Paired evaluation on the same held-out initial states")
    ax = _axes(fig, bounds=(0.28, 0.17, 0.65, 0.59), grid="x")
    reference = scenario.reference.cost
    entries = [("Incumbent", scenario.old.cost / reference, "incumbent")]
    for label, design in designs.items():
        if design is None or design.classification == "fit failed":
            entries.append((label, None, "unavailable"))
        elif design.truth.diverged or design.truth.cost is None:
            entries.append((label, None, "diverged"))
        else:
            entries.append((label, design.truth.cost / reference, design.classification))
    style = {"incumbent": GRAY, "near-optimal": DEB, "intermediate": SUR,
             "incumbent tie": GRAY, "harmful": HARM}
    high = max((ratio for _, ratio, _ in entries if ratio is not None), default=1)
    for index, (_, ratio, kind) in enumerate(entries):
        if ratio is not None:
            ax.barh(index, ratio, color=style[kind], height=0.52)
            inside = kind == "near-optimal" and ratio > 0.22 * high
            x = ratio - 0.023 * high if inside else max(ratio, NEAR_RATIO) + 0.023 * high
            ax.text(x, index, f"{ratio:.3f}", va="center", ha="right" if inside else "left",
                    fontsize=11.3, color="white" if inside else INK)
        else:
            ax.text(0.13, index, "Diverged" if kind == "diverged" else "Gain unavailable", va="center",
                    fontsize=11.7, weight="bold", color=HARM if kind == "diverged" else MUTED,
                    bbox={"facecolor": "#FBECE9" if kind == "diverged" else OFF,
                          "edgecolor": "none", "boxstyle": "round,pad=.25"})
    ax.axvline(NEAR_RATIO, color=INK, ls=":", linewidth=1.35)
    ax.text(NEAR_RATIO, -0.61, "Near-optimal line", fontsize=9.3, ha="center", va="bottom", color=INK)
    ax.set(yticks=list(range(len(entries))), yticklabels=[label for label, _, _ in entries],
           xlim=(0, high * 1.21), ylim=(len(entries) - 0.53, -0.72))
    ax.set_xlabel(r"True plant cost $J/J_{\mathrm{ref}}$", fontsize=13)
    return fig


def decomposition_terms(natural, redesigned):
    """Plot signed Proposition 1 contributions on a common normalized scale."""
    fig = _slide("What makes the surrogate misprice the gain?",
                 "Proposition 1 applied to the natural design and the redesign")
    captions = ("Natural design", "Redesign")
    labels = ("Response", "Anchor", "Interaction")
    for index, (decomposition, title) in enumerate(zip((natural, redesigned), captions, strict=True)):
        ax = _axes(fig, bounds=(0.115 + 0.46 * index, 0.22, 0.35, 0.49))
        ax.set_title(title, fontsize=14, weight="bold", pad=10)
        ax.set(ylim=(-1.17, 1.17), xlim=(-0.55, 2.55), xticks=[0, 1, 2], xticklabels=labels)
        ax.tick_params(axis="x", labelsize=10.5)
        ax.axhline(0, color=GRAY, lw=1)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if index:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Signed share of absolute term size", fontsize=11)
        if decomposition is None:
            ax.text(0.5, 0.60, "Finite price unavailable", transform=ax.transAxes,
                    ha="center", fontsize=12, color=MUTED)
            continue
        terms = np.array([decomposition.response, decomposition.anchor, decomposition.interaction])
        scale = np.max(np.abs(terms))
        relative = terms / scale if scale else terms
        shares = relative / np.abs(relative).sum() if scale else relative
        ax.bar(range(3), shares, width=0.57, color=(SUR, QUERY, GRAY))
        for position, (share, absolute) in enumerate(zip(shares, terms, strict=True)):
            ax.text(position, share + 0.05 * (-1 if share < 0 else 1), f"{absolute:+.2g}",
                    ha="center", va="top" if share < 0 else "bottom", fontsize=10.2, color=INK)
        suffix = "" if decomposition.dominance == "not optimistic" else f"  ·  {decomposition.dominance.capitalize()}"
        ax.text(0.5, -0.23, f"Price bias {decomposition.bias:+.3g}{suffix}", transform=ax.transAxes,
                ha="center", fontsize=10.8, color=MUTED)
    fig.text(0.055, 0.039, "Heights are normalized separately within each design. "
             "Bar labels show original cost units. Negative bias means optimism.",
             fontsize=9.5, color=MUTED)
    return fig


def ope_comparison(natural_ratio, debiased_ratio):
    """Price the same natural gain on each surrogate against the fitted incumbent."""
    fig = _slide("Two prices for the same natural gain",
                 "Same initial states and fitted incumbent in both denominators")
    ax = _axes(fig, bounds=(0.22, 0.24, 0.70, 0.44), grid="x")
    ratios = (natural_ratio, debiased_ratio)
    finite = [ratio for ratio in ratios if ratio is not None and np.isfinite(ratio)]
    if finite and min(finite) > 0:
        ax.set_xscale("log")
        ax.set_xlim(min(0.45, min(finite) * 0.75), max(1.75, max(finite) * 1.6))
    else:
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xlim(min(0, min(finite, default=0)) - 0.1, max(1.75, max(finite, default=1) * 1.6))
    axis_label = "Predicted running cost relative to the fitted incumbent"
    if ax.get_xscale() == "log":
        low, high = np.log10(ax.get_xlim())
        if high - low > 5:
            stride = int(np.ceil((high - low) / 5))
            first = int(np.ceil(low / stride)) * stride
            orders = range(first, int(np.floor(high)) + 1, stride)
            labels = ["1" if exponent == 0 else rf"$10^{{{exponent}}}$" for exponent in orders]
            ax.set_xticks([10.0**exponent for exponent in orders], labels)
        else:
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        axis_label += " (log scale)"
    ax.axvline(1, color=INK, ls=":", linewidth=1.45)
    ax.text(1, 1.03, "Incumbent parity", transform=ax.get_xaxis_transform(),
            fontsize=10.5, ha="center", va="bottom", color=INK)
    for y, (ratio, color) in enumerate(zip(ratios, (SUR, DEB), strict=True)):
        if ratio is None or not np.isfinite(ratio):
            ax.text(0.025, y, "Ratio unavailable", transform=ax.get_yaxis_transform(),
                    fontsize=11.2, va="center", color=MUTED)
            continue
        ax.plot([min(1, ratio), max(1, ratio)], [y, y], color=color, lw=2.2)
        ax.scatter(ratio, y, s=94, color=color, edgecolor="white", linewidth=0.8, zorder=5)
        offset, align = ((-12, 12), "right") if y == 0 and ratio <= 1 else ((0, 12), "center")
        ax.annotate(f"{ratio:.3g}", (ratio, y), xytext=offset, textcoords="offset points",
                    fontsize=11.3, weight="bold", ha=align, color=color)
    ax.set(yticks=[0, 1], yticklabels=["Log-trained surrogate", "Debiased surrogate"], ylim=(1.36, -0.52))
    ax.set_xlabel(axis_label, fontsize=12)
    fig.text(0.22, 0.075, "Below one predicts improvement. Above one predicts higher running cost.",
             fontsize=11.5, color=MUTED)
    return fig
