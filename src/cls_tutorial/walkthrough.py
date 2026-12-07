"""Common walkthrough operations used by the short notebook cells."""

from dataclasses import dataclass

import pandas as pd

from . import experiment as ex
from .measurements import one_step_error, response_agreement
from .mechanisms import decompose_cost, natural_ope_ratio, replace_anchor
from .plant import SIGMAS


@dataclass(frozen=True)
class Pair:
    log: ex.Learned
    solver: ex.Learned
    natural: ex.Designed
    solver_design: ex.Designed


def all_logs(sc):
    return {sigma: ex.logs(sc.plant, sigma, ex.WALKTHROUGH[1]) for sigma in SIGMAS}


def design_pair(sc, logs):
    sigma, seed = ex.WALKTHROUGH
    log = ex.learn(sc, sigma, seed, *logs[sigma])
    solver = ex.learn(sc, None, seed, *ex.solver_data(sc.plant, seed))
    return Pair(log, solver, run_full(sc, log, log.model), run_full(sc, solver, solver.model))


def run_full(sc, learned, model):
    return ex.fit_policy(sc, learned, model, steps=ex.WALKTHROUGH_STEPS)


def price(name, design):
    if design is None:
        return {"Design": name, "True cost": None, "Guard triggers": None, "Outcome": "unavailable"}
    if design.fit.status != "complete":
        return {"Design": name, "True cost": None, "Guard triggers": None, "Outcome": "fit failed"}
    return {
        "Design": name, "True cost": design.truth.cost,
        "Guard triggers": int(design.truth.diverged_rows.sum()), "Outcome": design.classification,
    }


def completed_gain(design):
    """Expose a gain only when its DPC fit completed."""
    return design.fit.gain if design is not None and design.fit.status == "complete" else None


def crossover(sc, pair, alternatives=()):
    """Put every model on both shared holdouts using its designated probes."""
    models = [
        ("Log-trained", pair.log.model, pair.log.c, pair.natural),
        ("Solver-trained", pair.solver.model, pair.solver.c, pair.solver_design),
    ]
    for name, model, fit in alternatives:
        c = response_agreement(model, sc.plant, sc.design_bank, pair.log.lr_gain)
        models.append((name, model, c, fit))
    rows = []
    for name, model, c, fit in models:
        error_log = one_step_error(model, pair.log.validation)
        error_solver = one_step_error(model, pair.solver.validation)
        rows.append({
            **price(name, fit), "Log RMS (%)": None if error_log is None else 100 * error_log,
            "Solver RMS (%)": None if error_solver is None else 100 * error_solver, "c": c,
        })
    return pd.DataFrame(rows)


def interventions(sc, pair):
    """Keep either the fitted anchor or the fitted action response."""
    response = ex.true_response(sc, pair.log)
    anchor = replace_anchor(pair.log.model, sc.plant)
    return (
        ("Response only", response, run_full(sc, pair.log, response)),
        ("Anchor only", anchor, run_full(sc, pair.log, anchor)),
    )


@dataclass(frozen=True)
class Readout:
    estimate: object
    natural_ratio: float | None
    verdict: object
    routine: object


def gate_readouts(sc, pair, routine):
    estimate = ex.estimate_response(pair.log)
    verdict = ex.assess_gate(sc, pair.log, estimate, pair.natural)
    gain = completed_gain(pair.natural)
    p = sc.plant
    original = natural_ope_ratio(pair.log.model, estimate, gain, sc.design_bank, p.Q, p.R)
    unexcited = ex.fit_response(pair.log.model, routine)
    routine_decision = ex.gate(pair.log.model, unexcited, None, None, sc.design_bank, p.Q, p.R)
    return Readout(estimate, original, verdict, routine_decision)


def redesign(sc, pair, readout):
    repaired = ex.debiased(pair.log, readout.estimate)
    return repaired, None if repaired is None else run_full(sc, pair.log, repaired)


def explain(sc, pair, repaired, design):
    natural_gain = completed_gain(pair.natural)
    first = decompose_cost(pair.log.model, sc.plant, natural_gain, sc.evaluation_bank)
    gain = completed_gain(design)
    if gain is None:
        return first, None
    return first, decompose_cost(repaired, sc.plant, gain, sc.evaluation_bank)


def references(sc):
    return pd.DataFrame({
        "Reference": ["Incumbent", "Truth-optimized DPC", "Riccati gain"],
        "True cost": [sc.old.cost, sc.reference.cost, sc.riccati.cost],
    })


def gate_table(readout):
    return pd.DataFrame([
        {
            "Data": "Weak feedback log", "Natural OPE": readout.natural_ratio,
            "Debiased OPE (rho)": readout.verdict.rho, "kappa": readout.verdict.kappa,
            "Response relative SE": readout.verdict.denominator_rse,
            "Decision": readout.verdict.decision,
        },
        {"Data": "Routine log (sigma=0)", "Decision": readout.routine.decision},
    ])


def decomposition_table(prices):
    rows = []
    for name, item in zip(("Natural DPC", "Redesigned DPC"), prices, strict=True):
        rows.append({"Design": name} if item is None else {
            "Design": name, "Response": item.response, "Anchor": item.anchor,
            "Interaction": item.interaction, "Signed bias": item.bias,
            "Scaled closure error": item.scaled_closure,
        })
    return pd.DataFrame(rows)
