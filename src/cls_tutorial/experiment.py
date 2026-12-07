"""Paired experiment settings and a single log-to-controller run."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .data import solver_transitions
from .device import configure as configure_device
from .dpc import ExactPlant, design
from .measurements import (
    design_lr, fit_logged_gain, fit_response, gate, one_step_error, replace_response, response_agreement,
)
from .plant import classify, evaluate, generate_log, make_plant
from .surrogate import fit_surrogate

WALKTHROUGH = (0.0025, 2027)
WALKTHROUGH_STEPS = 1000
SCAN_SEEDS = (2027, 2028, 2029, 2030)
REFERENCE_SEEDS = tuple(range(42001, 42010))


def configure_cpu():
    """Configure deterministic CPU or CUDA execution before training."""
    return configure_device()


@dataclass(frozen=True)
class Scenario:
    plant: object
    design_bank: np.ndarray
    evaluation_bank: np.ndarray
    old: object
    reference: object
    reference_gain: np.ndarray
    riccati: object
    reference_trials: tuple


def _truth_reference(plant, design_bank, evaluation_bank):
    # QR preserves the empirical second moment used by this exact quadratic loss.
    compressed = np.linalg.qr(design_bank, mode="r")
    compressed *= np.sqrt(len(compressed) / len(design_bank))
    exact = ExactPlant(plant)
    trials, valid = [], []
    for seed in REFERENCE_SEEDS:
        fit = design(exact, plant, compressed, seed, steps=WALKTHROUGH_STEPS)
        truth = evaluate(plant, fit.gain, evaluation_bank)
        cost = truth.cost if fit.status == "complete" and not truth.diverged else None
        trials.append((seed, cost))
        if cost is not None and cost > 0:
            valid.append((cost, fit.gain, truth))
        if len(valid) >= 3:
            best = min(valid, key=lambda trial: trial[0])
            if (max(item[0] for item in valid) - best[0]) / best[0] <= 0.02:
                return best[1], best[2], tuple(trials)
    raise RuntimeError("Truth DPC did not give three consistent valid reference costs")


def scenario(*, evaluation_seed=35001):
    plant = make_plant()
    design_bank = plant.initials(seed=2024)
    evaluation_bank = plant.initials(seed=evaluation_seed)
    reference_gain, reference, trials = _truth_reference(plant, design_bank, evaluation_bank)
    return Scenario(
        plant, design_bank, evaluation_bank,
        evaluate(plant, plant.K_old, evaluation_bank),
        reference, reference_gain,
        evaluate(plant, plant.K_ref, evaluation_bank),
        trials,
    )


def stream(seed, lane):
    return int(np.random.SeedSequence([seed, lane]).generate_state(1)[0])


def logs(plant, sigma, seed):
    training = generate_log(plant, sigma, stream(seed, 0))
    validation = generate_log(plant, sigma, stream(seed, 1), n_paths=20)
    return training, validation


@dataclass(frozen=True)
class Learned:
    sigma: float | None
    seed: int
    model: object
    training: object
    validation: object
    error: float
    lr_gain: np.ndarray | None
    c: float | None


def solver_data(plant, seed):
    training = solver_transitions(plant, stream(seed, 4), count=10_000, radial=True)
    validation = solver_transitions(plant, stream(seed, 5), count=2_000, radial=True)
    return training, validation


def learn(sc, sigma, seed, training, validation, *, recipe=None):
    if recipe is None:
        from .settings import RECIPE

        recipe = RECIPE
    model = fit_surrogate(sc.plant, training, stream(seed, 2), recipe=recipe)
    logged_gain = fit_logged_gain(training.q, training.a)
    lr_gain = design_lr(model, training.q, logged_gain)
    return Learned(
        sigma, seed, model, training, validation, one_step_error(model, validation),
        lr_gain, response_agreement(model, sc.plant, sc.design_bank, lr_gain),
    )


@dataclass(frozen=True)
class Designed:
    fit: object
    truth: object
    classification: str


def fit_policy(sc, learned, model, *, steps):
    fit = design(model, sc.plant, sc.design_bank, stream(learned.seed, 3), steps=steps)
    if fit.status != "complete":
        return Designed(fit, sc.old, "fit failed")
    truth = evaluate(sc.plant, fit.gain, sc.evaluation_bank)
    return Designed(fit, truth, classify(truth, sc.old, sc.reference))


def true_response(sc, learned):
    return replace_response(learned.model, sc.plant.K_old, sc.plant.B)


def estimate_response(learned):
    return fit_response(learned.model, learned.training)


def assess_gate(sc, learned, estimate, candidate):
    gain = candidate.fit.gain if candidate is not None and candidate.fit.status == "complete" else None
    return gate(
        learned.model, estimate, learned.lr_gain, gain, sc.design_bank,
        sc.plant.Q, sc.plant.R,
    )


def debiased(learned, estimate):
    if estimate.G_hat is None:
        return None
    return replace_response(learned.model, estimate.K_hat, estimate.G_hat)


def run_scan_case(sc, sigma, seed, *, learned=None):
    start = perf_counter()
    if learned is None:
        learned = learn(sc, sigma, seed, *logs(sc.plant, sigma, seed))
    natural = fit_policy(sc, learned, learned.model, steps=WALKTHROUGH_STEPS)
    estimate = estimate_response(learned)
    verdict = assess_gate(sc, learned, estimate, natural)
    return {
        "sigma": sigma, "seed": seed, "c": learned.c, "one_step": learned.error,
        "outcome": natural.classification, "true_cost": natural.truth.cost,
        "guarded": int(natural.truth.diverged_rows.sum()), "fit_status": natural.fit.status,
        "incumbent_selected": natural.fit.best_iteration == -1, "gate": verdict.decision,
        "rho": verdict.rho, "kappa": verdict.kappa, "gate_reason": verdict.reason,
        "reference_cost": sc.reference.cost, "incumbent_cost": sc.old.cost,
        "wall_seconds": perf_counter() - start,
    }
