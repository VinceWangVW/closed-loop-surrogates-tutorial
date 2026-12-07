"""Direct one-step solver sampling for the matched training-data control."""

from dataclasses import dataclass

import numpy as np

from .plant import PROCESS_STD, Plant


@dataclass(frozen=True)
class SolverTransitions:
    """Independent transitions with observed and noise-free successors."""

    q: np.ndarray
    a: np.ndarray
    y: np.ndarray
    y_clean: np.ndarray
    seed: int


def solver_action_scale(plant: Plant) -> float:
    """Per-coordinate standard deviation of the paper's P1 solver inputs."""
    incumbent_action_covariance = plant.K_old @ plant.covariance @ plant.K_old.T
    return float(np.sqrt(np.trace(incumbent_action_covariance) / len(plant.R)))


def solver_transitions(
    plant: Plant, seed: int, *, count: int, process_std: float = PROCESS_STD, radial: bool = False
) -> SolverTransitions:
    """Draw independent design states and Gaussian actions, then query P1 once per row."""
    if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < 1:
        raise ValueError("count must be a positive integer")
    if not np.isfinite(process_std) or process_std < 0:
        raise ValueError("process_std must be finite and nonnegative")

    state_seed, action_seed, noise_seed = np.random.SeedSequence(seed).spawn(3)
    states = np.random.default_rng(state_seed)
    q = plant.initials(states, count=count)
    if radial:
        q *= states.uniform(0.0, 1.5, (count, 1))
    a = solver_action_scale(plant) * np.random.default_rng(action_seed).standard_normal((count, len(plant.R)))
    y_clean = plant.step(q, a)
    noise = process_std * np.random.default_rng(noise_seed).standard_normal(q.shape)
    return SolverTransitions(q, a, y_clean + noise, y_clean, seed)
