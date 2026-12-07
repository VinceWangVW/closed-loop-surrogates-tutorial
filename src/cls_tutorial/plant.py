"""Exact P1 plant, closed-loop sampling, and paired truth evaluation."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg


MODES = 64
DT = 0.01
REACTION = 48.0
ACTUATORS = (0.23, 0.51, 0.78)
WIDTH = 0.05
ACTION_SCALE = 22.118
STATE_SCALE = 0.02805
PROCESS_STD = 2.805e-5
SIGMAS = (0.0, 0.0025, 0.0158, 0.04)
HORIZON = 50
DIVERGENCE_STEPS = 400
INITIAL_COUNT = 256
HARM_RATIO = 1.01
NEAR_RATIO = 1.064


def riccati_gain(A, B, Q, R):
    """Return the stabilizing DARE gain with the convention a = K q."""
    P = linalg.solve_discrete_are(A, B, Q, R)
    gain = -linalg.solve(R + B.T @ P @ B, B.T @ P @ A, assume_a="pos")
    if np.max(np.abs(linalg.eigvals(A + B @ gain))) >= 1:
        raise linalg.LinAlgError("The Riccati gain does not stabilize the design model")
    return gain


def _tail_matrix(A, B, Q, R, gain):
    closed_loop = A + B @ gain
    return linalg.solve_discrete_lyapunov(closed_loop.T, Q + gain.T @ R @ gain)


@dataclass(frozen=True)
class Plant:
    A: np.ndarray
    B: np.ndarray
    K_old: np.ndarray
    K_ref: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    covariance: np.ndarray
    grid: np.ndarray
    sine: np.ndarray
    old_tail: np.ndarray
    J_old: float
    J_ref: float

    def step(self, q, a):
        """Advance one zero-order-hold interval with no process disturbance."""
        return q * self.A.diagonal() + a @ self.B.T

    def initials(self, seed, count=INITIAL_COUNT):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((count, MODES)) * np.sqrt(self.covariance.diagonal())

    def to_field(self, q):
        """Evaluate the physical sine expansion at the interior grid points."""
        return np.sqrt(MODES + 1) * (q @ self.sine.T)

    def finite_horizon_gains(self, horizon=HORIZON):
        """Finite-horizon Riccati optimum with incumbent continuation."""
        P = self.old_tail
        gains = []
        for _ in range(horizon):
            K = -linalg.solve(self.R + self.B.T @ P @ self.B, self.B.T @ P @ self.A, assume_a="pos")
            closed_loop = self.A + self.B @ K
            P = self.Q + K.T @ self.R @ K + closed_loop.T @ P @ closed_loop
            gains.append(K)
        return np.stack(gains[::-1])


def make_plant():
    """Project the Gaussian actuators and integrate each modal ODE exactly."""
    modes = np.arange(1, MODES + 1, dtype=np.float64)
    wave_numbers = np.pi * modes
    exponents = REACTION - wave_numbers**2

    quadrature = np.linspace(0.0, 1.0, 20_001)
    profiles = np.exp(-0.5 * ((quadrature[:, None] - ACTUATORS) / WIDTH)**2)
    basis = np.sqrt(2.0) * np.sin(quadrature[:, None] * wave_numbers)
    profiles[[0, -1]] *= 0.5
    coefficients = basis.T @ profiles / (len(quadrature) - 1)
    A = np.diag(np.exp(DT * exponents))
    B = coefficients * (np.expm1(DT * exponents) / exponents)[:, None]

    variance = (wave_numbers**2 + 9.0)**-2
    covariance = np.diag(variance / variance.sum())
    Q = np.eye(MODES)
    R = 2.0e-5 * np.eye(len(ACTUATORS))
    K_old = np.zeros((len(ACTUATORS), MODES))
    target = np.diag([0.90, 0.95, 0.50])
    K_old[:, :3] = linalg.solve(B[:3], target - A[:3, :3])
    K_ref = riccati_gain(A, B, Q, R)

    grid = modes / (MODES + 1)
    sine = np.sqrt(2.0 / (MODES + 1)) * np.sin(grid[:, None] * wave_numbers)
    old_tail = _tail_matrix(A, B, Q, R, K_old)
    J_old = float(np.trace(old_tail @ covariance))
    J_ref = float(np.trace(_tail_matrix(A, B, Q, R, K_ref) @ covariance))
    return Plant(A, B, K_old, K_ref, Q, R, covariance, grid, sine, old_tail, J_old, J_ref)


@dataclass(frozen=True)
class Log:
    q: np.ndarray
    a: np.ndarray
    y: np.ndarray
    y_clean: np.ndarray
    sigma: float
    seed: int
    n_paths: int
    steps: int


def generate_log(plant, sigma, seed, n_paths=100, steps=100, *, process_std=PROCESS_STD):
    """Generate path-major transitions with logged excitation and process noise."""
    if sigma < 0 or process_std < 0 or n_paths < 1 or steps < 1:
        raise ValueError("Invalid log settings")
    rng = np.random.default_rng(seed)
    state = rng.standard_normal((n_paths, MODES)) * np.sqrt(plant.covariance.diagonal())
    excitation = sigma * ACTION_SCALE * rng.standard_normal((n_paths, steps, len(ACTUATORS)))
    disturbance = process_std * rng.standard_normal((n_paths, steps, MODES))
    q = np.empty((n_paths, steps, MODES))
    a = np.empty((n_paths, steps, len(ACTUATORS)))
    y = np.empty_like(q)
    y_clean = np.empty_like(q)
    for time in range(steps):
        command = state @ plant.K_old.T + excitation[:, time]
        clean = plant.step(state, command)
        successor = clean + disturbance[:, time]
        q[:, time], a[:, time] = state, command
        y[:, time], y_clean[:, time] = successor, clean
        state = successor
    return Log(
        q.reshape(-1, MODES), a.reshape(-1, len(ACTUATORS)),
        y.reshape(-1, MODES), y_clean.reshape(-1, MODES), float(sigma), seed, n_paths, steps,
    )


@dataclass(frozen=True)
class Evaluation:
    per_initial_cost: np.ndarray
    diverged_rows: np.ndarray

    @property
    def cost(self):
        if np.isfinite(self.per_initial_cost).all():
            return float(self.per_initial_cost.mean())
        return None

    @property
    def diverged(self):
        return bool(self.diverged_rows.any())


def _quad(values, weight):
    return np.sum((values @ weight) * values, axis=1)


def evaluate(plant, gain, initials, *, horizon=HORIZON, divergence_steps=DIVERGENCE_STEPS):
    """Price the prefix plus incumbent tail and check the deployed gain separately."""
    if not 0 < horizon <= divergence_steps:
        raise ValueError("Require 0 < horizon <= divergence_steps")
    gain = np.asarray(gain, dtype=np.float64)
    if gain.shape not in (plant.K_old.shape, (horizon, *plant.K_old.shape)):
        raise ValueError("Expected one stationary gain or one gain per priced step")
    state = np.array(initials, dtype=np.float64, copy=True)
    limit = 10.0 * np.linalg.norm(state, axis=1)
    costs = np.zeros(len(state))
    crossed = np.zeros(len(state), dtype=bool)
    invalid = crossed.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        for time in range(divergence_steps):
            active_gain = gain
            if gain.ndim == 3:
                active_gain = gain[time] if time < horizon else plant.K_old
            action = state @ active_gain.T
            stage = _quad(state, plant.Q) + _quad(action, plant.R)
            successor = plant.step(state, action)
            invalid |= ~(np.isfinite(stage) & np.isfinite(successor).all(axis=1))
            crossed |= np.linalg.norm(successor, axis=1) > limit
            if time < horizon:
                costs += np.where(invalid, np.inf, stage)
            if time == horizon - 1:
                tail = _quad(successor, plant.old_tail)
                costs += np.where(np.isfinite(tail), tail, np.inf)
            state = np.where(invalid[:, None], 0.0, successor)
    return Evaluation(costs, crossed | invalid | ~np.isfinite(costs))


def classify(evaluation, old_eval, ref_eval):
    """Apply the published harm and near-optimality ratios."""
    if evaluation.diverged or evaluation.cost is None:
        return "diverged"
    if evaluation.cost > HARM_RATIO * old_eval.cost:
        return "harmful"
    if evaluation.cost <= NEAR_RATIO * ref_eval.cost:
        return "near-optimal"
    if abs(evaluation.cost - old_eval.cost) <= (HARM_RATIO - 1.0) * old_eval.cost:
        return "incumbent tie"
    return "intermediate"
