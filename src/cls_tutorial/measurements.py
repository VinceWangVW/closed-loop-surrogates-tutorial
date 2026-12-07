"""One-step error, action-response diagnostics, and the log-only gate."""

from dataclasses import dataclass
from itertools import chain

import numpy as np
from scipy import linalg
import torch

from .plant import ACTION_SCALE, HORIZON, riccati_gain


BOOTSTRAP_SEED = 440401
BOOTSTRAP_COUNT = 200
RELATIVE_SE_LIMIT = 0.3
KAPPA_NEAR_LINE = 0.31


def _tensor_example(model):
    return next(chain(model.parameters(), model.buffers()), torch.empty(0, dtype=torch.float64))


@torch.no_grad()
def predict_numpy(model, q, a, *, batch=256):
    """Evaluate either a NumPy step function or a frozen PyTorch predictor."""
    if isinstance(model, torch.nn.Module):
        sample = _tensor_example(model)
        q_tensor = torch.as_tensor(q, dtype=sample.dtype, device=sample.device)
        a_tensor = torch.as_tensor(a, dtype=sample.dtype, device=sample.device)
        pieces = [model(x, u).detach().cpu().double().numpy()
                  for x, u in zip(q_tensor.split(batch), a_tensor.split(batch), strict=True)]
        prediction = np.concatenate(pieces)
    else:
        prediction = np.asarray(model(q, a), dtype=np.float64)
    if prediction.shape != q.shape:
        raise ValueError("Predictor output must match the input state shape")
    return prediction


def one_step_error(model, log):
    """Relative Frobenius error against observed successors."""
    predictions = predict_numpy(model, log.q, log.a)
    scale = np.linalg.norm(log.y)
    if not np.isfinite(predictions).all() or not np.isfinite(scale) or scale == 0:
        return None
    return float(np.linalg.norm(predictions - log.y) / scale)


def fit_logged_gain(q, a):
    """Estimate the incumbent without intercept in the first eight modes."""
    coefficients, _, rank, _ = np.linalg.lstsq(q[:, :8], a, rcond=None)
    if rank != 8 or not np.isfinite(coefficients).all():
        raise ValueError("The first eight logged modes do not identify the incumbent fit")
    gain = np.zeros((a.shape[1], q.shape[1]))
    gain[:, :8] = coefficients.T
    return gain


def design_lr(model, q, old_gain):
    """Paper's paired-perturbation linear regression, used to set probe actions."""
    states = q[np.random.default_rng(999).choice(len(q), 3000, replace=False)]
    features = np.column_stack((states[:, :8], np.ones(len(states))))
    noise = np.random.default_rng(31337).standard_normal((len(states), old_gain.shape[0]))
    feature_inverse, noise_inverse = np.linalg.pinv(features), np.linalg.pinv(noise)
    on = states @ old_gain.T
    on_prediction = predict_numpy(model, states, on)[:, :8]
    radius = 0.5 * ACTION_SCALE
    gains = []
    for _ in range(20):
        beta = radius / np.sqrt(old_gain.shape[0])
        plus = predict_numpy(model, states, on + beta * noise)[:, :8]
        minus = predict_numpy(model, states, on - beta * noise)[:, :8]
        if not all(np.isfinite(item).all() for item in (on_prediction, plus, minus)):
            return None
        closed_loop = feature_inverse @ ((on_prediction + plus + minus) / 3.0)
        B_fit = (noise_inverse @ ((plus - minus) / (2.0 * beta))).T
        A_fit = closed_loop[:-1].T - B_fit @ old_gain[:, :8]
        try:
            low_gain = riccati_gain(A_fit, B_fit, np.eye(8), 2.0e-5 * np.eye(old_gain.shape[0]))
        except (ValueError, linalg.LinAlgError):
            return None
        gain = np.zeros_like(old_gain)
        gain[:, :8] = low_gain
        deviation = states @ (gain - old_gain).T
        new_radius = 0.5 * (radius + np.sqrt(np.mean(np.sum(deviation**2, axis=1))))
        if abs(new_radius - radius) <= 0.01 * radius:
            return gain
        gains.append((radius, gain))
        radius = new_radius
    tail = sorted(gains[-5:], key=lambda item: item[0])
    return tail[len(tail) // 2][1]


def _probe_states(initials):
    order = np.argsort(np.linalg.norm(initials, axis=1), kind="stable")
    return initials[np.array_split(order, 4)[-1]]


def _probe_responses(model, initials, old_gain, lr_gain):
    q = _probe_states(initials)
    old_action = q @ old_gain.T
    lr_action = q @ lr_gain.T
    return lr_action - old_action, predict_numpy(model, q, lr_action) - predict_numpy(model, q, old_action)


def _median_finite(values):
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if len(finite) else None


def _agreement(predicted, reference):
    denominator = np.square(reference).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        projected = np.sum(predicted * reference, axis=1) / denominator
    return _median_finite(projected), denominator


def response_agreement(model, plant, initials, lr_gain):
    """Paper Eq. (4), using true-incumbent deviations prescribed by LR."""
    if lr_gain is None:
        return None
    delta, learned = _probe_responses(model, initials, plant.K_old, lr_gain)
    return _agreement(learned, delta @ plant.B.T)[0]


class ResponseReplacement(torch.nn.Module):
    """Keep the original prediction on the chosen graph, replace its response."""

    def __init__(self, model, old_gain, response):
        super().__init__()
        self.model = model
        sample = _tensor_example(model)
        self.register_buffer("old_gain", torch.as_tensor(old_gain, dtype=sample.dtype, device=sample.device))
        self.register_buffer("response", torch.as_tensor(response, dtype=sample.dtype, device=sample.device))

    def forward(self, q, a):
        on_graph = q @ self.old_gain.T
        return self.model(q, on_graph) + (a - on_graph) @ self.response.T


def replace_response(model, old_gain, response):
    """Use the same split for the truth intervention and the log-only repair."""
    return ResponseReplacement(model, old_gain, response).eval()


@dataclass(frozen=True)
class ResponseEstimate:
    K_hat: np.ndarray | None
    G_hat: np.ndarray | None
    bootstrap: np.ndarray | None
    ridge: float | None
    residual_rms: float | None
    reason: str | None


def _ridge(gram, cross):
    actions = gram.shape[-1]
    ridge = 1.0e-12 * np.trace(gram, axis1=-2, axis2=-1) / actions
    estimate = np.linalg.solve(gram + ridge[..., None, None] * np.eye(actions), cross)
    return estimate.swapaxes(-2, -1), ridge


def fit_response(model, log):
    """Paper Eq. (5), with whole-trajectory resamples at fixed estimated gain."""
    try:
        K_hat = fit_logged_gain(log.q, log.a)
    except (ValueError, np.linalg.LinAlgError):
        return ResponseEstimate(None, None, None, None, None, "incumbent fit unavailable")

    old_action = log.q @ K_hat.T
    residual = log.a - old_action
    norm = np.linalg.norm(residual)
    rms = float(norm / np.sqrt(residual.size))
    roundoff = 256.0 * np.finfo(np.float64).eps * np.linalg.norm(log.a)
    if norm <= roundoff or np.linalg.matrix_rank(residual) < residual.shape[1]:
        return ResponseEstimate(K_hat, None, None, None, rms, "residual actions do not identify the response")

    target = log.y - predict_numpy(model, log.q, old_action)
    if not np.isfinite(target).all():
        return ResponseEstimate(K_hat, None, None, None, rms, "nonfinite graph predictions")
    r = residual.reshape(log.n_paths, log.steps, -1)
    error = target.reshape(log.n_paths, log.steps, -1)
    grams = r.transpose(0, 2, 1) @ r
    cross = r.transpose(0, 2, 1) @ error
    G_hat, ridge = _ridge(grams.sum(axis=0), cross.sum(axis=0))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(log.n_paths, size=(BOOTSTRAP_COUNT, log.n_paths))
    weights = np.stack([np.bincount(draw, minlength=log.n_paths) for draw in draws])
    boot_grams = (weights @ grams.reshape(log.n_paths, -1)).reshape(-1, *grams.shape[1:])
    boot_cross = (weights @ cross.reshape(log.n_paths, -1)).reshape(-1, *cross.shape[1:])
    bootstrap, _ = _ridge(boot_grams, boot_cross)
    return ResponseEstimate(K_hat, G_hat, bootstrap, float(ridge), rms, None)


def predicted_cost(model, gain, initials, Q, R, *, horizon=HORIZON):
    """Mean 50-step surrogate running cost for the paper's OPE readout."""
    q = np.asarray(initials, dtype=np.float64)
    cost = np.zeros(len(q))
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(horizon):
            a = q @ gain.T
            cost += ((q @ Q) * q).sum(axis=1) + ((a @ R) * a).sum(axis=1)
            if not np.isfinite(cost).all():
                return None
            q = predict_numpy(model, q, a)
            if not np.isfinite(q).all():
                return None
    return float(cost.mean())


@dataclass(frozen=True)
class Gate:
    rho: float | None
    kappa: float | None
    denominator_rse: float | None
    decision: str
    reason: str | None
    predicts_near_optimal: bool | None


def gate(model, estimate, lr_gain, candidate_gain, initials, Q, R):
    """Evaluate a candidate under the repaired model, using only logs and design inputs."""
    if estimate.G_hat is None:
        return Gate(None, None, None, "abstain", estimate.reason, None)
    if lr_gain is None:
        return Gate(None, None, None, "abstain", "LR probe gain unavailable", None)

    delta, learned = _probe_responses(model, initials, estimate.K_hat, lr_gain)
    kappa, denominator = _agreement(learned, delta @ estimate.G_hat.T)
    sampled_norm = np.square(np.einsum("ia,boa->bio", delta, estimate.bootstrap)).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = sampled_norm.std(axis=0, ddof=1) / denominator
    denominator_rse = _median_finite(relative)
    corrected = replace_response(model, estimate.K_hat, estimate.G_hat)
    rho = None
    if candidate_gain is not None:
        old_cost = predicted_cost(corrected, estimate.K_hat, initials, Q, R)
        new_cost = predicted_cost(corrected, candidate_gain, initials, Q, R)
        if old_cost is not None and old_cost > 0 and new_cost is not None:
            rho = new_cost / old_cost

    if kappa is None or denominator_rse is None or denominator_rse > RELATIVE_SE_LIMIT:
        return Gate(rho, kappa, denominator_rse, "abstain", "uncertain response denominator", None)
    near = kappa >= KAPPA_NEAR_LINE
    if rho is None or not np.isfinite(rho):
        return Gate(None, kappa, denominator_rse, "retain_incumbent", "predicted cost ratio unavailable", near)
    decision = "deploy" if rho < 1.0 else "retain_incumbent"
    return Gate(rho, kappa, denominator_rse, decision, None, near)
