"""Counterfactual models and price diagnostics for the linear P1 plant."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch

from .measurements import _tensor_example, predict_numpy, predicted_cost
from .plant import HORIZON, _quad


class AnchorReplacement(torch.nn.Module):
    """Use the plant on the incumbent graph and keep the learned action response."""

    def __init__(self, model, plant):
        super().__init__()
        self.model = model
        sample = _tensor_example(model)
        options = {"device": sample.device, "dtype": sample.real.dtype}
        self.register_buffer("incumbent", torch.as_tensor(plant.K_old, **options))
        true_graph = plant.A + plant.B @ plant.K_old
        self.register_buffer("true_graph", torch.as_tensor(true_graph, **options))

    def forward(self, q, a):
        incumbent_action = q @ self.incumbent.T
        response = self.model(q, a) - self.model(q, incumbent_action)
        return q @ self.true_graph.T + response


def replace_anchor(model, plant):
    """Return the paper's anchor-only intervention, differentiable in state and action."""
    return AnchorReplacement(model, plant).eval()


def natural_ope_ratio(model, estimate, candidate_gain, initials, Q, R, *, horizon=HORIZON):
    """Compare candidate and fitted incumbent on the original model with no terminal cost."""
    if candidate_gain is None or estimate.K_hat is None:
        return None
    incumbent = predicted_cost(model, estimate.K_hat, initials, Q, R, horizon=horizon)
    if incumbent is None or incumbent <= 0.0:
        return None
    candidate = predicted_cost(model, candidate_gain, initials, Q, R, horizon=horizon)
    if candidate is None:
        return None
    ratio = candidate / incumbent
    return ratio if isfinite(ratio) else None


def _value_ladder(plant, gain, horizon):
    transition = plant.A + plant.B @ gain
    stage_matrix = plant.Q + gain.T @ plant.R @ gain
    values = [plant.old_tail]
    for _ in range(horizon):
        value = stage_matrix + transition.T @ values[-1] @ transition
        values.append((value + value.T) / 2)
    return values[::-1]


def _inner(x, y):
    return np.einsum("bi,bi->b", x, y)


def _value_increment(y, error, value):
    return _quad(error, value) + 2.0 * _inner(y @ value, error)


@dataclass(frozen=True)
class CostDecomposition:
    """Mean signed terms in absolute P1 stage-cost units."""

    response: float
    anchor_state: float
    anchor_valuation: float
    interaction: float
    surrogate_candidate_cost: float
    surrogate_incumbent_cost: float
    true_candidate_cost: float
    true_incumbent_cost: float

    @property
    def anchor(self):
        return self.anchor_state + self.anchor_valuation

    @property
    def predicted_gap(self):
        return self.surrogate_candidate_cost - self.surrogate_incumbent_cost

    @property
    def true_gap(self):
        return self.true_candidate_cost - self.true_incumbent_cost

    @property
    def bias(self):
        """Surrogate price gap minus true price gap. Negative means optimistic."""
        return self.predicted_gap - self.true_gap

    @property
    def scaled_closure(self):
        terms = self.response, self.anchor_state, self.anchor_valuation, self.interaction
        scale = 1 + abs(self.predicted_gap) + abs(self.true_gap) + sum(map(abs, terms))
        return abs(self.bias - sum(terms)) / scale

    @property
    def dominance(self):
        """Apply Appendix E.3's majority rule for optimistic price bias."""
        if self.bias >= 0:
            return "not optimistic"
        if -self.response > max(0, -self.anchor, -self.interaction) and -self.response >= -self.bias / 2:
            return "response"
        if -self.anchor > max(0, -self.response, -self.interaction) and -self.anchor >= -self.bias / 2:
            return "anchor"
        return "neither"


def decompose_cost(model, plant, candidate_gain, initials, *, horizon=HORIZON):
    """Reprice a fixed gain with the finite-response terms of Proposition 1.

    Both paths start from the same plant evaluation bank. The last state pays
    the exact incumbent continuation. The fixed-horizon price includes every
    stage even when the controller crosses the deployment guard. Return None
    if the gain is missing or a price or trajectory becomes nonfinite.
    """
    if candidate_gain is None:
        return None
    q_initial = np.asarray(initials, dtype=np.float64)
    candidate_gain = np.asarray(candidate_gain, dtype=np.float64)
    if q_initial.ndim != 2 or not len(q_initial) or q_initial.shape[1] != plant.A.shape[0]:
        raise ValueError("Initials must be a nonempty bank of plant states")
    if horizon < 1 or candidate_gain.shape != plant.K_old.shape:
        raise ValueError("Require a positive horizon and one stationary candidate gain")

    candidate, incumbent = q_initial, q_initial
    path_costs = np.zeros(2)
    terms = np.zeros(4)
    old = plant.K_old

    with np.errstate(over="ignore", invalid="ignore"):
        pk = _value_ladder(plant, candidate_gain, horizon)
        p0 = _value_ladder(plant, old, horizon)
        for p, z in zip(pk[1:], p0[1:], strict=True):
            ak, a0 = candidate @ candidate_gain.T, incumbent @ old.T
            counterfactual_old_action = candidate @ old.T
            next_k = predict_numpy(model, candidate, ak)
            next_0 = predict_numpy(model, incumbent, a0)
            yk, y0 = plant.step(candidate, ak), plant.step(incumbent, a0)
            h = predict_numpy(model, candidate, counterfactual_old_action) - plant.step(candidate, counterfactual_old_action)
            h0 = next_0 - y0
            d = next_k - yk - h
            # h0 uses the matching initial-state row, as in the paired proof.
            value_h = _value_increment(yk, h, p)
            value_transplanted = _value_increment(yk, h0, p)
            terms += (
                _value_increment(yk, d, p).mean(),
                (value_h - value_transplanted).mean(),
                (value_transplanted - _value_increment(y0, h0, z)).mean(),
                2.0 * _inner(d @ p, h).mean(),
            )
            path_costs += (
                (_quad(candidate, plant.Q) + _quad(ak, plant.R)).mean(),
                (_quad(incumbent, plant.Q) + _quad(a0, plant.R)).mean(),
            )
            if not all(np.isfinite(x).all() for x in (next_k, next_0, terms, path_costs)):
                return None
            candidate, incumbent = next_k, next_0

        costs = (
            path_costs[0] + _quad(candidate, plant.old_tail).mean(),
            path_costs[1] + _quad(incumbent, plant.old_tail).mean(),
            _quad(q_initial, pk[0]).mean(),
            _quad(q_initial, p0[0]).mean(),
        )
    return CostDecomposition(*map(float, (*terms, *costs))) if np.isfinite(costs).all() else None
