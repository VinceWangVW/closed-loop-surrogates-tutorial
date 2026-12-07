import numpy as np
import pytest
import torch

from cls_tutorial.measurements import ResponseEstimate, predicted_cost
from cls_tutorial.mechanisms import decompose_cost, natural_ope_ratio, replace_anchor
from cls_tutorial.plant import evaluate, make_plant


class ToyModel(torch.nn.Module):
    """Known errors with a smooth, nonlinear state bias."""

    def __init__(self, plant):
        super().__init__()
        self.register_buffer("A", torch.from_numpy(plant.A))
        self.register_buffer("B", torch.from_numpy(plant.B))
        self.register_buffer("incumbent", torch.from_numpy(plant.K_old))

    def forward(self, q, a):
        deviation = a - q @ self.incumbent.T
        return q @ self.A.T + (a + 0.2 * deviation) @ self.B.T + 0.001 * torch.cos(q)


@pytest.fixture(scope="module")
def plant():
    return make_plant()


def test_anchor_repair_keeps_response_and_action_gradient(plant):
    model = ToyModel(plant)
    intervention = replace_anchor(model, plant)
    q = torch.from_numpy(plant.initials(seed=36, count=12))
    a0 = q @ model.incumbent.T
    a = (a0 + 5.0).requires_grad_()
    expected_truth = torch.from_numpy(plant.step(q.numpy(), a0.numpy()))
    torch.testing.assert_close(intervention(q, a0), expected_truth)
    torch.testing.assert_close(intervention(q, a) - intervention(q, a0), model(q, a) - model(q, a0))
    torch.testing.assert_close(
        torch.autograd.grad(intervention(q, a).sum(), a)[0],
        torch.autograd.grad(model(q, a).sum(), a)[0],
    )


def test_natural_ope_uses_estimated_incumbent_and_no_terminal(plant):
    initials = plant.initials(seed=123, count=15)
    horizon = 11
    old = 0.91 * plant.K_old
    estimate = ResponseEstimate(old, None, None, None, None, None)
    gain = plant.K_ref

    def direct_price(feedback):
        q, cost = initials, 0.0
        for _ in range(horizon):
            a = q @ feedback.T
            cost += np.mean(np.sum(q**2, axis=1) + np.sum(a**2 * plant.R.diagonal(), axis=1))
            q = plant.step(q, a)
        return cost

    observed = natural_ope_ratio(plant.step, estimate, gain, initials, plant.Q, plant.R, horizon=horizon)
    assert observed == pytest.approx(direct_price(gain) / direct_price(old), abs=1e-13)
    assert natural_ope_ratio(plant.step, estimate, None, initials, plant.Q, plant.R) is None


@pytest.mark.parametrize("has_response, has_anchor", [(True, True), (False, True), (True, False), (False, False)])
def test_paired_proposition_one_matches_direct_costs(plant, has_response, has_anchor):
    initials = plant.initials(seed=155, count=16)
    gain = 0.7 * plant.K_old + 0.3 * plant.K_ref
    horizon = 13

    def model(q, a):
        h = 0.002 * np.tanh(q) if has_anchor else 0
        d = 0.3 * (a - q @ plant.K_old.T) @ plant.B.T if has_response else 0
        return plant.step(q, a) + h + d

    result = decompose_cost(model, plant, gain, initials, horizon=horizon)
    assert result is not None
    assert result.scaled_closure < 1e-13
    assert result.true_candidate_cost == pytest.approx(evaluate(plant, gain, initials, horizon=horizon).cost)
    assert result.true_incumbent_cost == pytest.approx(evaluate(plant, plant.K_old, initials, horizon=horizon).cost)
    assert result.bias == pytest.approx(result.response + result.anchor + result.interaction, abs=1e-12)
    if not has_response:
        assert result.response == pytest.approx(0.0, abs=1e-13)
    if not has_anchor:
        assert result.anchor == pytest.approx(0.0, abs=1e-13)
    if not (has_response and has_anchor):
        assert result.interaction == pytest.approx(0.0, abs=1e-13)


def test_nonfinite_path_cannot_be_priced(plant):
    initials = plant.initials(seed=155, count=8)

    def failed(q, a):
        return np.full_like(q, np.nan)

    assert decompose_cost(failed, plant, plant.K_ref, initials) is None
    assert decompose_cost(plant.step, plant, None, initials) is None
    assert predicted_cost(failed, plant.K_ref, initials, plant.Q, plant.R) is None
