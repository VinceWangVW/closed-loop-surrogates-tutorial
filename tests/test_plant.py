import numpy as np
import pytest
import torch

from cls_tutorial.measurements import (
    design_lr, fit_response, gate, one_step_error, replace_response, response_agreement,
)
from cls_tutorial.plant import ACTION_SCALE, classify, evaluate, generate_log, make_plant


class ExactStep(torch.nn.Module):
    def __init__(self, plant):
        super().__init__()
        self.register_buffer("A", torch.from_numpy(plant.A.diagonal().copy()))
        self.register_buffer("B", torch.from_numpy(plant.B))

    def forward(self, q, a):
        return q * self.A + a @ self.B.T


@pytest.fixture(scope="module")
def plant():
    return make_plant()


def test_p1_dynamics_and_references(plant):
    closed = plant.A + plant.B @ plant.K_old
    np.testing.assert_allclose(closed[:3, :3], np.diag([0.90, 0.95, 0.50]), atol=1e-14)
    np.testing.assert_allclose(np.trace(plant.covariance), 1.0)
    np.testing.assert_allclose(plant.sine.T @ plant.sine, np.eye(64), atol=2e-14)
    np.testing.assert_allclose(
        plant.old_tail, plant.Q + plant.K_old.T @ plant.R @ plant.K_old + closed.T @ plant.old_tail @ closed,
        atol=1e-12,
    )
    initials = plant.initials(110)
    old = evaluate(plant, plant.K_old, initials)
    ref = evaluate(plant, plant.K_ref, initials)
    exact = evaluate(plant, plant.finite_horizon_gains(), initials)
    np.testing.assert_allclose(old.per_initial_cost, np.einsum("bi,ij,bj->b", initials, plant.old_tail, initials))
    assert not old.diverged
    assert exact.cost <= ref.cost + 1e-12
    assert ref.cost < old.cost
    assert classify(evaluate(plant, np.zeros_like(plant.K_old), initials), old, ref) == "diverged"


def test_logging_uses_paths_and_independent_excitation(plant):
    sigma = 0.0158
    log = generate_log(plant, sigma, 400)
    repeated = generate_log(plant, sigma, 400)
    assert log.q.shape == (10_000, 64)
    assert log.a.shape == (10_000, 3)
    np.testing.assert_array_equal(log.q, repeated.q)
    np.testing.assert_array_equal(log.q.reshape(100, 100, 64)[:, 1:], log.y.reshape(100, 100, 64)[:, :-1])
    np.testing.assert_allclose(np.std(log.a - log.q @ plant.K_old.T), sigma * ACTION_SCALE, rtol=0.02)


def test_response_intervention_leaves_the_graph_and_transmits_gradients(plant):
    old = torch.from_numpy(plant.K_old)
    B = torch.from_numpy(plant.B)
    q = torch.from_numpy(plant.initials(12, count=9))
    a = (q @ old.T).detach().clone().requires_grad_(True)
    exact = ExactStep(plant)
    repaired = replace_response(exact, plant.K_old, 0.5 * plant.B)
    torch.testing.assert_close(repaired(q, a), exact(q, a))
    jacobian = torch.autograd.grad(repaired(q, a).sum(), a)[0]
    torch.testing.assert_close(jacobian, (0.5 * B.sum(0)).expand_as(a))


def test_truth_probe_debias_and_gate(plant):
    model = ExactStep(plant).eval()
    log = generate_log(plant, 0.0025, 599)
    initials = plant.initials(600)
    estimate = fit_response(model, log)
    assert estimate.reason is None
    assert estimate.bootstrap.shape == (200, 64, 3)
    assert np.linalg.norm(estimate.G_hat - plant.B) / np.linalg.norm(plant.B) < 0.03
    lr = design_lr(model, log.q, estimate.K_hat)
    assert lr is not None
    assert response_agreement(model, plant, initials, lr) == pytest.approx(1.0, abs=1e-12)
    assert one_step_error(model, log) > 0.0

    good = gate(model, estimate, lr, plant.K_ref, initials, plant.Q, plant.R)
    bad = gate(model, estimate, lr, np.zeros_like(plant.K_old), initials, plant.Q, plant.R)
    assert good.rho < 1 and good.decision == "deploy"
    assert bad.rho > 1 and bad.decision == "retain_incumbent"
    assert good.kappa == pytest.approx(1.0, abs=0.03)

    routine = generate_log(plant, 0.0, 599)
    unidentifiable = fit_response(model, routine)
    np.testing.assert_allclose(unidentifiable.K_hat, plant.K_old, atol=1e-10)
    assert unidentifiable.G_hat is None
    abstained = gate(model, unidentifiable, lr, plant.K_ref, initials, plant.Q, plant.R)
    assert abstained.decision == "abstain"
    assert abstained.rho is None
