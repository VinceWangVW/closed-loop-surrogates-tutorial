import numpy as np
import torch

from cls_tutorial.dpc import ExactPlant, build_problem, design
from cls_tutorial.plant import make_plant
from test_plant import ExactStep


def test_neuromancer_rollout_loss_and_protected_fit():
    plant = make_plant()
    model = ExactStep(plant)
    initial = plant.initials(178, count=7)
    problem, policy = build_problem(model, plant, seed=180, horizon=3)
    batch = {"q": torch.from_numpy(initial)[:, None, :], "name": "validation"}
    value = problem(batch)["validation_loss"]
    q = initial.copy()
    gain = policy.gain().detach().numpy()
    running = np.zeros(len(q))
    for _ in range(3):
        a = q @ gain.T
        running += np.square(q).sum(axis=-1) + (a * (a @ plant.R)).sum(axis=-1)
        q = plant.step(q, a)
    expected = (running + 5 * np.square(q).sum(axis=-1)).mean()
    np.testing.assert_allclose(value.detach(), expected, rtol=1e-11)
    value.backward()
    assert torch.isfinite(policy.delta.grad).all()
    assert policy.delta.grad.norm() > 0
    before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    fit = design(model, plant, initial, seed=180, steps=4)
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, before[key])
    assert fit.status == "complete"
    assert len(fit.loss_history) == 5
    assert fit.objective <= min(fit.loss_history) + 1e-10


def test_failed_fit_does_not_put_a_gain_forward_for_deployment(monkeypatch):
    from cls_tutorial import experiment as ex
    from cls_tutorial.dpc import Fit

    sc = ex.scenario()
    plant = sc.plant
    model = ExactStep(plant)
    training, validation = ex.logs(plant, 0.0158, 6009)
    learned = ex.Learned(0.0158, 6009, model, training, validation, 0.0, plant.K_ref, 1.0)
    failed = Fit(plant.K_ref, 4.0, (), 0, "nonfinite policy gradient")
    monkeypatch.setattr(ex, "design", lambda *args, **kwargs: failed)

    candidate = ex.fit_policy(sc, learned, model, steps=10)
    verdict = ex.assess_gate(sc, learned, ex.estimate_response(learned), candidate)
    assert candidate.truth is sc.old
    assert candidate.classification == "fit failed"
    assert candidate.fit.status == "nonfinite policy gradient"
    assert verdict.decision == "retain_incumbent"
    assert verdict.rho is None


def test_reference_qr_bank_preserves_design_loss_and_gradient():
    plant = make_plant()
    initial = plant.initials(2024)
    compressed = np.linalg.qr(initial, mode="r")
    compressed *= np.sqrt(len(compressed) / len(initial))
    problem, policy = build_problem(ExactPlant(plant), plant, seed=42001)

    def loss_and_gradient(bank):
        loss = problem({"q": torch.from_numpy(bank)[:, None, :], "name": "test"})["test_loss"]
        gradient, = torch.autograd.grad(loss, policy.delta)
        return loss, gradient

    for full, compressed_value in zip(loss_and_gradient(initial), loss_and_gradient(compressed), strict=True):
        torch.testing.assert_close(full, compressed_value, atol=2e-12, rtol=2e-10)
