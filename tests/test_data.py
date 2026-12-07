import numpy as np
import pytest

from cls_tutorial.data import solver_action_scale, solver_transitions
from cls_tutorial.plant import PROCESS_STD, make_plant


def test_solver_transitions_follow_frozen_sampling_distributions():
    plant = make_plant()
    count, seed = 10_000, 562_093
    data = solver_transitions(plant, seed, count=count)
    state_seed, action_seed, noise_seed = np.random.SeedSequence(seed).spawn(3)
    q = np.random.default_rng(state_seed).standard_normal((count, len(plant.Q)))
    q *= np.sqrt(plant.covariance.diagonal())
    a = np.random.default_rng(action_seed).standard_normal((count, len(plant.R)))
    a *= 103.3172698725011
    noise = PROCESS_STD * np.random.default_rng(noise_seed).standard_normal(q.shape)

    assert solver_action_scale(plant) == pytest.approx(103.3172698725011, rel=1e-13)
    np.testing.assert_array_equal(data.q, q)
    np.testing.assert_allclose(data.a, a, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(data.y_clean, plant.step(q, a), rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(data.y, data.y_clean + noise)
    assert np.linalg.matrix_rank(data.a) == len(plant.R)


def test_solver_transitions_reproduce_but_held_out_seed_changes_both_inputs():
    plant = make_plant()
    training = solver_transitions(plant, 6601, count=10_000)
    repeated = solver_transitions(plant, 6601, count=10_000)
    validation = solver_transitions(plant, 6602, count=2_000)
    for name in ("q", "a", "y", "y_clean"):
        np.testing.assert_array_equal(getattr(training, name), getattr(repeated, name))
    assert validation.q.shape == (2_000, 64)
    assert validation.a.shape == (2_000, 3)
    assert not np.array_equal(validation.q, training.q[:2_000])
    assert not np.array_equal(validation.a, training.a[:2_000])
