"""Differentiable predictive control through a frozen one-step model."""

from dataclasses import dataclass

import numpy as np
import torch
from neuromancer.constraint import variable
from neuromancer.loss import PenaltyLoss
from neuromancer.problem import Problem
from neuromancer.system import Node, System
from torch import nn

from .plant import ACTION_SCALE, STATE_SCALE
from .device import device


@dataclass(frozen=True)
class Fit:
    gain: np.ndarray
    objective: float
    loss_history: tuple[float, ...]
    best_iteration: int
    status: str
    incumbent_objective: float | None = None


class Policy(nn.Module):
    """Incumbent-relative gain on the first eight sine modes."""

    def __init__(self, old, seed: int):
        super().__init__()
        self.register_buffer("old", torch.as_tensor(old, dtype=torch.float64))
        jitter = np.random.default_rng(seed).standard_normal((3, 8)) * 1e-4
        self.delta = nn.Parameter(torch.from_numpy(jitter))

    def gain(self):
        first_modes = self.old[:, :8] + (ACTION_SCALE / STATE_SCALE) * self.delta
        return torch.cat((first_modes, self.old[:, 8:]), dim=1)

    def forward(self, q):
        return q @ self.gain().T


def build_problem(model, plant, seed: int, horizon: int = 50):
    """Build the policy node, dynamics node, closed-loop system and loss."""
    target = next(model.buffers(), torch.zeros((), device=device())).device
    policy = Policy(plant.K_old, seed).to(target)
    model.eval().requires_grad_(False)
    system = System(
        [
            Node(policy, ["q"], ["a"], name="linear_feedback"),
            Node(model, ["q", "a"], ["q"], name="frozen_surrogate"),
        ],
        nsteps=horizon,
        name="surrogate_closed_loop",
    )
    q, a = variable("q"), variable("a")
    stage = (q[:, :-1, :] ** 2).minimize(
        metric=lambda terms: terms.sum(dim=(1, 2)).mean(), name="state_cost",
    )
    effort = (a ** 2).minimize(
        metric=lambda terms: terms.sum(dim=(1, 2)).mean(),
        weight=float(plant.R[0, 0]), name="effort_cost",
    )
    terminal = (q[:, -1, :] ** 2).minimize(
        metric=lambda terms: terms.sum(dim=1).mean(), weight=5, name="terminal_cost",
    )
    return Problem([system], PenaltyLoss([stage, effort, terminal], [])), policy


def design(model, plant, initial, seed: int, steps: int = 1000):
    """Select the lowest surrogate objective among the incumbent and Adam iterates."""
    problem, policy = build_problem(model, plant, seed)
    batch = {"q": torch.as_tensor(initial, dtype=torch.float64, device=policy.delta.device)[:, None, :], "name": "design"}
    optimizer = torch.optim.Adam([policy.delta], lr=0.01, foreach=False)

    def loss():
        return problem(batch)["design_loss"]

    with torch.no_grad():
        initial_delta = policy.delta.clone()
        policy.delta.zero_()
        baseline = loss().item()
        policy.delta.copy_(initial_delta)
    if not np.isfinite(baseline):
        return Fit(plant.K_old.copy(), baseline, (), -1, "invalid surrogate incumbent")

    best_cost = baseline
    best_gain = plant.K_old.copy()
    best_iteration = -1
    status = "complete"
    history = []
    for iteration in range(steps + 1):
        if iteration == steps // 2:
            optimizer.param_groups[0]["lr"] = 0.003
        if iteration == 3 * steps // 4:
            optimizer.param_groups[0]["lr"] = 0.001
        optimizer.zero_grad(set_to_none=True)
        objective = loss()
        value = objective.item()
        if not np.isfinite(value):
            status = "nonfinite surrogate objective"
            break
        history.append(value)
        if value < best_cost - 1e-10:
            best_cost = value
            best_gain = policy.gain().detach().cpu().numpy().copy()
            best_iteration = iteration
        if iteration == steps:
            break
        objective.backward()
        if not torch.isfinite(policy.delta.grad).all():
            status = "nonfinite policy gradient"
            break
        optimizer.step()
    return Fit(best_gain, best_cost, tuple(history), best_iteration, status, baseline)



class ExactPlant(torch.nn.Module):
    """Use the same optimizer to build a method-matched reference."""

    def __init__(self, plant):
        super().__init__()
        self.register_buffer("diagonal", torch.from_numpy(plant.A.diagonal().copy()).to(device()))
        self.register_buffer("forcing", torch.from_numpy(plant.B.copy()).to(device()))

    def forward(self, q, a):
        return q * self.diagonal + a @ self.forcing.T
