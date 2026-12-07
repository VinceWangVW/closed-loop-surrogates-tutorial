"""The shared 500-epoch optimizer used by the solver and feedback models."""

import numpy as np
import torch

from .compact_fno import CompactFNO
from .device import device
from .paper_fno import PaperFNO, PaperRecipe


def _rms(values):
    return max(float(np.sqrt(np.mean(np.square(values)))), np.finfo(np.float64).tiny)


def fit_surrogate(plant, transitions, seed, recipe, *, timing_epochs=None):
    """Train with normalized increment MSE and freeze only after the last update."""
    end = recipe.epochs if timing_epochs is None else timing_epochs
    if not 1 <= end <= recipe.epochs:
        raise ValueError("Timing prefixes must be within the fixed 500-epoch schedule")

    target = device()
    increments = transitions.y - transitions.q
    scales = tuple(_rms(values) for values in (transitions.q, transitions.a, increments))
    q, a, y = (
        torch.as_tensor(values / scale, device=target, dtype=torch.float64)
        for values, scale in zip((transitions.q, transitions.a, increments), scales, strict=True)
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if recipe.family == "paper":
            sizes = PaperRecipe(width=recipe.width, projection=recipe.projection)
            model = PaperFNO(plant.sine, plant.grid, scales, recipe=sizes).to(target)
        else:
            model = CompactFNO(plant.sine, scales, recipe.width, recipe.groups).to(target)

    if recipe.family == "paper":
        q = torch.cat((q @ model.sine.T, a), dim=1)
        y = y @ model.sine.T

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = torch.Generator().manual_seed(seed)
    milestones = tuple(round(recipe.epochs * fraction) for fraction in (0.5, 0.75, 0.9))
    for epoch in range(end):
        optimizer.param_groups[0]["lr"] = 1e-3 * 0.5 ** sum(epoch >= m for m in milestones)
        for rows in torch.randperm(len(y), generator=rng).split(recipe.batch_size):
            rows = rows.to(target)
            optimizer.zero_grad(set_to_none=True)
            prediction = (
                model.grid_increment(q[rows]) if recipe.family == "paper" else model.increment(q[rows], a[rows])
            )
            loss = (prediction - y[rows]).square().mean()
            loss.backward()
            optimizer.step()
    model.eval().requires_grad_(False)
    return model.freeze() if recipe.family == "compact" else model
