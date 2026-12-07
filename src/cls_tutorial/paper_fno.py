"""P1 paper Fourier neural operator, with size as the only recipe variable."""

from dataclasses import dataclass
import os
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class PaperRecipe:
    width: int = 64
    layers: int = 4
    modes: int = 16
    projection: int = 128
    epochs: int = 500
    batch_size: int = 256


def compute_device():
    """Prefer CUDA, where float64 FFT and deterministic execution are available."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SpectralConv1d(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        self.weight_parts = nn.Parameter(torch.empty(width, width, modes, 2, dtype=torch.float64))
        nn.init.uniform_(self.weight_parts, 0.0, 1 / width**2)

    def forward(self, values):
        # Interpret the retained FFT coefficients as independent channel matrices.
        spectrum = torch.fft.rfft(values.transpose(-1, -2).contiguous(), dim=-1)
        spectrum = spectrum[..., :self.modes].permute(2, 0, 1)
        weights = torch.view_as_complex(self.weight_parts).permute(2, 0, 1)
        mixed = torch.bmm(spectrum.contiguous(), weights.contiguous()).permute(1, 2, 0)
        return torch.fft.irfft(mixed, n=values.shape[1], dim=-1).transpose(-1, -2)


class PaperFNO(nn.Module):
    """Paper scalar-field/action/grid lifting, right padding, and GELU blocks."""

    padding = 8

    def __init__(self, sine, grid, scales, *, recipe=PaperRecipe(), n_actions=3):
        super().__init__()
        self.register_buffer("sine", torch.tensor(np.asarray(sine), dtype=torch.float64))
        self.register_buffer("grid", torch.tensor(np.asarray(grid), dtype=torch.float64).reshape(1, -1, 1))
        self.register_buffer("scales", torch.tensor(scales, dtype=torch.float64))
        self.lift = nn.Linear(n_actions + 2, recipe.width, dtype=torch.float64)
        self.spectral = nn.ModuleList(SpectralConv1d(recipe.width, recipe.modes) for _ in range(recipe.layers))
        self.local = nn.ModuleList(nn.Conv1d(recipe.width, recipe.width, 1, dtype=torch.float64)
                                   for _ in range(recipe.layers))
        self.project_in = nn.Linear(recipe.width, recipe.projection, dtype=torch.float64)
        self.project_out = nn.Linear(recipe.projection, 1, dtype=torch.float64)

    def grid_increment(self, x):
        """Predict the normalized increment on the unpadded spatial grid."""
        n, states = x.shape[0], self.grid.shape[-2]
        field = x[:, :states, None]
        action = x[:, None, states:].expand(-1, states, -1)
        lifted = self.lift(torch.cat((field, action, self.grid.expand(n, -1, -1)), dim=-1))
        values = F.pad(lifted, (0, 0, 0, self.padding))
        for index, (spectral, local) in enumerate(zip(self.spectral, self.local, strict=True)):
            values = spectral(values) + F.linear(values, local.weight[..., 0], local.bias)
            if index < len(self.spectral) - 1:
                values = F.gelu(values)
        return self.project_out(F.gelu(self.project_in(values[:, :states]))).squeeze(-1)

    def forward(self, q, a):
        state, action, increment = self.scales.unbind()
        grid = torch.cat((q @ self.sine.T / state, a / action), dim=-1)
        return q + increment * (self.grid_increment(grid) @ self.sine)


def train(plant, transitions, seed, *, recipe=PaperRecipe(), device=None, pilot_epochs=None, fused=False):
    """Fit the same normalized one-step loss as the paper.
    
    The pilot argument exposes a prefix of the fixed 500-epoch schedule solely
    for timing. Use the default for training a model.
    """
    device = compute_device() if device is None else torch.device(device)
    batches = int(np.ceil(len(transitions.q) / recipe.batch_size))
    n_epochs = recipe.epochs if pilot_epochs is None else pilot_epochs
    if not 1 <= n_epochs <= recipe.epochs:
        raise ValueError("A timing prefix must stay within the registered schedule")
    x_grid = transitions.q @ plant.sine.T
    a = transitions.a
    delta_grid = (transitions.y - transitions.q) @ plant.sine.T
    scales = tuple(max(np.finfo(np.float64).tiny, float(np.sqrt(np.square(x).mean())))
                   for x in (x_grid, a, delta_grid))
    x = torch.tensor(np.concatenate((x_grid/scales[0], a/scales[1]), axis=-1), device=device)
    y = torch.tensor(delta_grid/scales[2], device=device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = PaperFNO(plant.sine, plant.grid, scales, recipe=recipe, n_actions=a.shape[1])
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, fused=True if fused else None)
    shuffler = torch.Generator().manual_seed(seed)
    milestones = [round(frac * recipe.epochs) for frac in (0.50, 0.75, 0.90)]
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    synchronize()
    start = perf_counter()
    for epoch in range(n_epochs):
        optimizer.param_groups[0]["lr"] = 1e-3 * 0.5 ** sum(epoch >= at for at in milestones)
        for batch in torch.randperm(len(x), generator=shuffler).split(recipe.batch_size):
            indices = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = (model.grid_increment(x[indices]) - y[indices]).square().mean()
            loss.backward()
            optimizer.step()
    synchronize()
    elapsed = perf_counter() - start
    model.eval().requires_grad_(False)
    return model, {"epochs": n_epochs, "updates": n_epochs * batches, "seconds": elapsed,
                   "device": str(device), "width": recipe.width, "layers": recipe.layers,
                   "projection": recipe.projection, "adam_fused": fused}
