"""Four Fourier blocks with narrow spatial activations for CPU walkthroughs."""


import torch
from torch import nn
from torch.nn import functional as F


class FourierStack(nn.Module):
    """Compose linear spectral and pointwise layers before applying the FFT map."""

    def __init__(self, in_channels, width, depth, modes):
        super().__init__()
        dtype = torch.float64
        self.modes = modes
        self.lift = nn.Linear(in_channels, width, bias=False, dtype=dtype)
        self.local = nn.ModuleList(nn.Linear(width, width, bias=False, dtype=dtype) for _ in range(depth))
        self.spectrum = nn.ParameterList()
        for _ in range(depth):
            weights = torch.empty(modes, width, width, 2, dtype=dtype)
            nn.init.normal_(weights, std=width**-0.5)
            self.spectrum.append(nn.Parameter(weights))
        self.project = nn.Linear(width, 1, dtype=dtype)

    def forward(self, fields):
        transform = torch.fft.rfft(fields, dim=-1, norm="forward").transpose(1, 2)
        low = self.lift.weight.T.to(transform.dtype).expand(self.modes, -1, -1)
        high = self.lift.weight.T
        for pointwise, fourier in zip(self.local, self.spectrum, strict=True):
            # Each real-space block discards the imaginary part of the DC mode.
            dc = (low[:1].real @ (pointwise.weight.T + fourier[:1, ..., 0])).to(transform.dtype)
            nonzero = low[1:] @ (pointwise.weight.T + torch.view_as_complex(fourier[1:]))
            low = torch.cat((dc, nonzero), dim=0)
            high = high @ pointwise.weight.T
        low_weights = (low @ self.project.weight.T.to(transform.dtype)).squeeze(-1)
        high_weights = (high @ self.project.weight.T).squeeze(-1)
        low_out = (transform[:, :self.modes] * low_weights).sum(dim=-1)
        high_out = (transform[:, self.modes:] * high_weights).sum(dim=-1)
        coefficients = torch.cat((low_out, high_out), dim=-1)
        return torch.fft.irfft(coefficients, n=fields.shape[-1], dim=-1, norm="forward") + self.project.bias


class CompactFNO(nn.Module):
    """Four spectral blocks with an input skip at each one-channel GELU."""

    def __init__(self, sine, scales, width, groups):
        super().__init__()
        self.register_buffer("sine", torch.as_tensor(sine, dtype=torch.float64))
        self.register_buffer("scales", torch.as_tensor(scales, dtype=torch.float64))
        self.action_lift = nn.Linear(3, 64, bias=False, dtype=torch.float64)
        self.state_lift = nn.Linear(8, 64, bias=False, dtype=torch.float64)
        self.stacks = nn.ModuleList(
            FourierStack(3 if index == 0 else 4, width, depth, 16)
            for index, depth in enumerate(groups)
        )

    def input_fields(self, q, a):
        fields = torch.stack((q @ self.sine.T, self.state_lift(q[:, :8]), self.action_lift(a)), dim=1)
        return F.pad(fields, (0, 8))

    def increment(self, q, a):
        fields = self.input_fields(q, a)
        hidden = self.stacks[0](fields)
        for stack in self.stacks[1:]:
            hidden = stack(torch.cat((fields, F.gelu(hidden)[:, None]), dim=1))
        return hidden[:, :64] @ self.sine

    def forward(self, q, a):
        sq, sa, sd = self.scales
        return q + sd * self.increment(q / sq, a / sa)

    @torch.no_grad()
    def freeze(self):
        """Compose only the affine maps, keeping each GELU and its derivatives."""
        self.eval().requires_grad_(False)
        sq, sa, sd = self.scales
        device = self.sine.device
        dtype = self.sine.dtype
        basis = torch.cat((self.sine.new_zeros(1, 67), torch.eye(67, device=device, dtype=dtype)))
        latent_basis = torch.eye(72, device=device, dtype=dtype)
        fields = self.input_fields(basis[:, :64], basis[:, 64:])
        matrices, hidden_maps = [], []
        for index, stack in enumerate(self.stacks):
            direct = stack(fields if index == 0 else torch.cat((fields, fields[:, :1] * 0), dim=1))
            terminal = index == len(self.stacks) - 1

            def output(y):
                return sd * (y[:, :64] @ self.sine) if terminal else y

            if index:
                path = torch.cat((fields.new_zeros(72, 3, 72), latent_basis[:, None]), dim=1)
                hidden_maps.append(output(stack(path) - direct[:1]))
            matrices.append(output(direct))
        matrix = torch.cat(matrices, dim=1)
        linear = matrix[1:] - matrix[:1]
        result = FrozenCompact(linear[:64] / sq, linear[64:] / sa, matrix[0], hidden_maps)
        rng = torch.Generator(device=device).manual_seed(1081)
        q = torch.randn(12, 64, device=device, dtype=dtype, generator=rng) * sq
        a = torch.randn(12, 3, device=device, dtype=dtype, generator=rng) * sa
        torch.testing.assert_close(result(q, a), self(q, a), atol=2e-12, rtol=1e-10)
        return result


class FrozenCompact(nn.Module):
    """The exact one-step predictor, with affine FFT operations folded into buffers."""

    def __init__(self, state, action, bias, hidden_maps):
        super().__init__()
        self.register_buffer("state", state.contiguous())
        self.register_buffer("action", action.contiguous())
        self.register_buffer("bias", bias.contiguous())
        for i, matrix in enumerate(hidden_maps):
            self.register_buffer(f"transition_{i}", matrix.contiguous())
        self.blocks = len(hidden_maps)
        self.splits = (72,) * self.blocks + (64,)

    def forward(self, q, a):
        direct = (q @ self.state + a @ self.action + self.bias).split(self.splits, dim=-1)
        hidden = direct[0]
        for i in range(self.blocks):
            hidden = direct[i + 1] + F.gelu(hidden) @ getattr(self, f"transition_{i}")
        return q + hidden
