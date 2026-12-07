import pytest
import torch

from cls_tutorial.compact_fno import CompactFNO, FourierStack
from cls_tutorial.plant import make_plant
from cls_tutorial.recipe import Recipe


def test_composed_spectral_layers_match_explicit_fft_layers():
    torch.manual_seed(12)
    stack = FourierStack(3, 8, 2, 16)
    fields = torch.randn((5, 3, 72), dtype=torch.float64, requires_grad=True)
    values = stack.lift(fields.transpose(1, 2))
    for pointwise, weights in zip(stack.local, stack.spectrum, strict=True):
        spectrum = torch.fft.rfft(values.transpose(1, 2), norm="forward")
        rotated = torch.einsum("bif,fio->bof", spectrum[..., :16], torch.view_as_complex(weights))
        spectral = torch.fft.irfft(rotated, n=72, norm="forward").transpose(1, 2)
        values = pointwise(values) + spectral
    reference = stack.project(values).squeeze(-1)
    computed = stack(fields)
    torch.testing.assert_close(computed, reference, atol=2e-13, rtol=1e-11)
    parameters = (fields, *stack.parameters())
    grads = torch.autograd.grad(computed.square().mean(), parameters)
    ref_grads = torch.autograd.grad(reference.square().mean(), parameters)
    for actual, target in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(actual, target, atol=2e-13, rtol=1e-11)


@pytest.mark.parametrize("groups", [(1, 1, 1, 1), (1, 1, 2), (2, 2)])
def test_frozen_affine_folding_preserves_fno_and_gradients(groups):
    plant = make_plant()
    torch.manual_seed(32)
    model = CompactFNO(plant.sine, (0.125, 22.118, 0.02), 8, groups)
    frozen = model.freeze()
    q = torch.randn(5, 64, dtype=torch.float64, requires_grad=True)
    a = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    actual, expected = frozen(q, a), model(q, a)
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=1e-10)
    grads = torch.autograd.grad(actual.square().mean(), (q, a))
    references = torch.autograd.grad(expected.square().mean(), (q, a))
    for grad, reference in zip(grads, references, strict=True):
        torch.testing.assert_close(grad, reference, atol=2e-12, rtol=1e-10)


def test_recipe_disallows_short_training():
    with pytest.raises(ValueError, match="locks training"):
        Recipe("short", "paper", 64, 128, epochs=499)
