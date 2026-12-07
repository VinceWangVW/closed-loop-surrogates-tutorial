"""Recipe locked by three solver-only trials before feedback fitting."""

from .recipe import Recipe


RECIPE = Recipe(
    name='compact-64-1111',
    family='compact',
    width=64,
    projection=1,
    groups=(1, 1, 1, 1),
    epochs=500,
    batch_size=256,
    modes=16,
)
