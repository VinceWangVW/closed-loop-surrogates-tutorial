"""Describe the paper training schedule and the candidate Fourier architecture."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Recipe:
    name: str
    family: str
    width: int
    projection: int
    groups: tuple[int, ...] = ()
    epochs: int = 500
    batch_size: int = 256
    modes: int = 16

    def __post_init__(self):
        object.__setattr__(self, "groups", tuple(self.groups))
        if self.epochs != 500 or self.batch_size != 256 or self.modes != 16:
            raise ValueError("The qualification locks training and Fourier-mode settings")
        if self.family == "compact" and sum(self.groups) != 4:
            raise ValueError("The compact model must retain four Fourier blocks")
