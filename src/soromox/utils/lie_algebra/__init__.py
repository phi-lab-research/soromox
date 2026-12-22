"""Load the JAX operators separately from the shared coefficient tables."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import constant_strain, jacobian_coefficients, se2, se3, so2, so3

__all__ = [
    "constant_strain",
    "jacobian_coefficients",
    "se2",
    "se3",
    "so2",
    "so3",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(name)
    return import_module(f".{name}", __name__)
