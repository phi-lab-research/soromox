"""Physical inertia and motion columns at a projected configuration."""

from typing import NamedTuple

from jax import Array


class DenseInertia(NamedTuple):
    """Physical matrix and center motion maps evaluated during projection."""

    matrix: Array
    """Generalized inertia including armature."""
    columns: Array
    """World angular and linear motion columns per mass center."""


class RecursiveInertia(NamedTuple):
    """Local kinetic blocks and motion maps before implicit corrections and elimination."""

    blocks: Array
    """One physical inertia block per branch, including armature."""
    columns: Array
    """Compressed angular and linear motion columns at each node origin."""
