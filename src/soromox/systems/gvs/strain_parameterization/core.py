"""Contract for a link's strain increment in physical strain units."""

from abc import abstractmethod

import equinox as eqx
from jax import Array


class StrainParameterization(eqx.Module):
    """Map link coordinates to a six-component strain increment.

    Numeric parameters belong in array leaves; layout choices belong in static
    fields. ``s_normalized`` runs from zero to one along the reference link.
    The component order is ``(kappa_x, kappa_y, kappa_z, sigma_x, sigma_y,
    sigma_z)``. The link owns the reference strain, added by the model.

    Implementations must support JAX transformations. Native Warp execution
    requires a separate adapter. General parameterizations support JAX sampling
    and mechanics.
    """

    @property
    @abstractmethod
    def num_coordinates(self) -> int:
        """Number of link coordinates, fixed for this parameterization."""

    @property
    @abstractmethod
    def coordinate_names(self) -> tuple[str, ...]:
        """Names in the same order as the entries of ``q``."""

    @abstractmethod
    def increment(self, s_normalized: Array, q: Array) -> Array:
        """Return the physical strain increment, shape ``(6,)``."""
