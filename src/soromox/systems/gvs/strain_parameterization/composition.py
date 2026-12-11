"""Add strain increments while preserving independent coordinate blocks."""

import jax.numpy as jnp
from jax import Array

from .core import StrainParameterization


class SumStrainParameterization(StrainParameterization):
    """Sum constituent increments; the sampling boundary adds reference strain once.

    Coordinates concatenate in constituent order. Components may overlap;
    composition does not guarantee that the coordinates are independent.
    """

    parameterizations: tuple[StrainParameterization, ...]

    def __init__(self, *parameterizations: StrainParameterization):
        """Construct the component from its physical and structural inputs.

        Args:
            parameterizations: Child strain parameterizations, concatenated in the
            supplied coordinate order.

        Returns:
            None. Initializes the instance and validates its static layout.
        """
        if not parameterizations or any(
            not isinstance(p, StrainParameterization) for p in parameterizations
        ):
            raise ValueError(
                "SumStrainParameterization requires one or more strain parameterizations."
            )
        self.parameterizations = tuple(parameterizations)

    @property
    def num_coordinates(self) -> int:
        """Return the static link-coordinate count.

        Returns:
            Static number of active link configuration coordinates.
        """
        return sum(p.num_coordinates for p in self.parameterizations)

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        """Return names in public coordinate order.

        Returns:
            Names in exactly the same order as the public coordinate vector.
        """
        return tuple(
            f"{i}.{name}"
            for i, p in enumerate(self.parameterizations)
            for name in p.coordinate_names
        )

    def increment(self, s_normalized: Array, q: Array) -> Array:
        """Evaluate the physical strain increment at a normalized abscissa.

        Args:
            s_normalized: Reference link abscissa divided by link length, in ``[0, 1]``.
            q: Active link coordinates, shape ``(num_coordinates,)``.

        Returns:
            Physical strain increment, shape ``(6,)``, excluding reference strain.
        """
        q = jnp.asarray(q)
        if q.shape != (self.num_coordinates,):
            raise ValueError(f"q must have shape ({self.num_coordinates},).")
        value = jnp.zeros(6, dtype=q.dtype)
        offset = 0
        for p in self.parameterizations:
            value = value + p.increment(
                s_normalized, q[offset : offset + p.num_coordinates]
            )
            offset += p.num_coordinates
        return value
