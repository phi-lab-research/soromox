"""Configuration-dependent strain parameterizations with explicit shape coordinates."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from .core import StrainParameterization
from .fixed_basis import COMPONENTS


class _ComponentStrain(StrainParameterization):
    components: tuple[str, ...] = eqx.field(static=True)

    def __init__(self, *, components: tuple[str, ...]):
        """Construct the component from its physical and structural inputs.

        Args:
            components: Unique strain component names in public coordinate order.

        Returns:
            None. Initializes the instance and validates its static layout.
        """
        components = tuple(components)
        if len(set(components)) != len(components) or any(
            c not in COMPONENTS for c in components
        ):
            raise ValueError("components must contain unique strain component names.")
        self.components = components

    @property
    def num_coordinates(self) -> int:
        """Return the static link-coordinate count.

        Returns:
            Static number of active link configuration coordinates.
        """
        return 3 * len(self.components)

    def _coordinates(self, q):
        """Unpack the three coordinates of each selected strain component.

        Args:
            q: Active link coordinates, shape ``(num_coordinates,)``.

        Returns:
            Amplitude, shape-scale, and center arrays in selected component order.
        """
        q = jnp.asarray(q)
        if q.shape != (self.num_coordinates,):
            raise ValueError(f"q must have shape ({self.num_coordinates},).")
        return q.reshape(len(self.components), 3).T

    def _assemble(self, values):
        """Scatter selected component values into angular-first strain order.

        Args:
            values: One scalar strain contribution per selected component.

        Returns:
            Six-component strain vector with zeros in unselected rows.
        """
        rows = jnp.asarray(
            [COMPONENTS.index(c) for c in self.components], dtype=jnp.int32
        )
        return (
            jnp.zeros(6, dtype=values.dtype).at[rows].set(values, unique_indices=True)
        )


class SigmoidStrainParameterization(_ComponentStrain):
    """Configuration-dependent sigmoid strain with amplitude, slope, and center.

    Each component is ``amplitude * sigmoid(-slope * (s_normalized - center))``.

    Coordinates are (amplitude, slope, center), in supplied component order.
    Slope and center are dimensionless; amplitude has the component's physical
    strain units. Zero amplitude or slope produces rank-deficient coordinates.
    Signed slopes are supported. Use a finite nonzero slope and amplitude when
    an identifiable shape is required.
    """

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        """Return names in public coordinate order.

        Returns:
            Names in exactly the same order as the public coordinate vector.
        """
        return tuple(
            f"{c}.{name}"
            for c in self.components
            for name in ("amplitude", "slope", "center")
        )

    def increment(self, s_normalized: Array, q: Array) -> Array:
        """Evaluate the physical strain increment at a normalized abscissa.

        Args:
            s_normalized: Reference link abscissa divided by link length, in ``[0, 1]``.
            q: Active link coordinates, shape ``(num_coordinates,)``.

        Returns:
            Physical strain increment, shape ``(6,)``, excluding reference strain.
        """
        amplitude, slope, center = self._coordinates(q)
        return self._assemble(
            amplitude * jax.nn.sigmoid(-slope * (s_normalized - center))
        )


class GaussianPulseStrainParameterization(_ComponentStrain):
    """Configuration-dependent Gaussian strain with amplitude, width, and center.

    Each component is ``amplitude * exp(-width**2 * (s_normalized - center)**2)``.

    Coordinates are (amplitude, width, center) per component. Width is an
    inverse normalized spatial scale: larger magnitudes give narrower pulses.
    Signed widths describe the same shape. Zero amplitude or width gives a
    rank-deficient parameterization. Narrow pulses require finer quadrature.
    """

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        """Return names in public coordinate order.

        Returns:
            Names in exactly the same order as the public coordinate vector.
        """
        return tuple(
            f"{c}.{name}"
            for c in self.components
            for name in ("amplitude", "width", "center")
        )

    def increment(self, s_normalized: Array, q: Array) -> Array:
        """Evaluate the physical strain increment at a normalized abscissa.

        Args:
            s_normalized: Reference link abscissa divided by link length, in ``[0, 1]``.
            q: Active link coordinates, shape ``(num_coordinates,)``.

        Returns:
            Physical strain increment, shape ``(6,)``, excluding reference strain.
        """
        amplitude, width, center = self._coordinates(q)
        return self._assemble(
            amplitude * jnp.exp(-((width * (s_normalized - center)) ** 2))
        )
