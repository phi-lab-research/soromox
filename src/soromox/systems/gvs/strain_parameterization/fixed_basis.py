"""Configuration-independent strain bases using GVS basis kernels."""

from numbers import Integral

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from soromox.systems._strain_components import SPATIAL, validate_strain_components
from soromox.systems.gvs import strain_bases

from .core import StrainParameterization

_BASIS_FUNCTIONS = {
    "monomial": strain_bases.B_Monomial,
    "legendre": strain_bases.B_LegendrePolynomial,
    "chebyshev": strain_bases.B_Chebychev,
    "fourier": strain_bases.B_Fourier,
    "gaussian": strain_bases.B_Gaussian,
    "imq": strain_bases.B_IMQ,
}


class FixedBasisStrainParameterization(StrainParameterization):
    """A spatial basis independent of configuration, with coordinates as weights.

    The basis varies with the normalized backbone coordinate. Its family may
    contain higher-order polynomials; the increment is ``B(s_normalized) @ q``.

    ``order`` is a nonnegative integer or one integer per selected component.
    Components must follow canonical strain order. Each component contributes
    ``order + 1`` coordinates (``2 * order + 1`` for Fourier, ordered constant,
    cos(1), sin(1), ...). Gaussian and IMQ centers and widths use fixed spatial centers and widths.
    """

    family: str = eqx.field(static=True)
    strain_components: tuple[str, ...] = eqx.field(static=True)
    order: tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self,
        *,
        family: str = "legendre",
        strain_components: tuple[str, ...],
        order: int | tuple[int, ...] = 0,
    ) -> None:
        """Construct the component from its physical and structural inputs.

        Args:
            family: Fixed basis family name.
            strain_components: Unique strain component names in canonical order.
            order: Per-component basis order, or a scalar order broadcast to all
                components.

        Returns:
            None. Initializes the instance and validates its static layout.
        """
        family = family.lower()
        if family not in _BASIS_FUNCTIONS:
            raise ValueError(f"Unknown strain basis family {family!r}.")
        strain_components = validate_strain_components(strain_components)
        orders = (
            (order,) * len(strain_components)
            if isinstance(order, Integral)
            else tuple(order)
        )
        if len(orders) != len(strain_components) or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value < 0
            for value in orders
        ):
            raise ValueError(
                "order must contain one nonnegative integer per component."
            )
        self.family = family
        self.strain_components = strain_components
        self.order = tuple(int(value) for value in orders)

    @property
    def widths(self) -> tuple[int, ...]:
        """Number of coordinates for each selected component.

        Returns:
            Number of basis columns for each selected strain component.
        """
        multiplier = 2 if self.family == "fourier" else 1
        return tuple(multiplier * order + 1 for order in self.order)

    @property
    def num_coordinates(self) -> int:
        """Return the static link-coordinate count.

        Returns:
            Static number of active link configuration coordinates.
        """
        return sum(self.widths)

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        """Return names in public coordinate order.

        Returns:
            Names in exactly the same order as the public coordinate vector.
        """
        return tuple(
            f"{component}[{slot}]"
            for component, width in zip(
                self.strain_components, self.widths, strict=True
            )
            for slot in range(width)
        )

    @property
    def strain_selector(self) -> tuple[int, ...]:
        """Canonical six-component activation mask for execution lowering.

        Returns:
            Six-component boolean selector in angular-first strain order.
        """
        return tuple(int(component in self.strain_components) for component in SPATIAL)

    @property
    def basis_order(self) -> tuple[int, ...]:
        """Orders in canonical strain-row order for execution lowering.

        Returns:
            Per-strain-component basis order in angular-first order.
        """
        orders = dict(zip(self.strain_components, self.order, strict=True))
        return tuple(orders.get(component, 0) for component in SPATIAL)

    def basis(self, s_normalized: Array) -> Array:
        """Return active basis columns in public order, without dynamic row loops.

        Args:
            s_normalized: Reference link abscissa divided by link length, in ``[0, 1]``.

        Returns:
            Fixed strain basis, shape ``(6, num_coordinates)``.
        """
        return self._basis_pair(s_normalized)[0]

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
        return self.basis(s_normalized) @ q

    def basis_derivative(self, s_normalized: Array) -> Array:
        """Differentiate the basis with respect to normalized backbone abscissa.

        Args:
            s_normalized: Reference link abscissa divided by link length, in ``[0, 1]``.

        Returns:
            Derivative of the fixed basis with respect to normalized abscissa, shape
            ``(6, num_coordinates)``.
        """
        return self._basis_pair(s_normalized)[1]

    def _basis_pair(self, s_normalized: Array) -> tuple[Array, Array]:
        """Evaluate active values and derivatives using static component widths.

        Small polynomial recurrences are unrolled to avoid GPU loop launches.
        Higher orders retain a bounded scan to control compilation size. JIT
        removes derivative work from callers requesting values only.

        Args:
            s_normalized: Reference link abscissa divided by link length, in ``[0, 1]``.

        Returns:
            Fixed basis and normalized-abscissa derivative, each shape ``(6,
            num_coordinates)``.
        """
        # Use the configured floating dtype for basis matrices, including
        # when the caller supplies an integer or lower-precision abscissa.
        s_normalized = jnp.asarray(s_normalized, dtype=float)
        blocks, derivative_blocks = [], []
        for component, order, width in zip(
            self.strain_components, self.order, self.widths, strict=True
        ):
            if self.family == "monomial":
                pair = strain_bases._monomial_slots(s_normalized, width)
            elif self.family in ("legendre", "chebyshev"):
                family = "chebychev" if self.family == "chebyshev" else self.family
                pair = strain_bases._polynomial_slots(
                    s_normalized, width, family, unroll=width <= 8
                )
            elif self.family == "fourier":
                pair = strain_bases._fourier_slots(s_normalized, width)
            elif self.family == "gaussian":
                pair = strain_bases._gaussian_slots(s_normalized, order, width)
            else:
                pair = strain_bases._imq_slots(s_normalized, order, width)
            values, derivatives = pair
            row = SPATIAL.index(component)
            blocks.append(jnp.zeros((6, width), dtype=values.dtype).at[row].set(values))
            derivative_blocks.append(
                jnp.zeros((6, width), dtype=derivatives.dtype).at[row].set(derivatives)
            )
        if not blocks:
            empty = jnp.zeros(
                (6, 0), dtype=jnp.asarray(s_normalized, dtype=float).dtype
            )
            return empty, empty
        return jnp.concatenate(blocks, axis=1), jnp.concatenate(
            derivative_blocks, axis=1
        )
