"""Configuration-independent strain bases using the existing GVS kernels."""

from numbers import Integral

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from soromox.systems.gvs import strain_bases

from .core import StrainParameterization

COMPONENTS = ("kappa_x", "kappa_y", "kappa_z", "sigma_x", "sigma_y", "sigma_z")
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
    Components retain the supplied order. Each component contributes
    ``order + 1`` coordinates (``2 * order + 1`` for Fourier, ordered constant,
    cos(1), sin(1), ...). Gaussian and IMQ centers and widths retain the existing
    fixed basis convention; they are not moving, configuration-dependent fields.
    """

    family: str = eqx.field(static=True)
    components: tuple[str, ...] = eqx.field(static=True)
    order: tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self,
        *,
        family: str = "legendre",
        components: tuple[str, ...],
        order: int | tuple[int, ...] = 0,
    ) -> None:
        family = family.lower()
        components = tuple(components)
        if family not in _BASIS_FUNCTIONS:
            raise ValueError(f"Unknown strain basis family {family!r}.")
        if len(set(components)) != len(components) or any(
            component not in COMPONENTS for component in components
        ):
            raise ValueError("components must contain unique strain component names.")
        orders = (
            (order,) * len(components) if isinstance(order, Integral) else tuple(order)
        )
        if len(orders) != len(components) or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value < 0
            for value in orders
        ):
            raise ValueError(
                "order must contain one nonnegative integer per component."
            )
        self.family = family
        self.components = components
        self.order = tuple(int(value) for value in orders)

    @property
    def widths(self) -> tuple[int, ...]:
        """Number of coordinates for each selected component."""
        multiplier = 2 if self.family == "fourier" else 1
        return tuple(multiplier * order + 1 for order in self.order)

    @property
    def num_coordinates(self) -> int:
        return sum(self.widths)

    @property
    def coordinate_names(self) -> tuple[str, ...]:
        return tuple(
            f"{component}[{slot}]"
            for component, width in zip(self.components, self.widths, strict=True)
            for slot in range(width)
        )

    @property
    def strain_selector(self) -> tuple[int, ...]:
        """Canonical six-component activation mask for execution lowering."""
        return tuple(int(component in self.components) for component in COMPONENTS)

    @property
    def basis_order(self) -> tuple[int, ...]:
        """Orders in canonical strain-row order for execution lowering."""
        orders = dict(zip(self.components, self.order, strict=True))
        return tuple(orders.get(component, 0) for component in COMPONENTS)

    @property
    def column_order(self) -> tuple[int, ...]:
        """Canonical basis column indices in the public coordinate order."""
        widths = dict(zip(self.components, self.widths, strict=True))
        columns = {}
        offset = 0
        for component in COMPONENTS:
            width = widths.get(component, 0)
            columns[component] = tuple(range(offset, offset + width))
            offset += width
        return tuple(
            column for component in self.components for column in columns[component]
        )

    def basis(self, s_normalized: Array) -> Array:
        """Return the strain Jacobian, shape ``(6, num_coordinates)``."""
        if not self.num_coordinates:
            return jnp.zeros((6, 0), dtype=jnp.asarray(s_normalized, dtype=float).dtype)
        basis = _BASIS_FUNCTIONS[self.family](
            s_normalized,
            jnp.asarray(self.strain_selector),
            jnp.asarray(self.basis_order),
            self.num_coordinates,
        )
        return basis[:, jnp.asarray(self.column_order, dtype=jnp.int32)]

    def increment(self, s_normalized: Array, q: Array) -> Array:
        q = jnp.asarray(q)
        if q.shape != (self.num_coordinates,):
            raise ValueError(f"q must have shape ({self.num_coordinates},).")
        return self.basis(s_normalized) @ q

    def basis_derivative(self, s_normalized: Array) -> Array:
        """Differentiate the basis in normalized abscissa, in public column order.

        Assemble only active components using their static widths. This avoids
        scanning a padded six-row basis for each differentiated point query.
        """
        blocks = []
        for component, order, width in zip(
            self.components, self.order, self.widths, strict=True
        ):
            if self.family == "monomial":
                pair = strain_bases._monomial_slots(s_normalized, width)
            elif self.family in ("legendre", "chebyshev"):
                family = "chebychev" if self.family == "chebyshev" else self.family
                pair = strain_bases._polynomial_slots(s_normalized, width, family)
            elif self.family == "fourier":
                pair = strain_bases._fourier_slots(s_normalized, width)
            elif self.family == "gaussian":
                pair = strain_bases._gaussian_slots(s_normalized, order, width)
            else:
                pair = strain_bases._imq_slots(s_normalized, order, width)
            derivatives = pair[1]
            blocks.append(
                jnp.zeros((6, width), dtype=derivatives.dtype)
                .at[COMPONENTS.index(component)]
                .set(derivatives)
            )
        if not blocks:
            return jnp.zeros((6, 0), dtype=jnp.asarray(s_normalized, dtype=float).dtype)
        return jnp.concatenate(blocks, axis=1)
