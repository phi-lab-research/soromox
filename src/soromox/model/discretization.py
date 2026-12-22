"""Geometric variable strain discretizations for individual rod links."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import prod

from .quadrature import GaussLegendre, QuadratureLayout, _integer

_COMPONENTS = ("kappa_x", "kappa_y", "kappa_z", "sigma_x", "sigma_y", "sigma_z")
_XY_COMPONENTS = ("kappa_z", "sigma_x", "sigma_y")


@dataclass(frozen=True, slots=True)
class LegendreBasis:
    """Describe independent Legendre coefficients in each strain cell.

    Use the ordinary Legendre polynomials on [-1, 1] from cell start to end.
    Each coefficient has the units of its strain component.

    Args:
        order: Maximum degree, including degree zero.
        strain_components: Nonempty subset of kappa_x, kappa_y, kappa_z
            [rad/m], sigma_x, sigma_y, sigma_z [dimensionless], in that order.

    Raises:
        ValueError: If the degree or component sequence is invalid.
    """

    order: int
    """Largest polynomial degree per active component."""
    strain_components: tuple[str, ...] = _COMPONENTS
    """Active components in canonical strain order."""

    def __post_init__(self) -> None:
        """Freeze the component sequence and check canonical order."""
        object.__setattr__(self, "order", _integer(self.order, "order", minimum=0))
        components = tuple(self.strain_components)
        if not components or components != tuple(
            c for c in _COMPONENTS if c in components
        ):
            raise ValueError(
                "strain_components must be a nonempty, unique subset in order "
                f"{_COMPONENTS}"
            )
        object.__setattr__(self, "strain_components", components)


@dataclass(frozen=True, slots=True, kw_only=True)
class GVS:
    """Choose a strain basis, partition and integration rule for a backbone.

    Args:
        basis: Strain increments relative to the reference field. None fixes
            the reference shape and gives zero strain coordinates.
        cells: Number of equal cells, each with its own coefficients.
        quadrature: Spatial integration rule used within each cell.

    Raises:
        TypeError: If the basis or integration rule is unsupported.
        ValueError: If the cell count is invalid or a rigid link is subdivided
            into more than one strain cell.
    """

    basis: LegendreBasis | None
    """Basis shared by all cells, or None for a rigid shape."""
    cells: int = 1
    """Number of independent sets of coefficients."""
    quadrature: GaussLegendre = GaussLegendre()
    """Rule for distributed loads, inertia and internal routing."""

    def __post_init__(self) -> None:
        """Validate the partition independently of the physical link."""
        if self.basis is not None and not isinstance(self.basis, LegendreBasis):
            raise TypeError("Expected a LegendreBasis or None")
        object.__setattr__(self, "cells", _integer(self.cells, "cells"))
        if self.basis is None and self.cells != 1:
            raise ValueError("A rigid link has one integration region")
        if not isinstance(self.quadrature, GaussLegendre):
            raise TypeError("Expected GaussLegendre quadrature")

    @classmethod
    def rigid(cls, *, quadrature: GaussLegendre = GaussLegendre()) -> GVS:
        """Keep the reference geometry without deformation coordinates.

        Args:
            quadrature: Rule for sampling the fixed shape.

        Returns:
            An empty strain basis on one integration region.
        """
        return cls(basis=None, quadrature=quadrature)

    @classmethod
    def legendre(
        cls,
        *,
        order: int,
        cells: int = 1,
        strain_components: Sequence[str] = _COMPONENTS,
        quadrature: GaussLegendre = GaussLegendre(),
    ) -> GVS:
        """Select a polynomial strain increment on each cell.

        Args:
            order: Nonnegative polynomial degree. Zero gives constant increments.
            cells: Positive number of equal cells per link.
            strain_components: Active components in canonical order.
            quadrature: Integration rule. Build requires at least order + 1
                nodes per cell before additional physical splits.

        Returns:
            A discretization ordered by cell, component and increasing degree.

        Raises:
            ValueError: If the order, partition or component sequence is invalid.
        """
        return cls(
            basis=LegendreBasis(order, tuple(strain_components)),
            cells=cells,
            quadrature=quadrature,
        )

    @property
    def coefficient_shape(self) -> tuple[int, int, int]:
        """Describe the row-major layout of the strain block.

        Returns:
            Counts of cells, active components and degrees, in that order.
            The last axis varies fastest. A rigid link has shape (1, 0, 0).
        """
        if self.basis is None:
            return 1, 0, 0
        return self.cells, len(self.basis.strain_components), self.basis.order + 1

    @property
    def num_coordinates(self) -> int:
        """Count strain coefficients on this link.

        Returns:
            Width of the strain block in both configuration and velocity.
        """
        return prod(self.coefficient_shape)

    def _resolve(
        self, *, strain_plane: str | None, breakpoints: tuple[float, ...]
    ) -> QuadratureLayout:
        """Check link restrictions and resolve the reference grid.

        Args:
            strain_plane: Permitted local plane or None for spatial motion.
            breakpoints: Interior physical splits in normalized link coordinates.

        Returns:
            Grid shared by all users of this link's spatial layout.

        Raises:
            ValueError: If the basis violates the plane or lacks enough nodes.
        """
        if self.basis is not None:
            if strain_plane == "xy" and not set(self.basis.strain_components).issubset(
                _XY_COMPONENTS
            ):
                raise ValueError(f"strain_plane='xy' only permits {_XY_COMPONENTS}")
            if (
                self.quadrature.points * self.quadrature.intervals
                < self.basis.order + 1
            ):
                raise ValueError(
                    "Legendre quadrature requires at least order + 1 nodes per cell"
                )
        return self.quadrature.resolve(cells=self.cells, breakpoints=breakpoints)
