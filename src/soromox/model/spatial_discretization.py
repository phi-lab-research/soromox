"""Geometric variable strain discretizations for individual rod links."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import prod

import numpy as np

from .quadrature import GaussLegendre, QuadratureLayout, _integer

_COMPONENTS = ("kappa_x", "kappa_y", "kappa_z", "sigma_x", "sigma_y", "sigma_z")
_XY_COMPONENTS = ("kappa_z", "sigma_x", "sigma_y")


@dataclass(frozen=True, slots=True, kw_only=True)
class StrainBasis(ABC):
    """Describe independent strain modes in each strain cell.

    Each family defines how many modes it provides and how to sample them
    on the local interval [-1, 1]. Components share the same mode ordering.

    Args:
        strain_components: Nonempty subset of kappa_x, kappa_y, kappa_z
            [rad/m], sigma_x, sigma_y, sigma_z [dimensionless], in that order.
        normalize_rotation: Divide angular modes by the current reference link length.
        mode_counts: Number of leading modes used per component.

    Raises:
        ValueError: If the components or mode counts are invalid.
    """

    strain_components: tuple[str, ...] = _COMPONENTS
    """Active components in canonical strain order."""

    normalize_rotation: bool = field(default=False, kw_only=True)
    """Represent integrated angular strain in radians."""
    mode_counts: tuple[int, ...] | None = field(default=None, kw_only=True)
    """Independent coordinate counts in active component order."""

    def __post_init__(self) -> None:
        """Freeze the component sequence and check canonical order."""
        components = tuple(self.strain_components)
        if not components or components != tuple(
            c for c in _COMPONENTS if c in components
        ):
            raise ValueError(
                "strain_components must be a nonempty, unique subset in order "
                f"{_COMPONENTS}"
            )
        object.__setattr__(self, "strain_components", components)

        if type(self.normalize_rotation) is not bool:
            raise TypeError("normalize_rotation must be boolean")
        num_modes = _integer(self.num_modes, "number of modes")
        counts = self.mode_counts
        if counts is None:
            counts = (num_modes,) * len(components)
        counts = tuple(_integer(k, "mode count") for k in counts)
        if len(counts) != len(components) or max(counts) != num_modes:
            raise ValueError("Supply one mode count per component and use every mode")
        object.__setattr__(self, "mode_counts", counts)

    @property
    @abstractmethod
    def num_modes(self) -> int:
        """Count the modes available to each strain component.

        Returns:
            Number of columns produced by sampling the basis.
        """

    @property
    def minimum_quadrature_points(self) -> int:
        """Specify the minimum number of integration nodes per cell.

        Returns:
            One point per independent mode unless the family requires more.
        """
        return self.num_modes

    @property
    def columns(self) -> tuple[tuple[int, int], ...]:
        """Resolve local strain axes and mode rows.

        Returns:
            Pairs in generalized coordinate order within one cell.
        """
        return tuple(
            (_COMPONENTS.index(c), j)
            for c, n in zip(self.strain_components, self.mode_counts, strict=True)
            for j in range(n)
        )

    def tabulate(self, coordinates: np.ndarray) -> np.ndarray:
        """Check the basis samples before creating native tables.

        Args:
            coordinates: Grid of local cell coordinates.

        Returns:
            Finite values with the original grid axes and one final mode axis.

        Raises:
            ValueError: If the sampling rule returns invalid values or dimensions.
        """
        values = np.asarray(self.sample(coordinates.reshape(-1)), dtype=float)
        if (
            values.shape != (coordinates.size, self.num_modes)
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                "Expected finite basis samples of shape (points, num_modes)"
            )
        return values.reshape(*coordinates.shape, self.num_modes)

    @abstractmethod
    def sample(self, coordinates: np.ndarray) -> np.ndarray:
        """Evaluate unscaled modes at the given material coordinates.

        Args:
            coordinates: Local cell coordinates in [-1, 1].

        Returns:
            Values with one trailing axis for modes.
        """


@dataclass(frozen=True, slots=True)
class LegendreBasis(StrainBasis):
    """Use ordinary Legendre polynomials in ascending degree order.

    Args:
        order: Highest degree included.
        strain_components: Active strain components in canonical order.
        normalize_rotation: Scale angular rows by inverse link length.
        mode_counts: Number of leading degrees for each component.
    """

    order: int
    """Highest degree of the Legendre expansion."""

    def __post_init__(self) -> None:
        """Validate the degree before computing the number of modes."""
        object.__setattr__(self, "order", _integer(self.order, "order", minimum=0))
        StrainBasis.__post_init__(self)

    @property
    def num_modes(self) -> int:
        """Count the polynomials including the constant term.

        Returns:
            One mode per degree from zero through order.
        """
        return self.order + 1

    def sample(self, coordinates: np.ndarray) -> np.ndarray:
        """Evaluate ordinary Legendre polynomials on a material grid.

        Args:
            coordinates: Local cell coordinates in [-1, 1].

        Returns:
            Values with a trailing axis in ascending degree order.
        """
        return np.polynomial.legendre.legvander(coordinates, self.order)


@dataclass(frozen=True, slots=True)
class PolynomialBasis(StrainBasis):
    """Register named polynomial modes locally on a discretization.

    Args:
        order: Maximum polynomial degree, at least one.
        strain_components: Active strain components in canonical order.
        normalize_rotation: Scale angular rows by inverse link length.
        mode_counts: Number of leading modes for each component.
        name: Identifier for this basis.
        coefficients: Full row rank matrix. Row i contains the ordinary Legendre
            coefficients of mode i on the cell interval [-1, 1].

    Raises:
        ValueError: For missing names, invalid orders or dependent modes.
    """

    order: int
    """Maximum degree of the supplied polynomials."""
    name: str = field(default="", kw_only=True)
    """User supplied identifier."""
    coefficients: tuple[tuple[float, ...], ...] = field(default=(), kw_only=True)
    """Rows mapping the Legendre vector to the user modes."""

    def __post_init__(self) -> None:
        """Validate and freeze the change of basis before backend preparation."""
        object.__setattr__(self, "order", _integer(self.order, "order", minimum=0))
        matrix = np.asarray(self.coefficients, dtype=float)
        if matrix.ndim != 2 or not len(matrix):
            raise ValueError("Expected a nonempty matrix of mode coefficients")
        object.__setattr__(self, "coefficients", tuple(map(tuple, matrix.tolist())))
        StrainBasis.__post_init__(self)
        if not self.name.strip() or self.order == 0:
            raise ValueError("A named polynomial basis requires positive order")
        if (
            matrix.shape[1] != self.order + 1
            or not np.isfinite(matrix).all()
            or np.linalg.matrix_rank(matrix) != self.num_modes
        ):
            raise ValueError("Expected a finite full rank matrix of independent rows")

    @property
    def num_modes(self) -> int:
        """Count independent polynomial modes.

        Returns:
            Number of rows in the coefficient matrix.
        """
        return len(self.coefficients)

    def sample(self, coordinates: np.ndarray) -> np.ndarray:
        """Evaluate the supplied combinations of Legendre polynomials.

        Args:
            coordinates: Local cell coordinates in [-1, 1].

        Returns:
            Values with a trailing axis in coefficient row order.
        """
        return (
            np.polynomial.legendre.legvander(coordinates, self.order)
            @ np.asarray(self.coefficients).T
        )

    @property
    def minimum_quadrature_points(self) -> int:
        """Resolve the integration requirement for reduced high degree modes.

        Returns:
            One point per polynomial degree including the constant term.
        """
        return self.order + 1

    @classmethod
    def interpolate(
        cls,
        function: Callable[[np.ndarray], np.ndarray],
        *,
        name: str,
        order: int,
        strain_components: Sequence[str] = _COMPONENTS,
        normalize_rotation: bool = False,
    ) -> PolynomialBasis:
        """Approximate user modes at Gauss nodes during model construction.

        Args:
            function: Map local cell nodes to a matrix of node rows and mode columns.
            name: Identifier for the polynomial approximation.
            order: Polynomial interpolation degree.
            strain_components: Active strain components.
            normalize_rotation: Divide angular modes by the reference link length.

        Returns:
            Frozen coefficients evaluated identically on both backends.
        """
        nodes, _ = np.polynomial.legendre.leggauss(_integer(order, "order") + 1)
        values = np.asarray(function(nodes), dtype=float)
        if values.ndim != 2 or values.shape[0] != len(nodes):
            raise ValueError("Supply one row per interpolation node")
        rows = np.polynomial.legendre.legfit(nodes, values, order).T
        return cls(
            order,
            strain_components=tuple(strain_components),
            name=name,
            coefficients=tuple(map(tuple, rows)),
            normalize_rotation=normalize_rotation,
        )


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

    basis: StrainBasis | None
    """Basis shared by all cells, or None for a rigid shape."""
    cells: int = 1
    """Number of independent sets of coefficients."""
    quadrature: GaussLegendre = GaussLegendre()
    """Rule for distributed loads, inertia and internal routing."""

    def __post_init__(self) -> None:
        """Validate the partition independently of the physical link."""
        if self.basis is not None and not isinstance(self.basis, StrainBasis):
            raise TypeError("Expected a StrainBasis or None")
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
        normalize_rotation: bool = False,
        strain_components: Sequence[str] = _COMPONENTS,
        quadrature: GaussLegendre = GaussLegendre(),
    ) -> GVS:
        """Select a polynomial strain increment on each cell.

        Args:
            order: Nonnegative polynomial degree. Zero gives constant increments.
            cells: Positive number of equal cells per link.
            normalize_rotation: Divide angular modes by the current reference link length.
            strain_components: Active components in canonical order.
            quadrature: Integration rule. Build requires at least order + 1
                nodes per cell before additional physical splits.

        Returns:
            A spatial discretization ordered by cell, component and degree.

        Raises:
            ValueError: If the order, partition or component sequence is invalid.
        """
        return cls(
            basis=LegendreBasis(
                order,
                strain_components=tuple(strain_components),
                normalize_rotation=normalize_rotation,
            ),
            cells=cells,
            quadrature=quadrature,
        )

    @property
    def is_constant(self) -> bool:
        """Identify the constant strain integration shortcut.

        Returns:
            True for rigid links and the built-in unit mode.
        """
        return self.basis is None or (
            type(self.basis) is LegendreBasis and self.basis.order == 0
        )

    @property
    def normalize_rotation(self) -> bool:
        """Determine the units of angular coordinates.

        Returns:
            True for integrated angles in radians.
        """
        return self.basis is not None and self.basis.normalize_rotation

    @property
    def coefficient_shape(self) -> tuple[int, ...]:
        """Describe the row-major layout of the strain block.

        Returns:
            Counts of cells, active components and modes, in that order.
            Unequal widths use a flat coordinate axis per cell. A rigid link has shape (1, 0, 0).
        """
        if self.basis is None:
            return 1, 0, 0
        counts = self.basis.mode_counts
        if len(set(counts)) > 1:
            return self.cells, sum(counts)
        return self.cells, len(counts), counts[0]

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
                < self.basis.minimum_quadrature_points
            ):
                raise ValueError(
                    f"Quadrature requires at least {self.basis.minimum_quadrature_points} nodes per cell for this basis"
                )
        return self.quadrature.resolve(cells=self.cells, breakpoints=breakpoints)
