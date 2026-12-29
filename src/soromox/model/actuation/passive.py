"""Passive coordinate impedance and unilateral cable declarations."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass

import numpy as np

from .._validation import _as_vector, _finite, _positive_scalar
from ..specs import _SCALAR, JointSpec, StrainCoordinate
from .transmissions import Tendon

_Matrix = tuple[tuple[float, ...], ...]


def _matrix(values: _Matrix, size: int, name: str) -> _Matrix:
    """Validate a passive coupling matrix.

    Args:
        values: Coefficients in declared coordinate order.
        size: Number of scalar targets.
        name: Matrix name for diagnostics.

    Returns:
        An immutable symmetric positive semidefinite matrix.

    Raises:
        ValueError: If shape, values, symmetry or passivity are invalid.
    """
    matrix = np.asarray(values, dtype=float)
    if matrix.shape != (size, size) or not np.isfinite(matrix).all():
        raise ValueError(f"Expected a finite {size} x {size} {name} matrix")
    scale = np.abs(matrix).max()
    if (
        not np.allclose(matrix, matrix.T, rtol=0, atol=1e-12 * scale)
        or np.linalg.eigvalsh(matrix)[0] < -1e-12 * scale
    ):
        raise ValueError(f"{name} must be symmetric positive semidefinite")
    return tuple(map(tuple, matrix.tolist()))


@dataclass(frozen=True, slots=True, eq=False)
class CoordinateImpedance:
    """Apply linear spring and damping forces to joint and strain coordinates.

    The element adds to the material elasticity of each link. The basis
    determines the units of its strain coefficients. A free or planar
    base pose cannot be selected.

    Args:
        name: Passive element name.
        coordinates: Scalar joints or strain coefficients in matrix order.
        rest: Unloaded values in the selected coordinate units, shape (n,).
        stiffness: Passive matrix [row effort per column position], shape (n, n).
        damping: Passive matrix [row effort per column velocity], shape (n, n).

    Raises:
        ValueError: If targets are invalid, repeat or have invalid coefficients.
    """

    name: str
    """Element name for diagnostics."""
    _: KW_ONLY
    coordinates: tuple[JointSpec | StrainCoordinate, ...]
    """Ordered scalar coordinates."""
    rest: tuple[float, ...]
    """Unloaded values in coordinate order."""
    stiffness: _Matrix
    """Symmetric positive semidefinite stiffness."""
    damping: _Matrix
    """Symmetric positive semidefinite damping."""

    def __post_init__(self) -> None:
        """Freeze the ordered coordinates, rest vector and coupling matrices."""
        coordinates = tuple(self.coordinates)
        if (
            not coordinates
            or any(
                not isinstance(target, StrainCoordinate)
                and not (isinstance(target, JointSpec) and target.kind in _SCALAR)
                for target in coordinates
            )
            or len(set(coordinates)) != len(coordinates)
        ):
            raise ValueError("Expected distinct scalar joints or strain coordinates")
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(
            self, "rest", _as_vector(self.rest, len(coordinates), "rest")
        )
        for key in ("stiffness", "damping"):
            object.__setattr__(
                self, key, _matrix(getattr(self, key), len(coordinates), key)
            )


@dataclass(frozen=True, slots=True, eq=False)
class ElasticTendon:
    """Declare a cable that can carry tension only when taut.

    Args:
        transmission: Tensile transmission supplying length and rate.
        rest_length: Positive unstretched length [m].
        stiffness: Nonnegative stiffness [N/m].
        damping: Nonnegative damping [N·s/m].

    Raises:
        TypeError: If the transmission cannot carry tension.
        ValueError: If a physical parameter is invalid.
    """

    transmission: Tendon
    """Cable geometry and tension reference."""
    _: KW_ONLY
    rest_length: float
    """Unloaded length [m]."""
    stiffness: float
    """Axial stiffness [N/m]."""
    damping: float = 0.0
    """Axial damping [N·s/m]."""

    def __post_init__(self) -> None:
        """Validate the unloaded length and passive coefficients."""
        if not isinstance(self.transmission, Tendon):
            raise TypeError("Elastic tendon requires a tensile transmission")
        object.__setattr__(
            self, "rest_length", _positive_scalar(self.rest_length, "rest_length")
        )
        for key in ("stiffness", "damping"):
            object.__setattr__(self, key, _finite(getattr(self, key), key, minimum=0))


PassiveElement = CoordinateImpedance | ElasticTendon
