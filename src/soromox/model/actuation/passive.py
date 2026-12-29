"""Passive coordinate impedance and unilateral cable declarations."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass

import numpy as np

from .._validation import _as_vector, _finite, _positive_scalar
from ..specs import JointSpec
from .transmissions import Tendon
from .transmissions.joint import _scalar_joints

_Matrix = tuple[tuple[float, ...], ...]


def _matrix(values: _Matrix, size: int, name: str) -> _Matrix:
    """Validate a passive coupling matrix.

    Args:
        values: Coefficients in declared joint order.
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
    """Apply linear spring and damping forces to ordered internal coordinates.

    ModelSpec currently accepts scalar joint motions. Link elasticity is
    determined by the material and cross section.

    Args:
        name: Passive element name.
        coordinates: Scalar joints in matrix row and column order.
        rest: Unloaded positions [rad or m], shape (n,).
        stiffness: Passive matrix [row effort per column position], shape (n, n).
        damping: Passive matrix [row effort per column velocity], shape (n, n).

    Raises:
        ValueError: If targets repeat or coefficients are invalid.
    """

    name: str
    """Element name for diagnostics."""
    _: KW_ONLY
    coordinates: tuple[JointSpec, ...]
    """Ordered scalar coordinates."""
    rest: tuple[float, ...]
    """Unloaded joint positions [rad or m]."""
    stiffness: _Matrix
    """Symmetric positive semidefinite stiffness."""
    damping: _Matrix
    """Symmetric positive semidefinite damping."""

    def __post_init__(self) -> None:
        """Freeze the ordered coordinates, rest vector and coupling matrices."""
        joints = _scalar_joints(self.coordinates)
        object.__setattr__(self, "coordinates", joints)
        object.__setattr__(self, "rest", _as_vector(self.rest, len(joints), "rest"))
        for key in ("stiffness", "damping"):
            object.__setattr__(self, key, _matrix(getattr(self, key), len(joints), key))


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
