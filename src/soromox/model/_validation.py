"""Validation of scalar values, vectors and ordered choices in physical specifications."""

from math import isfinite

import numpy as np
from numpy.typing import ArrayLike


def _finite(value: float, name: str, *, minimum: float | None = None) -> float:
    """Validate and normalize a scalar.

    Args:
        value: Input number.
        name: Field name for diagnostics.
        minimum: Optional inclusive lower bound.

    Returns:
        A finite scalar within the declared range.

    Raises:
        ValueError: If the scalar is nonfinite or below the minimum.
    """
    value = float(value)
    if not isfinite(value) or (minimum is not None and value < minimum):
        raise ValueError(f"Invalid {name}: {value}")
    return value


def _tokens(
    values: tuple[str, ...], allowed: tuple[str, ...], name: str
) -> tuple[str, ...]:
    """Freeze a sequence of supported identifiers.

    Args:
        values: Identifiers in declaration order.
        allowed: Supported vocabulary.
        name: Field name for diagnostics.

    Returns:
        Ordered identifiers without duplicates.

    Raises:
        ValueError: If a token is unknown or repeated.
    """
    items = tuple(values)
    if len(set(items)) != len(items) or any(item not in allowed for item in items):
        raise ValueError(f"Expected unique {name} from {allowed}")
    return items


def _positive_scalar(value: float, name: str) -> float:
    """Check a positive physical property.

    Args:
        value: Supplied scalar.
        name: Field name to include in validation errors.

    Returns:
        The finite positive value as a Python float.

    Raises:
        ValueError: If the value is nonpositive or nonfinite.
    """
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _as_vector(value: ArrayLike, size: int, name: str) -> tuple[float, ...]:
    """Copy a host vector into immutable storage.

    Args:
        value: Input components in their declared order.
        size: Required number of components.
        name: Field name to include in validation errors.

    Returns:
        A tuple of finite components.

    Raises:
        ValueError: If the vector has the wrong shape or a nonfinite entry.
    """
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} requires {size} finite components")
    return tuple(array.tolist())


def _validate_identity(name: str, version: str) -> None:
    """Check the identifier used to resolve a custom model in its domain.

    Args:
        name: Registered component name.
        version: Exact component version.

    Raises:
        ValueError: If either identifier is missing or blank.
    """
    if not all(isinstance(item, str) and item.strip() for item in (name, version)):
        raise ValueError("A custom model requires a name and version")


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
