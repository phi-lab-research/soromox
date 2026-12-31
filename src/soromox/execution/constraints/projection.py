"""Validate spatial projection options."""

from __future__ import annotations

from math import isfinite


def projection_tolerance(
    dtype: str, max_iterations: int, tolerance: float | None
) -> float:
    """Validate the projection budget and resolve the absolute row tolerance.

    Args:
        dtype: Runtime floating point precision.
        max_iterations: Maximum number of position corrections.
        tolerance: Optional absolute tolerance in each row's physical units.

    Returns:
        Positive tolerance for this precision.
    """
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if tolerance is None:
        return 1.0e-11 if dtype == "float64" else 3.0e-5
    if isinstance(tolerance, bool) or not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    return float(tolerance)
