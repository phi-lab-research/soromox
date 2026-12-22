"""Tendon friction at bends and along spans."""

from __future__ import annotations

from dataclasses import dataclass

from ..._validation import _finite


@dataclass(frozen=True, slots=True)
class Capstan:
    """Declare static and sliding friction at a discrete bend.

    Args:
        mu_static: Nonnegative static coefficient.
        mu_kinetic: Sliding coefficient between zero and the static value.

    Raises:
        ValueError: If the friction coefficients are invalid.
    """

    mu_static: float
    """Dimensionless sticking coefficient."""
    mu_kinetic: float
    """Dimensionless sliding coefficient."""

    def __post_init__(self) -> None:
        """Check the ordering of the friction coefficients."""
        for key in ("mu_static", "mu_kinetic"):
            object.__setattr__(self, key, _finite(getattr(self, key), key, minimum=0))
        if self.mu_kinetic > self.mu_static:
            raise ValueError("Kinetic friction cannot exceed static friction")


@dataclass(frozen=True, slots=True)
class Attenuation:
    """Describe distributed tension loss for a specified pulling direction.

    Args:
        mu: Nonnegative dimensionless sliding coefficient.

    Raises:
        ValueError: If the coefficient is invalid.
    """

    mu: float
    """Exponent coefficient per radian of accumulated turning."""

    def __post_init__(self) -> None:
        """Check the loss coefficient."""
        object.__setattr__(self, "mu", _finite(self.mu, "mu", minimum=0))
