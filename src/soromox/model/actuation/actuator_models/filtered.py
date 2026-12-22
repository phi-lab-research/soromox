"""Continuous first order actuator models."""

from __future__ import annotations

from dataclasses import dataclass

from ..._validation import _finite, _positive_scalar


@dataclass(frozen=True, slots=True)
class FilteredTension:
    """Declare a continuous first order tension filter.

    Args:
        time_constant: Positive filter time constant [s].
        initial_effort: Nonnegative initial tension [N].

    Raises:
        ValueError: If the time constant or initial tension is invalid.
    """

    time_constant: float
    """Time constant [s]."""
    initial_effort: float = 0.0
    """Initial filter state [N]."""

    def __post_init__(self) -> None:
        """Validate the continuous tension state."""
        object.__setattr__(
            self, "time_constant", _positive_scalar(self.time_constant, "time_constant")
        )
        object.__setattr__(
            self,
            "initial_effort",
            _finite(self.initial_effort, "initial_effort", minimum=0),
        )


@dataclass(frozen=True, slots=True)
class FilteredPressure:
    """Declare a continuous first order pressure filter.

    Args:
        time_constant: Positive filter time constant [s].
        initial_effort: Nonnegative initial chamber pressure [Pa].

    Raises:
        ValueError: If the time constant or initial pressure is invalid.
    """

    time_constant: float
    """Time constant [s]."""
    initial_effort: float = 0.0
    """Initial filter state [Pa]."""

    def __post_init__(self) -> None:
        """Validate the continuous pressure state."""
        object.__setattr__(
            self, "time_constant", _positive_scalar(self.time_constant, "time_constant")
        )
        object.__setattr__(
            self,
            "initial_effort",
            _finite(self.initial_effort, "initial_effort", minimum=0),
        )
