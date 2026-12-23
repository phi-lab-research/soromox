"""Continuous first order command filters."""

from __future__ import annotations

from dataclasses import dataclass

from .._validation import _finite, _positive_scalar


@dataclass(frozen=True, slots=True)
class FirstOrderFilter:
    """Filter each actuator command continuously before the actuator model.

    Each input has its own state x with rate (u - x) / time_constant, where
    u is the limited command. All inputs share the settings. A sampled model
    reads the continuous filter state at its own update times.

    Args:
        time_constant: Positive time constant [s].
        initial_value: Initial state in each input's command unit.

    Raises:
        ValueError: If the time constant is nonpositive or either value is nonfinite.
    """

    time_constant: float
    """Time constant [s] shared by all command channels."""
    initial_value: float = 0.0
    """Initial value of each independent filter state."""

    def __post_init__(self) -> None:
        """Validate the filter settings independently of the transmission."""
        object.__setattr__(
            self, "time_constant", _positive_scalar(self.time_constant, "time_constant")
        )
        object.__setattr__(
            self, "initial_value", _finite(self.initial_value, "initial_value")
        )
