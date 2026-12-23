"""Custom actuator models with ordered inputs, outputs and state."""

from __future__ import annotations

from dataclasses import dataclass

from ..._validation import _positive_scalar, _tokens, _validate_identity
from ...parameters import FieldSpec, _fields


@dataclass(frozen=True, slots=True, kw_only=True)
class CustomActuatorModel:
    """Describe an actuator model with ordered channels and shared physical state.

    Args:
        name: Registered actuator model name.
        version: Exact actuator model version.
        parameters: Ordered physical parameter fields.
        command_units: One SI unit per input in command order.
        effort_units: One unit per scalar output, matching the transmissions.
        state: Named initial state fields in storage order.
        measurements: Required coordinate and rate inputs.
        sample_period: Positive tick period [s]. Omit for continuous evaluation.
        output_timing: For discrete models, beforeUpdate or afterUpdate. Hold
            the resulting effort until the next tick.

    Raises:
        ValueError: If the name or version is blank, parameter fields are invalid,
            or units, fields, measurements or timing are invalid.
    """

    name: str
    """Identifier in the actuator model registry."""
    version: str
    """Required version of this actuator model."""
    parameters: tuple[FieldSpec, ...] = ()
    """Physical parameter values in declaration order."""
    command_units: tuple[str, ...]
    """Ordered physical input units."""
    effort_units: tuple[str, ...]
    """Ordered transmitted effort units."""
    state: tuple[FieldSpec, ...] = ()
    """Initial continuous or discrete variables shared across channels."""
    measurements: tuple[str, ...] = ()
    """Requested measurements from the transmission."""
    sample_period: float | None = None
    """Discrete period [s], or None for continuous stage evaluation."""
    output_timing: str | None = None
    """Ordering of output relative to a discrete state update."""

    def __post_init__(self) -> None:
        """Freeze the ordered channels and check the update clock."""
        _validate_identity(self.name, self.version)
        object.__setattr__(self, "parameters", _fields(self.parameters))
        for key in ("command_units", "effort_units"):
            raw = getattr(self, key)
            units = tuple(raw)
            if (
                isinstance(raw, str)
                or not units
                or any(not isinstance(u, str) or not u.strip() for u in units)
            ):
                raise ValueError(f"Expected an ordered sequence of {key}")
            object.__setattr__(self, key, units)
        object.__setattr__(self, "state", _fields(self.state))
        object.__setattr__(
            self,
            "measurements",
            _tokens(self.measurements, ("coordinate", "rate"), "measurements"),
        )
        if self.sample_period is None:
            if self.output_timing is not None:
                raise ValueError("Continuous models have no output timing")
        else:
            object.__setattr__(
                self,
                "sample_period",
                _positive_scalar(self.sample_period, "sample_period"),
            )
            if self.output_timing not in ("beforeUpdate", "afterUpdate"):
                raise ValueError("Discrete models require output timing")
