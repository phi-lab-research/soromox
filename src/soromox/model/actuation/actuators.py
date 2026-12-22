"""Actuator specifications, effort models and their input, state and output channels."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass

from ..cross_sections import _positive_scalar
from ..frames import _as_vector
from .custom_implementations import (
    FieldSpec,
    ImplementationSpec,
    _fields,
    _finite,
    _tokens,
)
from .transmissions import Chamber, ThreadlikeTransmission, Transmission

_Ranges = tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class DirectEffort:
    """Pass one command in the transmission's effort unit without memory."""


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


@dataclass(frozen=True, slots=True, kw_only=True)
class CustomLaw:
    """Describe one implementation with ordered channels and shared physical state.

    Args:
        implementation: Implementation identity, parameters and capabilities.
        command_units: One SI unit per input in command order.
        effort_units: One unit per scalar output, matching the transmissions.
        state: Named initial state fields in storage order.
        measurements: Required coordinate and rate inputs.
        sample_period: Positive tick period [s]. Omit for continuous evaluation.
        output_timing: For discrete laws, beforeUpdate or afterUpdate. Hold
            the resulting effort until the next tick.

    Raises:
        TypeError: If the implementation is missing.
        ValueError: If units, fields, measurements or timing are invalid.
    """

    implementation: ImplementationSpec
    """Versioned law and parameter schema."""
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
        """Freeze the independent schemas and check the update clock."""
        if not isinstance(self.implementation, ImplementationSpec):
            raise TypeError("Expected a law implementation")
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
                raise ValueError("Continuous laws have no output timing")
        else:
            object.__setattr__(
                self,
                "sample_period",
                _positive_scalar(self.sample_period, "sample_period"),
            )
            if self.output_timing not in ("beforeUpdate", "afterUpdate"):
                raise ValueError("Discrete laws require output timing")


_Law = DirectEffort | FilteredPressure | FilteredTension | CustomLaw


@dataclass(frozen=True, slots=True, eq=False)
class ActuatorSpec:
    """Bind a law to one or more ordered scalar transmissions.

    Args:
        name: Drive name for diagnostics.
        transmission: One scalar target or an ordered tuple for a custom law.
        law: Effort generation and state declaration.
        command_ranges: Optional inclusive limits in command units, shape (num_control_inputs, 2).
        effort_ranges: Optional inclusive limits in output units, shape (num_efforts, 2).

    Raises:
        TypeError: If a law or transmission type is unsupported.
        ValueError: If channels, units, filters or limits are incompatible.
    """

    name: str
    """Physical drive name."""
    _: KW_ONLY
    transmission: Transmission | tuple[Transmission, ...]
    """Projection target or ordered targets for a coupled implementation."""
    law: _Law
    """Effort and memory contract."""
    command_ranges: _Ranges | None = None
    """Bounds applied before evaluating the law."""
    effort_ranges: _Ranges | None = None
    """Bounds applied before projecting efforts."""

    def __post_init__(self) -> None:
        """Check channel counts and conjugate units at declaration time."""
        if not isinstance(self.law, _Law):
            raise TypeError("Expected an effort law")
        if not isinstance(self.transmission, Transmission):
            targets = tuple(self.transmission)
            if not targets or not all(isinstance(t, Transmission) for t in targets):
                raise TypeError("Expected scalar transmissions")
            object.__setattr__(self, "transmission", targets)
        targets = self.transmissions
        if len(set(targets)) != len(targets):
            raise ValueError("Repeated transmission in one actuator")
        if isinstance(self.law, CustomLaw):
            if self.law.effort_units != self.effort_units:
                raise ValueError("Effort units must match transmissions in order")
        elif len(targets) != 1:
            raise ValueError("Built-in laws require one transmission")
        elif isinstance(self.law, FilteredTension) and (
            not isinstance(targets[0], ThreadlikeTransmission)
            or targets[0].mode != "tension"
        ):
            raise ValueError("Filtered tension requires a tensile transmission")
        elif isinstance(self.law, FilteredPressure) and not isinstance(
            targets[0], Chamber
        ):
            raise ValueError("Filtered pressure requires a chamber")
        for key, width in (
            ("command_ranges", self.num_control_inputs),
            ("effort_ranges", self.num_efforts),
        ):
            raw = getattr(self, key)
            if raw is None:
                continue
            pairs = tuple(_as_vector(pair, 2, key) for pair in raw)
            if len(pairs) != width or any(a > b for a, b in pairs):
                raise ValueError(f"Expected {width} ordered bounds in {key}")
            if key == "effort_ranges" or not isinstance(self.law, CustomLaw):
                for target, (low, _) in zip(targets, pairs, strict=True):
                    if isinstance(target, ThreadlikeTransmission | Chamber) and low < 0:
                        raise ValueError(
                            "Axial force and pressure bounds must be nonnegative"
                        )
            object.__setattr__(self, key, pairs)

    @property
    def transmissions(self) -> tuple[Transmission, ...]:
        """List the scalar projections used by this law.

        Returns:
            One target per output in effort order.
        """
        return (
            self.transmission
            if isinstance(self.transmission, tuple)
            else (self.transmission,)
        )

    @property
    def effort_units(self) -> tuple[str, ...]:
        """Resolve output units from the physical transmission coordinates.

        Returns:
            One unit per effort channel in projection order.
        """
        return tuple(t.effort_unit for t in self.transmissions)

    @property
    def command_units(self) -> tuple[str, ...]:
        """Resolve command units independently of the output width.

        Returns:
            Ordered input units. Built-in laws command their output quantity.
        """
        return (
            self.law.command_units
            if isinstance(self.law, CustomLaw)
            else self.effort_units
        )

    @property
    def num_control_inputs(self) -> int:
        """Count control inputs.

        Returns:
            Number of commands per world.
        """
        return len(self.command_units)

    @property
    def num_efforts(self) -> int:
        """Count transmitted scalar outputs.

        Returns:
            Number of effort channels per world.
        """
        return len(self.transmissions)

    @property
    def num_actuator_states(self) -> int:
        """Count physical state entries once per actuator.

        Returns:
            Number of law state scalars per world, excluding solver workspace.
        """
        if isinstance(self.law, CustomLaw):
            return sum(len(f.values) for f in self.law.state)
        return 0 if isinstance(self.law, DirectEffort) else 1
