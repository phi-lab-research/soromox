"""Actuator composition, channel order and physical limits."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass

from .._validation import _as_vector
from .actuator_models import (
    ActuatorModel,
    CustomActuatorModel,
    DirectEffort,
)
from .filters import FirstOrderFilter
from .transmissions import ThreadlikeTransmission, Transmission

_Ranges = tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True, eq=False)
class ActuatorSpec:
    """Bind an actuator model to one or more ordered scalar transmissions.

    Args:
        name: Drive name for diagnostics.
        transmission: One scalar target or an ordered tuple for a custom model.
        model: Effort generation and state declaration.
        command_filter: Filter the limited commands before evaluating the model.
        command_ranges: Optional inclusive limits in command units, shape (num_control_inputs, 2).
        effort_ranges: Optional inclusive limits in output units, shape (num_efforts, 2).

    Raises:
        TypeError: If an actuator model, command filter or transmission type is unsupported.
        ValueError: If channels, units, filters or limits are incompatible.
    """

    name: str
    """Physical drive name."""
    _: KW_ONLY
    transmission: Transmission | tuple[Transmission, ...]
    """Projection target or ordered targets for a coupled actuator."""
    model: ActuatorModel
    """Effort and memory contract."""
    command_filter: FirstOrderFilter | None = None
    """Optional continuous filter applied independently to each command."""
    command_ranges: _Ranges | None = None
    """Bounds applied to inputs before filtering."""
    effort_ranges: _Ranges | None = None
    """Bounds applied before projecting efforts."""

    def __post_init__(self) -> None:
        """Check channel counts and conjugate units at declaration time."""
        if not isinstance(self.model, ActuatorModel):
            raise TypeError("Expected an actuator model")
        if not isinstance(self.transmission, Transmission):
            targets = tuple(self.transmission)
            if not targets or not all(isinstance(t, Transmission) for t in targets):
                raise TypeError("Expected scalar transmissions")
            object.__setattr__(self, "transmission", targets)
        else:
            object.__setattr__(self, "transmission", (self.transmission,))
        targets = self.transmissions
        if len(set(targets)) != len(targets):
            raise ValueError("Repeated transmission in one actuator")
        if isinstance(self.model, CustomActuatorModel):
            if self.model.effort_units != self.effort_units:
                raise ValueError("Effort units must match transmissions in order")
        elif len(targets) != 1:
            raise ValueError("Built-in models require one transmission")
        if self.command_filter is not None:
            if not isinstance(self.command_filter, FirstOrderFilter):
                raise TypeError("Expected a FirstOrderFilter for command_filter")
            if (
                isinstance(self.model, DirectEffort)
                and isinstance(targets[0], ThreadlikeTransmission)
                and self.command_filter.initial_value < 0
            ):
                raise ValueError("Initial axial force and pressure must be nonnegative")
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
            if key == "effort_ranges" or not isinstance(
                self.model, CustomActuatorModel
            ):
                for target, (low, _) in zip(targets, pairs, strict=True):
                    if isinstance(target, ThreadlikeTransmission) and low < 0:
                        raise ValueError(
                            "Axial force and pressure bounds must be nonnegative"
                        )
            object.__setattr__(self, key, pairs)

    @property
    def transmissions(self) -> tuple[Transmission, ...]:
        """List the scalar projections used by this model.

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
            Ordered input units. Built-in models command their output quantity.
        """
        return (
            self.model.command_units
            if isinstance(self.model, CustomActuatorModel)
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
        """Count filter states in command order followed by actuator model state.

        Returns:
            Number of actuator state scalars per world, excluding solver workspace.
        """
        count = self.num_control_inputs if self.command_filter is not None else 0
        if isinstance(self.model, CustomActuatorModel):
            count += sum(len(field.values) for field in self.model.state)
        return count
