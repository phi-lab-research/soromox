"""Parameter fields and capabilities shared by custom model components."""

from __future__ import annotations

from dataclasses import dataclass

from ._validation import _finite, _tokens


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """Declare a named vector of parameters or initial state variables.

    Args:
        name: Unique field name within its group.
        unit: SI unit of all entries, or "1" for dimensionless values.
        values: Finite defaults in channel order. Use one entry for a scalar.

    Raises:
        ValueError: If a name, unit or value is missing or invalid.
    """

    name: str
    """Field identifier local to the component."""
    unit: str
    """Physical unit shared by all components."""
    values: tuple[float, ...]
    """Parameter defaults or initial state in the declared unit."""

    def __post_init__(self) -> None:
        """Freeze the defaults and validate the field description."""
        values = tuple(_finite(v, self.name) for v in self.values)
        if not self.name.strip() or not self.unit.strip() or not values:
            raise ValueError("Component fields require a name, unit and values")
        object.__setattr__(self, "values", values)


def _fields(fields: tuple[FieldSpec, ...]) -> tuple[FieldSpec, ...]:
    """Validate a group of component fields.

    Args:
        fields: Parameter or state fields in storage order.

    Returns:
        Immutable fields with distinct names.

    Raises:
        ValueError: If fields are invalid or names repeat.
    """
    fields = tuple(fields)
    if not all(isinstance(f, FieldSpec) for f in fields) or len(
        {f.name for f in fields}
    ) != len(fields):
        raise ValueError("Expected FieldSpec entries with unique names")
    return fields


@dataclass(frozen=True, slots=True, kw_only=True)
class ComponentSchema:
    """Identify a model component by name, version and supported operations.

    Args:
        name: Local component identifier.
        version: Exact component version.
        backends: Supported execution backends, drawn from jax and warp.
        derivatives: Supported derivative rules, drawn from analytic and autodiff.
        parameters: Ordered physical parameters and their default values.

    Raises:
        ValueError: If identity, capabilities or fields are invalid.
    """

    name: str
    """Component identifier, resolved by the backend at preparation."""
    version: str
    """Required component version."""
    backends: tuple[str, ...]
    """Backends implementing this contract."""
    derivatives: tuple[str, ...] = ()
    """Available derivative rules, empty for primal evaluation only."""
    parameters: tuple[FieldSpec, ...] = ()
    """Ordered parameter schema and defaults."""

    def __post_init__(self) -> None:
        """Check component identity and freeze declared capabilities."""
        backends = _tokens(self.backends, ("jax", "warp"), "backends")
        if not self.name.strip() or not self.version.strip() or not backends:
            raise ValueError(
                "Expected component name, version and at least one backend"
            )
        object.__setattr__(self, "backends", backends)
        object.__setattr__(
            self,
            "derivatives",
            _tokens(self.derivatives, ("analytic", "autodiff"), "derivatives"),
        )
        object.__setattr__(self, "parameters", _fields(self.parameters))
