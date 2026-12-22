"""Versioned declarations for custom effort laws and routing models."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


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
    """Field identifier local to the implementation."""
    unit: str
    """Physical unit shared by all components."""
    values: tuple[float, ...]
    """Parameter defaults or initial state in the declared unit."""

    def __post_init__(self) -> None:
        """Freeze the defaults and validate the field description."""
        values = tuple(_finite(v, self.name) for v in self.values)
        if not self.name.strip() or not self.unit.strip() or not values:
            raise ValueError("Implementation fields require a name, unit and values")
        object.__setattr__(self, "values", values)


def _fields(fields: tuple[FieldSpec, ...]) -> tuple[FieldSpec, ...]:
    """Validate a group of implementation fields.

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
class ImplementationSpec:
    """Identify a custom law, routing profile or constraint by name and version.

    Args:
        name: Local implementation identifier.
        version: Exact implementation version.
        backends: Supported execution backends, drawn from jax and warp.
        derivatives: Supported derivative rules, drawn from analytic and autodiff.
        parameters: Ordered physical parameters and their default values.

    Raises:
        ValueError: If identity, capabilities or fields are invalid.
    """

    name: str
    """Implementation identifier, resolved by the backend at preparation."""
    version: str
    """Required implementation version."""
    backends: tuple[str, ...]
    """Backends implementing this contract."""
    derivatives: tuple[str, ...] = ()
    """Available derivative rules, empty for primal evaluation only."""
    parameters: tuple[FieldSpec, ...] = ()
    """Ordered parameter schema and defaults."""

    def __post_init__(self) -> None:
        """Check implementation identity and freeze declared capabilities."""
        backends = _tokens(self.backends, ("jax", "warp"), "backends")
        if not self.name.strip() or not self.version.strip() or not backends:
            raise ValueError(
                "Expected implementation name, version and at least one backend"
            )
        object.__setattr__(self, "backends", backends)
        object.__setattr__(
            self,
            "derivatives",
            _tokens(self.derivatives, ("analytic", "autodiff"), "derivatives"),
        )
        object.__setattr__(self, "parameters", _fields(self.parameters))
