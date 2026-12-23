"""Named parameter and initial state fields for physical model declarations."""

from __future__ import annotations

from dataclasses import dataclass

from ._validation import _finite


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
