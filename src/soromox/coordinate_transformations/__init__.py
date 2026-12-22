"""Public coordinate transformations API."""

from typing import TYPE_CHECKING

from soromox._lazy import lazy_exports

# ruff: noqa: F401
if TYPE_CHECKING:
    from .actuation_space import ActuationSpaceDynamics
    from .operational_space_dynamics import OperationalSpaceDynamics

__all__, __getattr__, __dir__ = lazy_exports(
    __name__,
    {
        ".actuation_space": ["ActuationSpaceDynamics"],
        ".operational_space_dynamics": ["OperationalSpaceDynamics"],
    },
)
