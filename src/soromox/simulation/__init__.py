"""Numerical integration helpers for Soromox simulations."""

from typing import TYPE_CHECKING

from soromox._lazy import lazy_exports

# ruff: noqa: F401
if TYPE_CHECKING:
    from soromox.simulation.integrators import SemiImplicitEuler

__all__, __getattr__, __dir__ = lazy_exports(
    __name__, {".integrators": ["SemiImplicitEuler"]}
)
