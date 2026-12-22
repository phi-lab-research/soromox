"""Package metadata and settings shared across SoRoMoX."""

from importlib.metadata import version

from .autodiff import (
    custom_jvp_enabled,
    custom_jvp_mode,
    set_custom_jvp_enabled,
    set_strict_singularities,
    strict_singularities_enabled,
    strict_singularities_mode,
)
from .execution.config import ExecutionBackend, InertiaSolver

__version__ = version("soromox")

__all__ = [
    "ExecutionBackend",
    "InertiaSolver",
    "custom_jvp_enabled",
    "custom_jvp_mode",
    "set_custom_jvp_enabled",
    "set_strict_singularities",
    "strict_singularities_enabled",
    "strict_singularities_mode",
]
