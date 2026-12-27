"""Shared mechanical contracts without numerical backend dependencies."""

from .queries import (
    KINEMATICS,
    OPERATIONS,
    TERM_NAMES,
    bind,
    output_shape,
    unsupported,
)
from .types import DynamicsTerms

__all__ = [
    "DynamicsTerms",
    "KINEMATICS",
    "OPERATIONS",
    "TERM_NAMES",
    "bind",
    "output_shape",
    "unsupported",
]
