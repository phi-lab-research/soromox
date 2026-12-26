"""Shared mechanical contracts without numerical backend dependencies."""

from .layout import bodies, components, coupling, fields, site
from .queries import (
    KINEMATICS,
    OPERATIONS,
    TERM_NAMES,
    inputs,
    output_shape,
    unsupported,
)
from .types import DynamicsTerms, Site

__all__ = [
    "DynamicsTerms",
    "Site",
    "KINEMATICS",
    "OPERATIONS",
    "TERM_NAMES",
    "bodies",
    "components",
    "coupling",
    "fields",
    "site",
    "inputs",
    "output_shape",
    "unsupported",
]
