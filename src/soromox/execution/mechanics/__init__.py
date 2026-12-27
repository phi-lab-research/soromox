"""Shared mechanical contracts without numerical backend dependencies."""

from .layout import bodies, components, coupling, fields, site
from .queries import (
    KINEMATICS,
    OPERATIONS,
    TERM_NAMES,
    bind,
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
    "bind",
    "bodies",
    "components",
    "coupling",
    "fields",
    "site",
    "output_shape",
    "unsupported",
]
