"""Bind JAX array operations and query families to ModelRuntime."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..actuation import queries as actuation
from ..geometry import Contours
from ..mechanics import queries as mechanics
from ..queries import Query
from . import integration
from .actuation import queries as projection
from .derivatives import products
from .geometry import contours
from .mechanics.queries import resolve as resolve_mechanics
from .operands import (
    array,
    broadcast,
    combine,
    extract,
    gather,
    import_array,
    select_device,
    status,
    update,
    validate,
)
from .status import merge_status

if TYPE_CHECKING:
    from ...model import Model
    from ..runtime import ModelRuntime

__all__ = [
    "products",
    "integration",
    "array",
    "broadcast",
    "combine",
    "extract",
    "gather",
    "import_array",
    "select_device",
    "status",
    "update",
    "validate",
    "resolve",
    "project",
    "merge_status",
    "unsupported",
]

project = actuation.project


def unsupported(model: Model, name: str) -> str | None:
    """Check whether the model supports the requested query.

    Args:
        model: Built mechanism.
        name: Operation identifier.

    Returns:
        Reason for rejecting the query, or None when supported.
    """
    if name == "section_contours":
        return mechanics.unsupported(model, "forward_kinematics")
    if name in actuation.OPERATIONS:
        return actuation.unsupported(model) or mechanics.unsupported(model, "jacobian")
    return mechanics.unsupported(model, name)


def resolve(runtime: ModelRuntime, name: str) -> Query:
    """Bind an operation.

    Args:
        runtime: Prepared world groups.
        name: Operation identifier.

    Returns:
        Backend query.
    """
    if name == "section_contours":
        return Contours(runtime, name, contours)
    return actuation.resolve(runtime, name, resolve_mechanics, projection.resolve)


try:
    from .integration.diffrax import DiffraxIntegrator
except ModuleNotFoundError as error:
    if error.name != "diffrax":
        raise
    DiffraxIntegrator = None
