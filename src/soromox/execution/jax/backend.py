"""Bind JAX array operations and query families to ModelRuntime."""

from ..actuation import queries as actuation
from ..geometry import Contours
from ..mechanics import queries as mechanics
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


def unsupported(model, name):
    """Check the requested family.

    Args:
        model: Built mechanism.
        name: Operation identifier.

    Returns:
        Capability error or None.
    """
    if name == "section_contours":
        return mechanics.unsupported(model, "forward_kinematics")
    if name in actuation.OPERATIONS:
        return actuation.unsupported(model) or mechanics.unsupported(model, "jacobian")
    return mechanics.unsupported(model, name)


def resolve(runtime, name):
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
