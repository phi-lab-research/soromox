"""Bind JAX array operations and query families to ModelRuntime."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..actuation import queries as actuation
from ..mechanics import observables
from ..mechanics import queries as mechanics
from ..queries import Query
from . import integration
from .actuation import queries as projection
from .derivatives import products
from .math.rotations import rotate_jacobian_to_local
from .mechanics.configuration import apply_configuration_operation, configuration_rates
from .mechanics.cross_sections import resolve as resolve_contours
from .mechanics.observables import evaluate
from .mechanics.queries import resolve as resolve_mechanics
from .operands import (
    array,
    broadcast,
    can_read_on_host,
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
    "apply_configuration_operation",
    "configuration_rates",
    "rotate_jacobian_to_local",
    "integration",
    "array",
    "broadcast",
    "can_read_on_host",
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
    if name in observables.OPERATIONS:
        prerequisite = "forward_kinematics" if name == "strain" else "passive_force"
        return mechanics.unsupported(model, prerequisite)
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

    Raises:
        UnsupportedQueryError: If an observable spans multiple model groups.
    """
    if name == "cross_section_contours":
        return resolve_contours(runtime, name)
    if name in observables.OPERATIONS:
        if len(runtime.groups) != 1:
            raise observables.UnsupportedQueryError(
                "Observables require homogeneous worlds"
            )
        return (observables.Strain if name == "strain" else observables.Observable)(
            runtime, name, evaluate
        )
    return actuation.resolve(runtime, name, resolve_mechanics, projection.resolve)


try:
    from .integration.diffrax import DiffraxIntegrator
except ModuleNotFoundError as error:
    if error.name != "diffrax":
        raise
    DiffraxIntegrator = None
