"""Bind Warp array operations and query families to ModelRuntime."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..actuation import queries as actuation
from ..actuation.geometry import RouteGeometry
from ..mechanics import queries as mechanics
from ..queries import Query
from . import constraints, feedback, groups, integration
from .actuation import queries as projection
from .derivatives import products
from .derivatives.instructions import _DerivativeInstructionCache
from .devices import configure_workers, select_device
from .math.rotations import rotate_jacobian_to_local
from .mechanics.configuration import apply_configuration_operation, configuration_rates
from .mechanics.cross_sections import resolve as resolve_contours
from .mechanics.queries import resolve as resolve_mechanics
from .model_replacement import replace_models
from .operands import (
    array,
    broadcast,
    can_read_on_host,
    combine,
    extract,
    gather,
    import_array,
    status,
    update,
    validate,
)
from .scheduling.binding import bind as bind_step
from .scheduling.binding import bind_product, bind_terms
from .scheduling.cuda.capture import capture_cuda_steps
from .status import merge_status

if TYPE_CHECKING:
    from ...model import Model
    from ..runtime import ModelRuntime

__all__ = [
    "feedback",
    "constraints",
    "groups",
    "replace_models",
    "create_derivative_cache",
    "bind_step",
    "bind_product",
    "bind_terms",
    "capture_cuda_steps",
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
    "configure_workers",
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
    if name == "route_geometry":
        return mechanics.unsupported(model, "forward_kinematics")
    if name in actuation.OPERATIONS:
        return actuation.unsupported(model, name) or mechanics.unsupported(
            model, "jacobian"
        )
    return mechanics.unsupported(model, name)


def resolve(runtime: ModelRuntime, name: str) -> Query:
    """Bind an operation.

    Args:
        runtime: Prepared world groups.
        name: Operation identifier.

    Returns:
        Backend query.
    """
    if name == "route_geometry":
        return RouteGeometry(runtime, name, projection.route_points)
    if name == "cross_section_contours":
        return resolve_contours(runtime, name)
    return actuation.resolve(runtime, name, resolve_mechanics, projection.resolve)


def create_derivative_cache() -> _DerivativeInstructionCache:
    """Create a cache for this runtime and its compatible replacements.

    Returns:
        An empty cache of derivative instructions local to each thread.
    """
    return _DerivativeInstructionCache()
