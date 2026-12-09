"""Static forward-dynamics solver policy, independent of derivative mode."""

from collections.abc import Callable
from typing import Any

import jax

from soromox.execution.types import DynamicsSolver, ExecutionBackend


def validate_dynamics_solver(solver: DynamicsSolver) -> DynamicsSolver:
    """Validate a static solver name.

    Args:
        solver: Requested forward-dynamics solver.

    Returns:
        The validated solver name.

    Raises:
        ValueError: The name is not auto, dense, or spatial.
    """
    if not isinstance(solver, str) or solver not in ("auto", "dense", "spatial"):
        raise ValueError("dynamics_solver must be 'auto', 'dense', or 'spatial'.")
    return solver


def select_dynamics_solver(model, *, backend: ExecutionBackend | None = None):
    """Resolve static capabilities while retaining device-dependent auto routing.

    Args:
        model: Model with an optional solver preference and spatial capability.
        backend: Execution override. Derivative callers pass jax explicitly.

    Returns:
        Dense or spatial for an explicit choice. Auto means spatial on CPU and
        dense on other devices; unsupported models and Warp resolve to dense.

    Raises:
        ValueError: Spatial was explicitly requested for an unsupported model
            or with the forward-only Warp backend.
    """
    choice = validate_dynamics_solver(getattr(model, "dynamics_solver", "auto"))
    requested = getattr(model, "backend", "jax") if backend is None else backend
    capability = getattr(model, "_supports_spatial_solver", None)
    supported = capability is not None and capability()
    if choice == "spatial":
        if not supported:
            raise ValueError(
                f"Spatial dynamics solver is unsupported for {type(model).__name__}."
            )
        if requested not in ("auto", "jax"):
            raise ValueError(
                "The spatial dynamics solver requires backend='jax' or 'auto'."
            )
        return "spatial"
    if choice == "dense" or not supported or requested not in ("auto", "jax"):
        return "dense"
    return "auto"


def dispatch_dynamics_solver(
    model,
    dense: Callable,
    spatial: Callable,
    *args: Any,
    backend: ExecutionBackend | None = None,
):
    """Apply one solver policy to primal calls, derivative rules, and solves.

    Args:
        model: Model supplying solver preference and structural capability.
        dense: Dense implementation accepting args.
        spatial: Spatial implementation accepting args.
        *args: Operands shared by both implementations.
        backend: Execution override; derivatives use jax.

    Returns:
        The selected implementation's output pytree.
    """
    choice = select_dynamics_solver(model, backend=backend)
    if choice == "dense":
        return dense(*args)
    if choice == "spatial":
        return spatial(*args)
    return jax.lax.platform_dependent(*args, cpu=spatial, default=dense)
