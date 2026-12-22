"""Assemble the forward dynamics and its derivative using execution dispatch."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from soromox.autodiff import custom_jvp_enabled
from soromox.execution.dispatch import dispatch_fused_dynamics_actuation_force
from soromox.execution.inertia_solvers import (
    dispatch_inertia_solver,
    select_inertia_solver,
)
from soromox.execution.types import (
    DynamicsCapabilities,
    ExecutionBackend,
    ForwardDynamicsModel,
)


@eqx.filter_custom_jvp
def evaluate_forward_dynamics(
    model: ForwardDynamicsModel,
    t: Array,
    y: Array,
    actuation_args: tuple | None,
    backend: ExecutionBackend | None,
    capabilities: DynamicsCapabilities | None = None,
) -> Array:
    """Evaluate compiled forward dynamics with transform-aware backend routing.

    Primal calls use the configured backend. During differentiation an
    explicitly enabled model hook supplies an analytical JVP for supported physics;
    returning None selects autodiff through the current JAX equations.
    Both derivative routes avoid staging forward-only Warp callbacks.

    Args:
        model: System implementing the forward-dynamics execution contract.
        t: Current integration time.
        y: State vector accepted by the system's forward dynamics.
        actuation_args: Optional actuation and external-force arguments forwarded
            unchanged to the system.
        backend: Optional per-call backend override. ``None`` uses the model's
            configured backend.
        capabilities: Optional family capabilities enabling a benchmark-gated
            fused dynamics-and-threadlike-actuation primal path.

    Returns:
        The state derivative produced by the model's compiled forward-dynamics
        implementation.
    """

    return _assemble_forward_dynamics(
        model,
        t,
        y,
        actuation_args,
        backend=backend,
        capabilities=capabilities,
    )


@evaluate_forward_dynamics.def_jvp
def _evaluate_forward_dynamics_jvp(
    primals: tuple[Any, ...],
    tangents: tuple[Any, ...],
) -> tuple[Array, Array]:
    """Select a model's analytical JVP or differentiate its JAX assembly.

    Args:
        primals: Model, time, state, optional actuation arguments, and backend
            supplied to :func:`evaluate_forward_dynamics`.
        tangents: Tangents corresponding to ``primals`` as filtered by Equinox.

    Returns:
        A pair containing the JAX-backed primal state derivative and its
        directional derivative.
    """

    if len(primals) == 5:
        model, t, y, actuation_args, _backend = primals
        model_tangent, t_tangent, y_tangent, actuation_tangent, _backend_tangent = (
            tangents
        )
        capabilities = None
        capabilities_tangent = None
    else:
        model, t, y, actuation_args, _backend, capabilities = primals
        (
            model_tangent,
            t_tangent,
            y_tangent,
            actuation_tangent,
            _backend_tangent,
            capabilities_tangent,
        ) = tangents
    select_inertia_solver(model, backend=_backend)
    analytical_jvp = getattr(model, "_analytical_forward_dynamics_jvp", None)
    if custom_jvp_enabled() and analytical_jvp is not None:
        result = analytical_jvp(
            (model, t, y, actuation_args),
            (model_tangent, t_tangent, y_tangent, actuation_tangent),
        )
        if result is not None:
            return result
    return eqx.filter_jvp(
        lambda model_, t_, y_, actuation_args_, capabilities_: (
            _assemble_forward_dynamics(
                model_,
                t_,
                y_,
                actuation_args_,
                backend="jax",
                capabilities=capabilities_,
            )
        ),
        (model, t, y, actuation_args, capabilities),
        (
            model_tangent,
            t_tangent,
            y_tangent,
            actuation_tangent,
            capabilities_tangent,
        ),
    )


@eqx.filter_jit
def _assemble_forward_dynamics(model, t, y, actuation_args, *, backend, capabilities):
    """Select the configured spatial solve or shared dense execution path.

    Args:
        model: System implementing the forward-dynamics execution contract.
        t: Integration time accepted by the model.
        y: Packed configuration, velocity, and auxiliary state.
        actuation_args: Optional control and external-force tuple.
        backend: Requested execution backend, or None for the model setting.
        capabilities: Optional family capabilities for fused primal execution.

    Returns:
        Packed state derivative with the same shape as y.
    """
    return dispatch_inertia_solver(
        model,
        lambda state: _assemble_dense_forward_dynamics(
            model, t, state, actuation_args, backend=backend, capabilities=capabilities
        ),
        lambda state: model._forward_dynamics_with_spatial_inertia_solver(
            t, state, actuation_args
        ),
        y,
        backend=backend,
    )


@eqx.filter_jit
def _assemble_dense_forward_dynamics(
    model: ForwardDynamicsModel,
    t: Array,
    y: Array,
    actuation_args: tuple | None,
    *,
    backend: ExecutionBackend | None,
    capabilities: DynamicsCapabilities | None,
) -> Array:
    """Assemble generalized forces and solve one forward-dynamics request.

    This shared implementation keeps the public system methods small and makes
    the force convention identical for GVS, PCS, and PlanarPCS. Passive forces,
    damping, and the inertia solve remain JAX operations. Actuation follows the
    same backend request but independently falls back to JAX unless its fused
    high-level Warp path is enabled.

    Args:
        model: System implementing the forward-dynamics execution contract.
        t: Current integration time. The supported autonomous systems accept it
            for solver compatibility and do not otherwise use it.
        y: State vector ``[q, v, auxiliary]`` for one environment.
        actuation_args: Optional tuple ``(u,)`` or ``(u, tau_ext)``. Missing
            actuation and external force values default to zero.
        backend: Backend used to assemble dynamics terms. ``None`` uses the
            model's configured backend.
        capabilities: Optional family support for fused primal execution.

    Returns:
        State time derivative ``[qdot, a, auxiliary_dot]`` with the same shape as ``y``.

    Raises:
        ValueError: If ``actuation_args`` has a length other than one or two.
    """

    del t
    q, v, auxiliary_state = model.split_state(y)
    if actuation_args is None:
        u, tau_ext = None, None
    elif len(actuation_args) == 1:
        u = actuation_args[0]
        tau_ext = None
    elif len(actuation_args) == 2:
        u, tau_ext = actuation_args
    else:
        raise ValueError("actuation_args must be a tuple of length 1 or 2.")

    if u is None:
        u = jnp.zeros((model.num_actuators,), dtype=y.dtype)
    if tau_ext is None:
        tau_ext = jnp.zeros((model.num_velocities,), dtype=y.dtype)

    fused = None
    if capabilities is not None:
        fused = dispatch_fused_dynamics_actuation_force(
            model,
            q,
            v,
            u,
            backend=backend,
            capabilities=capabilities,
        )
    if fused is None:
        inertia, coriolis_v, gravity = model.dynamics_terms(q, v, backend=backend)
        requested = model.backend if backend is None else backend
        actuation_backend: ExecutionBackend | None = (
            "auto" if requested == "warp" else backend
        )
        actuation = model.actuation_force(q, u, v=v, backend=actuation_backend)
    else:
        inertia, coriolis_v, gravity, actuation = fused
    rhs = actuation + tau_ext - coriolis_v - gravity - model.passive_force(q, v)
    a = model._solve_inertia(inertia, rhs)
    qdot = model.configuration_derivative(q, v)
    if model.num_auxiliary_states == 0:
        return jnp.concatenate([qdot, a])
    auxiliary_dot = jnp.zeros_like(auxiliary_state)
    return jnp.concatenate([qdot, a, auxiliary_dot])
