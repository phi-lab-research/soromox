"""Derivative composition shared by soft-robot dynamics implementations.

Model adapters supply directional actions for their analytical recurrences.
The composition rules share primal terms and one inertia factorization across
active directions. Missing actions use JAX differentiation of the assembly.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import cho_solve

from soromox.autodiff import custom_jvp_enabled

if TYPE_CHECKING:
    from soromox.systems.soft_robot import SoftRobot

Terms = tuple[Array, Array, Array]
TermsPrimals = tuple["SoftRobot", Array, Array]
TermsTangents = tuple[Any, Array | None, Array | None]
ForwardPrimals = tuple["SoftRobot", Array | float, Array, tuple | None]
ForwardTangents = tuple[Any, Array | None, Array | None, tuple | None]
InversePrimals = tuple["SoftRobot", Array, Array, Array]
InverseTangents = tuple[Any, Array | None, Array | None, Array | None]
TermsAction = Callable[[TermsPrimals, TermsTangents], tuple[Terms, Terms]]
StateTermsAction = Callable[[Array, Array, Array, Array], tuple[Array, ...]]
InertialStateAction = Callable[[Array, Array, Array, Array, Array], Array]
PreparedStateAction = Callable[
    [Array, Array, Array, Array], tuple[Terms, Callable[[Array], Array]]
]
InertialEffortAction = Callable[
    [Array, Array, Array, Array, Array, Array], tuple[Array, Array]
]


class InertiaFactors(NamedTuple):
    """Cholesky factors and coordinate scales for an inertia solve."""

    matrix: jax.Array
    scale: jax.Array


def _factor_equilibrated_inertia(mass: jax.Array) -> InertiaFactors:
    """Normalize the diagonal before factoring symmetric positive inertia.

    Args:
        mass: Positive-definite inertia, shape ``(nv, nv)``. Its symmetric
            part is used for the factorization.

    Returns:
        Lower Cholesky factor of the diagonally normalized inertia, shape
        ``(nv, nv)``, and square roots of its original diagonal, shape ``(nv,)``.
    """
    mass = 0.5 * (mass + mass.T)
    scale = jnp.sqrt(jnp.diag(mass))
    scaled = mass / scale[:, None] / scale[None, :]
    return InertiaFactors(jnp.linalg.cholesky(scaled), scale)


def factor_inertia(mass: jax.Array) -> InertiaFactors:
    """Factor inertia for reuse by primal and directional solves.

    CPU retains its unscaled Cholesky solve. Accelerators equilibrate the
    diagonal first to reduce sensitivity to differing coordinate units.
    Both paths use the symmetric part of the physical inertia.

    Args:
        mass: Positive-definite inertia, shape ``(nv, nv)``.

    Returns:
        Cholesky factor and diagonal scales for the compilation target.
    """
    return jax.lax.platform_dependent(
        mass,
        cpu=lambda matrix: InertiaFactors(
            jnp.linalg.cholesky(0.5 * (matrix + matrix.T)),
            jnp.ones(matrix.shape[0], dtype=matrix.dtype),
        ),
        default=_factor_equilibrated_inertia,
    )


def solve_factored(factors: InertiaFactors, rhs: jax.Array) -> jax.Array:
    """Solve with reusable factors, undoing any diagonal equilibration.

    Args:
        factors: Output of :func:`factor_inertia`.
        rhs: Right-hand side, shape ``(nv,)`` or ``(nv, k)``.

    Returns:
        Solution with the same shape as ``rhs``.
    """
    scale = factors.scale if rhs.ndim == 1 else factors.scale[:, None]
    return cho_solve((factors.matrix, True), rhs / scale) / scale


def solve_equilibrated_inertia(mass: jax.Array, rhs: jax.Array) -> jax.Array:
    """Solve accelerator inertia systems with diagonal scaling and implicit AD.

    Scaling normalizes the diagonal without changing the physical equation or
    adding regularization. Differentiate the symmetric inertia equation rather
    than the scaling and factorization, retaining gradients of the original
    model parameters and supporting higher derivatives.

    Args:
        mass: Symmetric positive-definite inertia, shape ``(nv, nv)``.
        rhs: Right-hand side, shape ``(nv,)`` or ``(nv, k)``.

    Returns:
        Solution of the symmetrized inertia equation.
    """
    symmetric = 0.5 * (mass + mass.T)
    factors = _factor_equilibrated_inertia(jax.lax.stop_gradient(symmetric))
    return jax.lax.custom_linear_solve(
        lambda vector: symmetric @ vector,
        rhs,
        solve=lambda _, vector: solve_factored(factors, vector),
        symmetric=True,
    )


def has_tangent(tree: Any) -> bool:
    """Determine symbolic activity of a filtered tangent tree.

    Args:
        tree: Tangent PyTree with ``None`` for inactive leaves.

    Returns:
        Whether any leaf is active, independent of its numerical value.
    """
    return any(x is not None for x in jax.tree.leaves(tree))


def instantiate(tangent: Array | None, primal: Array) -> Array:
    """Materialize an inactive array direction as zero.

    Args:
        tangent: Array direction or ``None`` for an inactive input.
        primal: Array supplying the shape and dtype.

    Returns:
        The supplied direction, or a zero array matching ``primal``.
    """
    return jnp.zeros_like(primal) if tangent is None else tangent


def ad_terms_jvp(primals: TermsPrimals, tangents: TermsTangents) -> tuple[Terms, Terms]:
    """Evaluate one joint autodiff assembly for active state and parameter inputs.

    Args:
        primals: Model, configuration, and generalized velocity.
        tangents: Corresponding directions; inactive leaves are ``None``.

    Returns:
        Primal ``(M, Cv, G)`` and their array-valued directional derivatives.
    """
    values, directions = eqx.filter_jvp(
        lambda model, position, velocity: model._assemble_dynamics_terms(
            position, velocity
        ),
        primals,
        tangents,
    )
    return values, jax.tree.map(
        instantiate, directions, values, is_leaf=lambda x: x is None
    )


def passive_force_jvp(
    primals: TermsPrimals, tangents: TermsTangents
) -> tuple[Array, Array]:
    """Apply shared passive-force blocks to configuration and velocity directions.

    Args:
        primals: Model, configuration ``(nq,)``, and velocity ``(nv,)``.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Required passive effort and its direction, each shape ``(nv,)``.
        Enabled custom mode uses analytical component blocks with local AD
        fallbacks. Parameter directions and disabled mode use joint AD.
    """
    robot, q, v = primals
    drobot, dq, dv = tangents
    if has_tangent(drobot) or not custom_jvp_enabled():
        value, direction = eqx.filter_jvp(
            lambda model, q, v: model._passive_force(q, v), primals, tangents
        )
        return value, instantiate(direction, value)
    value = robot._passive_force(q, v)
    direction = jnp.zeros_like(value)
    if dq is not None or dv is not None:
        force_q, force_v = robot.passive_force_jacobians(q, v)
        if dq is not None:
            direction = direction + force_q @ dq
        if dv is not None:
            direction = direction + force_v @ dv
    return value, direction


def actuation_force_jvp(primals: tuple, tangents: tuple) -> tuple[Array, Array]:
    """Contract shared actuator blocks with active state and control directions.

    Args:
        primals: Model, configuration ``(nq,)``, velocity ``(nv,)``, and
            controls ``(nu,)``.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Actuator force and its direction, each shape ``(nv,)``. Parameter
        directions or disabled custom mode use joint AD of the protected primal.
    """
    robot, q, v, u = primals
    drobot, dq, dv, du = tangents
    if has_tangent(drobot) or not custom_jvp_enabled():
        value, direction = eqx.filter_jvp(
            lambda model, q, v, u: model._actuation_force(q, u, v), primals, tangents
        )
        return value, instantiate(direction, value)
    value = robot._actuation_force(q, u, v)
    direction = jnp.zeros_like(value)
    if dq is not None or dv is not None or du is not None:
        force_q, force_v, force_u = robot.actuation_force_jacobians(q, v, u)
        if dq is not None:
            direction = direction + force_q @ dq
        if dv is not None:
            direction = direction + force_v @ dv
        if du is not None:
            direction = direction + force_u @ du
    return value, direction


def applied_force_jvp(primals: tuple, tangents: tuple) -> tuple[Array, Array]:
    """Apply shared component blocks to state, control, and external-force directions.

    Args:
        primals: Model, configuration ``(nq,)``, velocity ``(nv,)``, controls
            ``(nu,)``, and external generalized force ``(nv,)``.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Net applied force and its direction, each shape ``(nv,)``. Actuator
        blocks and required passive blocks share the explicit matrix dispatch,
        including floating-base projection and component AD fallbacks. Parameter
        directions and disabled custom mode differentiate the full force law.
    """
    robot, q, v, u, external = primals
    drobot, dq, dv, du, dext = tangents
    if has_tangent(drobot) or not custom_jvp_enabled():
        value, direction = eqx.filter_jvp(
            lambda model, q, v, u, external: model._applied_force(q, v, u, external),
            primals,
            tangents,
        )
        return value, instantiate(direction, value)
    passive, dpassive = passive_force_jvp((robot, q, v), (drobot, dq, dv))
    actuation, dactuation = actuation_force_jvp((robot, q, v, u), (drobot, dq, dv, du))
    value = actuation + external - passive
    direction = dactuation - dpassive
    if dext is not None:
        direction = direction + dext
    return value, direction


def forward_dynamics_jvp(
    primals: ForwardPrimals,
    tangents: ForwardTangents,
    *,
    terms_action: TermsAction = ad_terms_jvp,
    inertial_state_action: InertialStateAction | None = None,
    prepare_state_action: PreparedStateAction | None = None,
) -> tuple[Array, Array]:
    """Differentiate ``M a = applied - c - g`` with one reusable factorization.

    Args:
        primals: Model, time, packed state, and optional actuation arguments.
        tangents: Corresponding directions; inactive leaves are ``None``.
        terms_action: Bound composition returning primal and directional ``(M, Cv, G)``.
        inertial_state_action: Optional ``(q, v, a, dq, dv)`` action for contracted inertial effort.
        prepare_state_action: Optional ``(q, v, dq, dv)`` factory returning
            primal terms and an acceleration-to-inertial-direction callable.
            It shares local motion between mass assembly and the state action.

    Returns:
        Primal packed state derivative and its direction. Parameter inputs use joint
        autodiff; symbolically inactive inputs omit their contributions.
    """
    robot, _, y, args = primals
    drobot, _, dy, dargs = tangents
    q, v, auxiliary = robot.split_state(y)
    dq, dv, _ = (None, None, None) if dy is None else robot.split_state(dy)
    u, external = robot._actuation_inputs(args, y.dtype)
    du = None if dargs is None else dargs[0]
    dext = dargs[1] if dargs is not None and len(dargs) == 2 else None
    parameter_active = has_tangent(drobot)
    if parameter_active:
        terms_action = ad_terms_jvp
        inertial_state_action = None
        prepare_state_action = None
    contracted = dy is not None and inertial_state_action is not None
    prepared_action = None
    if dy is not None and prepare_state_action is not None:
        (mass, convective, gravity), prepared_action = prepare_state_action(
            q, v, dq, dv
        )
    elif (dy is None and not parameter_active) or contracted:
        mass, convective, gravity = robot._assemble_dynamics_terms(q, v)
    else:
        (mass, convective, gravity), (dm, dc, dg) = terms_action(
            (robot, q, v), (drobot, dq, dv)
        )

    force, dforce = applied_force_jvp(
        (robot, q, v, u, external), (drobot, dq, dv, du, dext)
    )

    solve = robot._prepare_inertia_solver(q, mass)
    acceleration = solve(force - convective - gravity)
    if prepared_action is not None:
        inertial_direction = prepared_action(acceleration)
    elif contracted:
        inertial_direction = inertial_state_action(q, v, acceleration, dq, dv)
    elif dy is None and not parameter_active:
        inertial_direction = jnp.zeros_like(v)
    else:
        inertial_direction = dm @ acceleration + dc + dg
    da = solve(dforce - inertial_direction)
    # The standard map has a shared analytical JVP; overrides follow their own law.
    qdot, dqdot = eqx.filter_jvp(
        lambda model, q, v: model.configuration_derivative(q, v),
        (robot, q, v),
        (drobot, dq, dv),
    )
    return (
        robot.pack_state(qdot, acceleration, jnp.zeros_like(auxiliary)),
        robot.pack_state(instantiate(dqdot, qdot), da, jnp.zeros_like(auxiliary)),
    )


def inverse_dynamics_jvp(
    primals: InversePrimals,
    tangents: InverseTangents,
    *,
    terms_action: TermsAction = ad_terms_jvp,
    inertial_state_action: InertialStateAction | None = None,
    inertial_effort_action: InertialEffortAction | None = None,
) -> tuple[Array, Array]:
    """Compose required-effort derivatives from inertial and passive forces.

    Args:
        primals: Model, configuration, velocity, and acceleration.
        tangents: Corresponding directions; inactive leaves are ``None``.
        terms_action: Composition returning primal and directional ``(M, Cv, G)``.
        inertial_state_action: Optional ``(q, v, a, dq, dv)`` action for contracted inertial effort.
        inertial_effort_action: Optional ``(q, v, a, dq, dv, da)``
            recurrence returning inertial effort and its direction without a mass matrix.

    Returns:
        Required effort and its direction, each of shape ``(num_velocities,)``.
        Inertial recurrences apply acceleration directions without forming inertia.
    """
    robot, q, v, acceleration = primals
    drobot, dq, dv, da = tangents
    parameter_active = has_tangent(drobot)
    passive, dpassive = passive_force_jvp((robot, q, v), (drobot, dq, dv))
    if not parameter_active and inertial_effort_action is not None:
        effort, direction = inertial_effort_action(
            q,
            v,
            acceleration,
            instantiate(dq, q),
            instantiate(dv, v),
            instantiate(da, acceleration),
        )
        return effort + passive, direction + dpassive
    state_active = dq is not None or dv is not None
    if parameter_active:
        terms_action = ad_terms_jvp
        inertial_state_action = None
    if not parameter_active and (not state_active or inertial_state_action is not None):
        mass, convective, gravity = robot._assemble_dynamics_terms(q, v)
        direction = (
            inertial_state_action(
                q, v, acceleration, instantiate(dq, q), instantiate(dv, v)
            )
            if state_active
            else jnp.zeros_like(v)
        )
    else:
        (mass, convective, gravity), (dm, dc, dg) = terms_action(
            (robot, q, v), (drobot, dq, dv)
        )
        direction = dm @ acceleration + dc + dg
    direction = direction + dpassive
    if da is not None:
        direction = direction + mass @ da
    return mass @ acceleration + convective + gravity + passive, direction


def terms_jvp(
    primals: TermsPrimals,
    tangents: TermsTangents,
    *,
    state_action: StateTermsAction | None = None,
) -> tuple[Terms, Terms]:
    """Compose optional state actions with joint parameter differentiation.

    Args:
        primals: Model, configuration, and generalized velocity.
        tangents: Corresponding directions, with ``None`` for inactive leaves.
        state_action: Optional bound recurrence returning ``M, c, g, dM, dc, dg``
            for ``q, v, dq, dv``. A missing action selects autodiff.

    Returns:
        Primal dynamics terms and their directional derivatives. Parameter
        requests use one joint autodiff assembly.
    """
    robot, q, v = primals
    drobot, dq, dv = tangents
    if has_tangent(drobot) or state_action is None:
        return ad_terms_jvp(primals, tangents)
    if dq is None and dv is None:
        values = robot._assemble_dynamics_terms(q, v)
        return values, jax.tree.map(jnp.zeros_like, values)
    values = state_action(q, v, instantiate(dq, q), instantiate(dv, v))
    return values[:3], values[3:]


def inertial_state_action(
    pushforward: InertialStateAction,
    q: Array,
    v: Array,
    acceleration: Array,
    dq: Array,
    dv: Array,
) -> Array:
    """Apply a model's matrix-direction recurrence to one state direction.

    Args:
        pushforward: Bound recurrence accepting configuration/velocity direction
            matrices and returning inertial-force direction columns.
        q: Configuration, shape ``(nq,)``.
        v: Velocity, shape ``(nv,)``.
        acceleration: Fixed acceleration, shape ``(nv,)``.
        dq: Configuration direction, shape ``(nq,)``.
        dv: Velocity direction, shape ``(nv,)``.

    Returns:
        Inertial-force direction, shape ``(nv,)``.
    """
    return pushforward(q, v, acceleration, dq[:, None], dv[:, None])[:, 0]
