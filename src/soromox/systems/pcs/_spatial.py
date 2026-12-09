"""Spatial forward dynamics and implicit derivatives for PCS.

The JAX operations are device-independent. Current dispatch selects this solver
on CPU and retains the existing dense factorization on accelerators. That routing
preserves accelerator behavior; it is not a restriction of the spatial algorithm
or a measured performance comparison with the dense solver on GPU.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from soromox.systems import _articulated
from soromox.systems import _dynamics as shared
from soromox.systems import _inertia_derivatives as inertial
from soromox.systems.components.inertia import spatial_mass_action
from soromox.systems.gvs import _derivatives as derivatives
from soromox.systems.gvs import _dynamics as spatial
from soromox.utils.lie_algebra import se3


def prepare(model, q, v):
    """Prepare PCS node operators in body coordinates.

    Args:
        model: PCS model.
        q: Configuration vector.
        v: Generalized velocity vector.

    Returns:
        Nodes and initial root motion.
    """
    ops, ids, masses = model._inertial_derivative_nodes(q, v, jnp.zeros_like(v))
    nodes = spatial._Nodes(
        ops[0],
        ops[0] @ ops[1],
        jnp.einsum("nij,nj->ni", ops[0], ops[10]),
        jnp.einsum("nij,nj->ni", ops[0], ops[11]),
        ids,
        masses,
    )
    motion, base, _ = inertial.root_state(
        model, q, v, jnp.zeros_like(v), jnp.zeros((q.size, 1)), jnp.zeros((v.size, 1))
    )
    bj = jnp.zeros((6, v.size), dtype=q.dtype)
    if model.floating_base:
        bj = bj.at[:, :6].set(base)
    return nodes, (bj, *motion[:3])


def backward(model, nodes, own, bj):
    """Accumulate and project spatial wrenches.

    Args:
        model: PCS model.
        nodes: Prepared body operators.
        own: Node wrench columns.
        bj: Root body velocity map.

    Returns:
        Generalized effort columns.
    """

    def step(child, inputs):
        """Accumulate a child wrench.

        Args:
            child: Downstream wrench columns.
            inputs: Inverse adjoint and local wrench.

        Returns:
            Parent wrench and accumulated node wrench.
        """
        x, w = inputs
        total = child + w
        return x.T @ total, total

    root, totals = jax.lax.scan(
        step, jnp.zeros_like(own[0]), (nodes.inverse_adjoints, own), reverse=True
    )
    return model._project_inertial_wrenches(
        nodes.subspaces, totals, root, bj, nodes.indices
    )


def bias(model, nodes, initial):
    """Evaluate convective and gravitational effort.

    Args:
        model: PCS model.
        nodes: Prepared body operators.
        initial: Root Jacobian, velocity, bias, and gravity.

    Returns:
        Generalized inertial bias vector.
    """
    _, v, b, g = spatial._motion(nodes, initial, mass=False)
    momentum = spatial_mass_action(nodes.inertias, v)
    wrench = spatial_mass_action(nodes.inertias, b - g) + jax.vmap(
        se3.coadjoint_action
    )(v, momentum)
    return backward(model, nodes, wrench[..., None], initial[0])[:, 0]


def solver(model, nodes, initial):
    """Prepare local factors and an implicitly differentiated solve.

    Args:
        model: PCS model.
        nodes: Prepared body operators and inertias.
        initial: Root motion tuple.

    Returns:
        Callable solving force vectors or columns.
    """
    ends = model._segment_dof_ends
    widths = [b - a for a, b in zip((0, *ends[:-1]), ends, strict=True)]
    counts = [nodes.indices.shape[0] // model.num_segments] * model.num_segments
    factored = _articulated.factor(model, nodes, initial[0], widths, counts)

    def action(a):
        """Apply the physical inertia equation.

        Args:
            a: Generalized acceleration.

        Returns:
            Generalized inertial effort.
        """

        def step(parent, inputs):
            """Propagate spatial acceleration.

            Args:
                parent: Parent spatial acceleration.
                inputs: Inverse adjoint, local subspace, and coordinate indices.

            Returns:
                Node acceleration as carry and output.
            """
            x, s, ids = inputs
            value = x @ parent + s @ jnp.take(a, ids, mode="fill", fill_value=0)
            return value, value

        _, acc = jax.lax.scan(
            step,
            initial[0] @ a,
            (nodes.inverse_adjoints, nodes.subspaces, nodes.indices),
        )
        return backward(
            model,
            nodes,
            spatial_mass_action(nodes.inertias, acc)[..., None],
            initial[0],
        )[:, 0]

    def solve(rhs):
        """Solve an inertia system using shared factors.

        Args:
            rhs: Generalized force vector or matrix.

        Returns:
            Acceleration with the same shape as rhs.
        """
        if rhs.ndim == 2:
            return jax.vmap(solve, in_axes=1, out_axes=1)(rhs)
        return jax.lax.custom_linear_solve(
            action, rhs, solve=lambda _, b: factored(b), symmetric=True
        )

    return solve


def forward(model, t, y, args=None):
    """Evaluate PCS forward dynamics with spatial block elimination.

    Args:
        model: PCS model.
        t: Time accepted by the dynamics interface.
        y: Packed state.
        args: Optional control and external effort tuple.

    Returns:
        Packed state derivative.
    """
    q, v, aux = model.split_state(y)
    u, external = model._actuation_inputs(args, y.dtype)
    nodes, initial = prepare(model, q, v)
    a = solver(model, nodes, initial)(
        model._applied_force(q, v, u, external) - bias(model, nodes, initial)
    )
    return model.pack_state(
        model.configuration_derivative(q, v), a, jnp.zeros_like(aux)
    )


def jvp(primals, tangents):
    """Compose state actions and spatial solves for implicit derivatives.

    Args:
        primals: Model, time, state, and actuation tuple.
        tangents: Corresponding filtered directions.

    Returns:
        Primal state derivative and its direction; parameter directions use AD.
    """
    model, _, y, args = primals
    dm, _, dy, dargs = tangents
    if shared.has_tangent(dm):
        return eqx.filter_jvp(forward, primals, tangents)
    q, v, aux = model.split_state(y)
    dq, dv, _ = (None, None, None) if dy is None else model.split_state(dy)
    if dy is None:
        nodes, initial = prepare(model, q, v)

        def action(a):
            """Return zero for an inactive state direction.

            Args:
                a: Solved acceleration.

            Returns:
                Zero effort direction.
            """
            return jnp.zeros_like(a)
    else:
        nodes, initial, action = derivatives._prepare_forward_motion(
            model, q, v, dq, dv
        )
    u, external = model._actuation_inputs(args, y.dtype)
    du = None if dargs is None else dargs[0]
    de = dargs[1] if dargs is not None and len(dargs) == 2 else None
    f, df = shared.applied_force_jvp((model, q, v, u, external), (dm, dq, dv, du, de))
    solve = solver(model, nodes, initial)
    a = solve(f - bias(model, nodes, initial))
    da = solve(df - action(a))
    qdot, dqdot = eqx.filter_jvp(
        lambda m, q, v: m.configuration_derivative(q, v), (model, q, v), (dm, dq, dv)
    )
    return model.pack_state(qdot, a, jnp.zeros_like(aux)), model.pack_state(
        shared.instantiate(dqdot, qdot), da, jnp.zeros_like(aux)
    )


def prepare_inertia_solver(model, q, inertia):
    """Select the CPU spatial solver or existing accelerator factorization.

    Args:
        model: PCS model.
        q: Configuration vector.
        inertia: Dense generalized inertia matrix.

    Returns:
        Callable solving vector or matrix force inputs.
    """
    factors = shared.factor_inertia(inertia)
    spatial_solve = solver(
        model, *prepare(model, q, jnp.zeros(model.num_velocities, dtype=q.dtype))
    )
    return lambda rhs: jax.lax.platform_dependent(
        rhs,
        cpu=spatial_solve,
        default=lambda value: shared.solve_factored(factors, value),
    )
