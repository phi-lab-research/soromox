"""Recursive JAX virtual-joint dynamics for the existing GVS serial model.

Each Magnus cell is a virtual joint sharing its link's strain coordinates.
Motion propagates forward; quadrature wrenches and their acceleration
Jacobians propagate backward. The mass matrix is d(ID)/d(acceleration),
assembled analytically, without differentiating an inverse-dynamics call or
forming J.T @ inertia @ J at every quadrature point.

The implementation follows the recursion in SoRoSim++ (main 57369d09 and
anup_dev 2d6f8288), using SoRoMoX's Lie operators and physical conventions.
It includes no elasticity, damping or actuation in inverse_dynamics; these
are applied by forward_dynamics, as in the standard SoRoMoX path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array, lax

from soromox.systems.components.inertia import has_custom_inertia, spatial_mass_action
from soromox.systems.gvs.primitives import Joint
from soromox.utils.lie_algebra import se3

if TYPE_CHECKING:
    from soromox.systems.gvs.core import GVS


class SpatialKinematics(NamedTuple):
    """Virtual-node poses, body Jacobians, twists and acceleration bias.

    Nodes are ordered by segment: its physical joint, then each Magnus cell
    (interior quadrature points followed by the tip). Heterogeneous padding is
    excluded. ``bias_accelerations`` means acceleration at zero generalized
    acceleration, including the moving-frame term for a floating base.
    """

    poses: Array
    jacobians: Array
    velocities: Array
    bias_accelerations: Array


class _Nodes(NamedTuple):
    transforms: Array
    inverse_adjoints: Array
    subspaces: Array
    velocities: Array
    biases: Array
    indices: Array
    inertias: Array


def _prepare(model: GVS, q: Array, v: Array, *, kinematic_nodes: bool = False):
    """Evaluate independent local joints/cells before either recursion."""
    n = model.num_velocities
    if model.floating_base:
        q = model.normalize_configuration(q)
        _, internal_q = model.split_configuration(q)
        _, internal_v = model.split_velocity(v)
        base_j, base_bias, base_v, base_g = model._floating_base_body_kinematics(q, v)
        base_j = jnp.pad(base_j, ((0, 0), (0, model.num_internal_dofs)))
        base_width = model.num_base_velocities
        base_pose = model.base_transform_from_configuration(q)
    else:
        internal_q, internal_v = q, v
        base_j = jnp.zeros((6, n), dtype=q.dtype)
        base_bias = base_v = jnp.zeros(6, dtype=q.dtype)
        base_g = se3.adjoint_inverse(model.g0) @ model.g
        base_width = 0
        base_pose = model.g0
    qb = model._min_size_gathered(internal_q)
    vb = model._min_size_gathered(internal_v)

    def joint(i):
        g, x, _, s, sd, velocity = model._joint_jacobian_time_derivative_step_terms(
            model.B_joint[i], model.xi_ref_joint[i], qb[i, 0], vb[i, 0]
        )
        return g, x, x @ s, x @ velocity, x @ (sd @ vb[i, 0])

    def cell(i, k):
        g, t, td, x, z, zd = model._compact_magnus_jacobian_time_derivative_step_terms(
            model.segment_lengths[i],
            model.integration_points[i, k + 1] - model.integration_points[i, k],
            qb[i, 1],
            vb[i, 1],
            model.link_basis_rows[i],
            model.scaled_B_Z1_values[i, k],
            model.scaled_B_Z2_values[i, k],
            model.xi_ref_Z1[i, k],
            model.xi_ref_Z2[i, k],
        )
        s = x @ (t @ z)
        velocity = s @ vb[i, 1]
        bias = x @ (td @ (z @ vb[i, 1]) + t @ (zd @ vb[i, 1]))
        return g, x, s, velocity, bias

    # Evaluate only real nodes. Fixed joints are identity transforms in the
    # canonical GVS representation; a final massless tip cannot affect forces.
    structure = model.structure.segments
    full = has_custom_inertia(model.params.link)
    joint_segments = [
        i
        for i, seg in enumerate(structure)
        if kinematic_nodes or seg.joint.type != "fixed"
    ]
    cell_segments, cell_indices, mass_indices, ordering = [], [], [], []
    for i, seg in enumerate(structure):
        if i in joint_segments:
            ordering.append(joint_segments.index(i))
        count = seg.num_gauss_points + 1
        if not kinematic_nodes and not full and i == model.num_segments - 1:
            count -= 1
        for k in range(count):
            ordering.append(len(joint_segments) + len(cell_segments))
            cell_segments.append(i)
            cell_indices.append(k)
            mass_indices.append(
                model.max_num_gauss_points if k == seg.num_gauss_points else k
            )
    ji = jnp.array(joint_segments, dtype=jnp.int32)
    ci = jnp.array(cell_segments, dtype=jnp.int32)
    ck = jnp.array(cell_indices, dtype=jnp.int32)
    order = jnp.array(ordering, dtype=jnp.int32)
    joints = jax.vmap(joint)(ji)
    links = jax.vmap(cell)(ci, ck)
    terms = jax.tree.map(
        lambda a, b: jnp.concatenate((a, b), axis=0)[order], joints, links
    )
    indices = jnp.where(model.gather_mask, model.gather_indices + base_width, n)
    indices = jnp.concatenate((indices[ji, 0], indices[ci, 1]), axis=0)[order]
    packed = model.weighted_inertias
    if not full:
        packed = jnp.concatenate((packed, jnp.zeros_like(packed[:, :1])), axis=1)
    cell_masses = packed[ci, jnp.array(mass_indices, dtype=jnp.int32)]
    masses = jnp.concatenate(
        (
            jnp.zeros((len(joint_segments), packed.shape[-1]), dtype=q.dtype),
            cell_masses,
        ),
        axis=0,
    )[order]
    return (
        _Nodes(*terms, indices, masses),
        (base_j, base_v, base_bias, base_g),
        base_pose,
    )


def _motion(
    nodes: _Nodes,
    initial,
    acceleration: Array | None = None,
    *,
    mass: bool = True,
    inertia_actions: bool = False,
    scan_unroll: int = 1,
):
    """Propagate body motion and optionally emit only each node's inertia action.

    With ``inertia_actions=True``, the reverse dynamics sweep needs no stored
    Jacobian, velocity, bias or gravity histories beyond the scan carry.
    """
    base_j, base_v, base_bias, base_g = initial
    if acceleration is not None:
        base_bias = base_bias + base_j @ acceleration
        padded = jnp.pad(acceleration, (0, 1))
        local_a = jax.vmap(lambda s, ids: s @ padded[ids])(
            nodes.subspaces, nodes.indices
        )
    else:
        local_a = jnp.zeros_like(nodes.biases)

    def step(carry, inputs):
        j, velocity, bias, gravity = carry
        x, s, local_v, local_bias, ids, a, inertia = inputs
        parent_v = x @ velocity
        velocity = parent_v + local_v
        bias = x @ bias + local_bias + se3.small_adjoint_action(parent_v, local_v) + a
        gravity = x @ gravity
        if mass:
            j = (x @ j).at[:, ids].add(s, mode="drop")
        state = j, velocity, bias, gravity
        if inertia_actions:
            momentum = spatial_mass_action(inertia, velocity)
            force = spatial_mass_action(inertia, bias) + se3.coadjoint_action(
                velocity, momentum
            )
            own = jnp.concatenate(
                (
                    spatial_mass_action(inertia, j),
                    force[:, None],
                    -spatial_mass_action(inertia, gravity)[:, None],
                ),
                axis=-1,
            )
            return state, own
        return state, state

    return lax.scan(
        step,
        (base_j, base_v, base_bias, base_g),
        (
            nodes.inverse_adjoints,
            nodes.subspaces,
            nodes.velocities,
            nodes.biases,
            nodes.indices,
            local_a,
            nodes.inertias,
        ),
        unroll=scan_unroll,
    )[1]


def _backward(
    model: GVS, nodes: _Nodes, own: Array, base_j: Array, scan_unroll: int = 1
):
    """Transport composite wrench columns and project only local coordinates."""

    def step(child, inputs):
        x, wrench = inputs
        total = child + wrench
        return x.T @ total, total

    root, totals = lax.scan(
        step,
        jnp.zeros_like(own[0]),
        (nodes.inverse_adjoints, own),
        reverse=True,
        unroll=scan_unroll,
    )
    # Cells of one rod share coordinates. Contract their subspaces in one
    # matrix product instead of materializing a node x local-DOF x global-DOF
    # tensor followed by repeated scatter-adds into the same generalized rows.
    blocks = []
    if model.floating_base:
        blocks.append(base_j[:, : model.num_base_velocities].T @ root)
    node = 0
    prefix = 0
    for i, segment in enumerate(model.structure.segments):
        joint_dofs = min(Joint.DICT_JOINT_TYPE_DOF[segment.joint.type], model.max_dof)
        if joint_dofs:
            blocks.append(nodes.subspaces[node, :, :joint_dofs].T @ totals[node])
            node += 1
        link_dofs = model.active_dof_prefixes[i] - prefix - joint_dofs
        prefix = model.active_dof_prefixes[i]
        count = segment.num_gauss_points + 1
        if not has_custom_inertia(model.params.link) and i == model.num_segments - 1:
            count -= 1
        if link_dofs:
            subspaces = nodes.subspaces[node : node + count, :, :link_dofs].reshape(
                count * 6, link_dofs
            )
            composite = totals[node : node + count].reshape(count * 6, own.shape[-1])
            blocks.append(subspaces.T @ composite)
        node += count
    return (
        jnp.concatenate(blocks, axis=0)
        if blocks
        else jnp.zeros((0, own.shape[-1]), dtype=own.dtype)
    )


def _terms(model: GVS, q: Array, v: Array, scan_unroll: int = 1):
    nodes, initial, _ = _prepare(model, q, v)
    # Form each node's inertia actions in the forward sweep; only these are
    # needed by the reverse pass, so intermediate motion histories stay local.
    own = _motion(nodes, initial, inertia_actions=True, scan_unroll=scan_unroll)
    result = _backward(model, nodes, own, initial[0], scan_unroll)
    return result[:, :-2], result[:, -2], result[:, -1]


@eqx.filter_jit
def dynamics_terms(
    model: GVS, q: Array, v: Array, *, scan_unroll: int = 1
) -> tuple[Array, Array, Array]:
    """Return ``(M, C @ v, G)`` using forward/backward virtual-joint sweeps.

    Args:
        model: Any serial GVS model, including a floating base and full inertias.
        q: Configuration, shape ``(num_coordinates,)`` or ``(batch, num_coordinates)``.
        v: Generalized velocity with matching batch shape and ``num_velocities`` columns.
        scan_unroll: Positive static number of nodes per compiled scan iteration.
            Larger values trade compilation cost for reduced loop overhead.

    Returns:
        Generalized mass matrix, velocity force and potential-gradient gravity.
        JIT, vmap, forward/reverse AD and differentiable model updates are supported.
    """
    if (
        not isinstance(scan_unroll, int)
        or isinstance(scan_unroll, bool)
        or scan_unroll < 1
    ):
        raise ValueError("scan_unroll must be a positive integer.")
    if q.ndim == 2 and v.ndim == 2:
        if (
            q.shape != (v.shape[0], model.num_coordinates)
            or v.shape[1] != model.num_velocities
        ):
            raise ValueError(
                "Expected matching GVS configuration and velocity batches."
            )
        return jax.vmap(lambda qi, vi: _terms(model, qi, vi, scan_unroll))(q, v)
    if q.shape != (model.num_coordinates,) or v.shape != (model.num_velocities,):
        raise ValueError(
            "Expected GVS configuration and velocity vectors or matching batches."
        )
    return _terms(model, q, v, scan_unroll)


@eqx.filter_jit
def inverse_dynamics(
    model: GVS, q: Array, v: Array, acceleration: Array, *, scan_unroll: int = 1
) -> Array:
    """Return inertial/gravitational effort ``M @ acceleration + C @ v + G``.

    This value-only RNEA does not construct a mass matrix or global Jacobians.
    Use ``jax.vmap`` for batches. Elasticity, damping and actuation are excluded.
    """
    nodes, initial, _ = _prepare(model, q, v)
    _, velocity, bias, gravity = _motion(
        nodes, initial, acceleration, mass=False, scan_unroll=scan_unroll
    )
    momentum = spatial_mass_action(nodes.inertias, velocity)
    wrench = spatial_mass_action(nodes.inertias, bias - gravity) + jax.vmap(
        se3.coadjoint_action
    )(velocity, momentum)
    return _backward(model, nodes, wrench[..., None], initial[0], scan_unroll)[:, 0]


@eqx.filter_jit
def spatial_kinematics(
    model: GVS, q: Array, v: Array, *, scan_unroll: int = 1
) -> SpatialKinematics:
    """Return world poses and body motion at every physical/virtual joint tip."""
    nodes, initial, base_pose = _prepare(model, q, v, kinematic_nodes=True)
    j, velocity, bias, _ = _motion(nodes, initial, scan_unroll=scan_unroll)

    def step(pose, transform):
        pose = pose @ transform
        return pose, pose

    poses = lax.scan(step, base_pose, nodes.transforms, unroll=scan_unroll)[1]
    return SpatialKinematics(poses, j, velocity, bias)


@eqx.filter_jit
def forward_dynamics(
    model: GVS,
    t: Array,
    y: Array,
    actuation_args: tuple | None = None,
    *,
    scan_unroll: int = 1,
) -> Array:
    """Evaluate the standard GVS state derivative with recursive JAX dynamics.

    The state, inputs, passive forces, actuation and solve follow
    ``GVS.forward_dynamics``. This convenience entry point selects JAX explicitly.
    """
    del t
    q, v, auxiliary = model.split_state(y)
    if actuation_args is not None and len(actuation_args) not in (1, 2):
        raise ValueError("actuation_args must be a tuple of length 1 or 2.")
    u = None if actuation_args is None else actuation_args[0]
    external = (
        None if actuation_args is None or len(actuation_args) < 2 else actuation_args[1]
    )
    if u is None:
        u = jnp.zeros(model.num_actuators, dtype=y.dtype)
    if external is None:
        external = jnp.zeros(model.num_velocities, dtype=y.dtype)
    m, c, g = _terms(model, q, v, scan_unroll)
    effort = (
        model.actuation_force(q, u, qd=v, backend="jax")
        + external
        - c
        - g
        - model.elastic_force(q)
        - model.damping_matrix(q) @ v
    )
    a = model._solve_inertia(m, effort)
    return jnp.concatenate(
        (model.configuration_derivative(q, v), a, jnp.zeros_like(auxiliary))
    )


@eqx.filter_jit
def coriolis_matrix(model: GVS, q: Array, v: Array) -> Array:
    """Return the existing matrix convention using recursive wrench projection.

    Forward dynamics uses the contracted force directly. The explicit matrix
    query also needs the time derivative of the body Jacobian; obtain it by a
    directional derivative of the same forward motion sweep.
    """
    if model.floating_base:
        return 0.5 * jax.jacfwd(lambda vi: _terms(model, q, vi)[1])(v)
    nodes, initial, _ = _prepare(model, q, v)
    jacobians, velocity, _, _ = _motion(nodes, initial)

    def body_jacobians(qi):
        ni, ii, _ = _prepare(model, qi, v)
        return _motion(ni, ii)[0]

    derivative = jax.jvp(body_jacobians, (q,), (v,))[1]
    momentum = spatial_mass_action(nodes.inertias, jacobians)
    coadjoint_columns = jax.vmap(se3.coadjoint_action, in_axes=(None, 1), out_axes=1)
    own = spatial_mass_action(nodes.inertias, derivative) + jax.vmap(coadjoint_columns)(
        velocity, momentum
    )
    return _backward(model, nodes, own, initial[0])
