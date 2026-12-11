"""JAX dynamics assembly for serial GVS models.

Each Magnus cell is a virtual joint sharing its link's strain coordinates.
Motion propagates forward. Small models on CUDA and small general models on CPU
project body inertia actions through their Jacobians. Other layouts propagate composite wrenches
backward. Both assemblies use explicit mechanics without AD transforms.

These internal helpers assemble inertial and gravitational terms. The public
GVS methods add passive and applied forces.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array, lax

from soromox.systems import _dynamics as shared_dynamics
from soromox.systems.components.inertia import mass_first_moment, spatial_mass_action
from soromox.systems.gvs import _articulated
from soromox.systems.gvs.primitives import Joint
from soromox.systems.gvs.strain_parameterization._layout import coordinate_order
from soromox.utils.lie_algebra import se3

from . import _kinematics, _magnus, _sampling

if TYPE_CHECKING:
    from soromox.systems.gvs.core import GVS


class _Nodes(NamedTuple):
    """Local spatial operators in serial chain order.

    Attributes:
        inverse_adjoints: Parent motion transport, shape ``(nodes, 6, 6)``.
        subspaces: Local body motion subspaces, shape ``(nodes, 6, max_dof)``.
        velocities: Relative body velocities, shape ``(nodes, 6)``.
        biases: Relative acceleration biases, shape ``(nodes, 6)``.
        indices: Global velocity indices, shape ``(nodes, max_dof)``; padding
            uses the out-of-range index ``num_velocities``.
        inertias: Weighted spatial inertias, shape ``(nodes, 6)`` for diagonal
            storage or ``(nodes, 36)`` for row-major full matrices.
    """

    inverse_adjoints: Array
    subspaces: Array
    velocities: Array
    biases: Array
    indices: Array
    inertias: Array


def _node_layout(model: GVS, dtype: jnp.dtype) -> tuple[Array, ...]:
    """Share node ordering, coordinate indices, and inertias with state rules.

    Args:
        model: GVS model with static chain structure and current parameters.
        dtype: Floating-point dtype for massless-node inertias.

    Returns:
        Joint segment indices, cell segment and cell indices, the serial
        permutation, global coordinate indices, and weighted node inertias.
    """
    # Evaluate only real nodes. Fixed joints are identity transforms in the
    # canonical GVS representation; a final massless tip cannot affect forces.
    structure = model.structure.segments
    full = model._has_custom_inertia
    joint_segments = [i for i, seg in enumerate(structure) if seg.joint.type != "fixed"]
    cell_segments, cell_indices, mass_indices, ordering = [], [], [], []
    for i, seg in enumerate(structure):
        if i in joint_segments:
            ordering.append(joint_segments.index(i))
        count = seg.num_gauss_points + 1
        if not full and i == model.num_segments - 1:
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
    n = model.num_velocities
    base_width = model.num_base_velocities if model.floating_base else 0
    indices = jnp.where(model.gather_mask, model.gather_indices + base_width, n)
    indices = jnp.concatenate((indices[ji, 0], indices[ci, 1]), axis=0)[order]
    packed = model.weighted_inertias
    if not full:
        packed = jnp.concatenate((packed, jnp.zeros_like(packed[:, :1])), axis=1)
    cell_masses = packed[ci, jnp.array(mass_indices, dtype=jnp.int32)]
    masses = jnp.concatenate(
        (
            jnp.zeros((len(joint_segments), packed.shape[-1]), dtype=dtype),
            cell_masses,
        ),
        axis=0,
    )[order]
    return ji, ci, ck, order, indices, masses


def _cell_motion(
    model: GVS,
    omega: Array,
    gradient: Array,
    omega_rate: Array,
    omega_bias: Array,
    local_qd: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    """Convert integrated-twist motion to local body-frame operators.

    Args:
        model: GVS model supplying the SE(3) numerical tolerances.
        omega: Integrated angular-first twist, shape ``(6,)``.
        gradient: Coordinate Jacobian of the integrated twist, shape ``(6, n)``.
        omega_rate: Time derivative of the integrated twist, shape ``(6,)``.
        omega_bias: Integrated-twist acceleration at zero coordinate acceleration,
            shape ``(6,)``.
        local_qd: Local coordinate rates, including execution padding, shape ``(n,)``.

    Returns:
        Pose ``(4, 4)``, inverse adjoint ``(6, 6)``, body motion subspace
        ``(6, n)``, relative velocity ``(6,)``, and acceleration bias ``(6,)``.
    """
    # A zero direction lets compilation discard the full matrix derivative.
    # Acceleration bias needs only its action on omega_rate.
    g, tangent, _ = se3._exp_with_left_jacobian_and_directional_derivative(
        omega, jnp.zeros_like(omega), model.global_eps, model.tangent_eps
    )
    # Keep local SE(3) evaluation out of its consumers' CUDA fusions.
    # CPU retains its existing fusion choices.
    g, tangent, gradient, omega_rate, omega_bias = lax.platform_dependent(
        (g, tangent, gradient, omega_rate, omega_bias),
        cuda=lax.optimization_barrier,
        default=lambda values: values,
    )
    inverse = se3.adjoint_inverse(g)
    subspace = inverse @ (tangent @ gradient)
    # Differentiating the inverse adjoint contributes -ad(v) @ v = 0.
    # Only contracted local derivatives are needed for acceleration bias.
    bias = inverse @ (
        se3._left_jacobian_rate_action(omega, omega_rate, model.tangent_eps)
        + tangent @ omega_bias
    )
    return g, inverse, subspace, subspace @ local_qd, bias


def _prepare(model: GVS, q: Array, qd: Array):
    """Evaluate independent local joint and Magnus-cell operators.

    Fixed joints and the terminal massless cell are omitted. Interior massless
    cells remain because they transport motion to downstream segments.

    Args:
        model: GVS model with static chain structure and current parameters.
        q: Configuration, shape ``(num_coordinates,)``.
        qd: Generalized velocity, shape ``(num_velocities,)``.

    Returns:
        Local node operators; the root body Jacobian, velocity, acceleration
        bias and gravity; and a pair of local poses ``(nodes, 4, 4)`` and
        the root pose ``(4, 4)`` for kinematic validation.
    """
    if not model._uses_fixed_strain_basis:
        return _prepare_general(model, q, qd)
    n = model.num_velocities
    if model.floating_base:
        q = model.normalize_configuration(q)
        _, internal_q = model.split_configuration(q)
        _, internal_qd = model.split_velocity(qd)
        base_j, base_bias, base_v, base_g = model._floating_base_body_kinematics(q, qd)
        base_j = jnp.pad(base_j, ((0, 0), (0, model.num_internal_dofs)))
        base_pose = model.base_transform_from_configuration(q)
    else:
        internal_q, internal_qd = q, qd
        base_j = jnp.zeros((6, n), dtype=q.dtype)
        base_bias = base_v = jnp.zeros(6, dtype=q.dtype)
        base_g = se3.adjoint_inverse(model.g0) @ model.g
        base_pose = model.g0
    qb = model._min_size_gathered(internal_q)
    vb = model._min_size_gathered(internal_qd)

    def joint(i):
        """Evaluate a joint in its child body frame.

        Args:
            i: Segment index.

        Returns:
            Pose, inverse adjoint, body motion subspace, relative body velocity,
            and relative acceleration bias for the joint.
        """
        g, x, _, s, sd, velocity = model._joint_jacobian_time_derivative_step_terms(
            model.B_joint[i], model.xi_ref_joint[i], qb[i, 0], vb[i, 0]
        )
        return g, x, x @ s, x @ velocity, x @ (sd @ vb[i, 0])

    def cell(i, k):
        """Evaluate one Magnus cell in its distal body frame.

        Args:
            i: Segment index.
            k: Cell index within the segment.

        Returns:
            Pose, inverse adjoint, body motion subspace, relative body velocity,
            and relative acceleration bias for the cell.
        """
        operators = _magnus.fixed_basis_kinematics(
            model.segment_lengths[i]
            * (model.integration_points[i, k + 1] - model.integration_points[i, k]),
            qb[i, 1],
            vb[i, 1],
            model.link_basis_rows[i],
            model.scaled_B_Z1_values[i, k],
            model.scaled_B_Z2_values[i, k],
            model.xi_ref_Z1[i, k],
            model.xi_ref_Z2[i, k],
        )
        return _cell_motion(model, *operators, vb[i, 1])

    ji, ci, ck, order, indices, masses = _node_layout(model, q.dtype)
    joints = jax.vmap(joint)(ji)
    links = jax.vmap(cell)(ci, ck)
    terms = jax.tree.map(
        lambda a, b: jnp.concatenate((a, b), axis=0)[order], joints, links
    )
    return (
        _Nodes(*terms[1:], indices, masses),
        (base_j, base_v, base_bias, base_g),
        (terms[0], base_pose),
    )


def _prepare_general(model, q, qd):
    """Sample each segment, then evaluate common cell motion algebra in one batch.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        qd: Generalized velocities corresponding to the configuration.

    Returns:
        Prepared chain nodes, root motion state, and root homogeneous pose.
    """
    q = _kinematics._promote_coordinates(model, q, qd)
    if model.floating_base:
        q = model.normalize_configuration(q)
        _, internal_qd = model.split_velocity(qd)
        base_j, base_bias, base_v, base_g = model._floating_base_body_kinematics(q, qd)
        base_j = jnp.pad(base_j, ((0, 0), (0, model.num_internal_dofs)))
        base_pose = model.base_transform_from_configuration(q)
    else:
        internal_qd = qd
        base_j = jnp.zeros((6, model.num_velocities), dtype=q.dtype)
        base_bias = base_v = jnp.zeros(6, dtype=q.dtype)
        base_g = se3.adjoint_inverse(model.g0) @ model.g
        base_pose = model.g0

    terms = []
    for i, (q_joint, q_link, offset) in enumerate(
        _kinematics.segment_coordinates(model, q)
    ):
        nj, nl = q_joint.size, q_link.size
        if nj:
            basis = model.B_joint[i, :, :nj]
            reference = model.xi_ref_joint[i]
            operators = (
                basis @ q_joint + reference,
                jnp.pad(basis, ((0, 0), (0, model.max_dof - nj))),
                basis @ internal_qd[offset : offset + nj],
                jnp.zeros(6, dtype=q.dtype),
                jnp.pad(internal_qd[offset : offset + nj], (0, model.max_dof - nj)),
            )
            terms.append(jax.tree.map(lambda value: value[None], operators))
        qd_link = internal_qd[offset + nj : offset + nj + nl]
        count = model.structure.segments[i].num_gauss_points + 1
        if not model._has_custom_inertia and i == model.num_segments - 1:
            count -= 1
        # The shared sweep's coordinate maps use canonical columns for linear
        # links and public columns for general fields.
        inverse = jnp.argsort(
            jnp.asarray(
                coordinate_order(model.params.segments[i].strain_parameterization),
                dtype=jnp.int32,
            )
        )

        def cell_terms(
            start, width, i=i, q_link=q_link, qd_link=qd_link, inverse=inverse, nl=nl
        ):
            """Prepare integrated-twist motion for one integration cell.

            Args:
                start: Normalized start abscissa of the current integration cell.
                width: Normalized cell width along the reference link.
                i: Row or segment index selected by the surrounding operation.
                q_link: Active link coordinates in public parameterization order, shape
                    ``(n,)``.
                qd_link: Link coordinate rates, shape ``(n,)``.
                inverse: Permutation from public link columns to execution columns.
                nl: Number of active link coordinates.

            Returns:
                Cell integrated twist, padded Jacobian, twist rate, bias, and padded
                coordinate rates.
            """
            segment = model.params.segments[i]
            scale = (
                1 / segment.link.length
                if model.scale_rotational_basis_by_length
                else 1.0
            )

            def sample(point):
                """Sample physical strain kinematics at one Magnus point.

                Args:
                    point: Zero-based material integration-point index.

                Returns:
                    Physical strain kinematics at one normalized Magnus node.
                """
                return _sampling.strain_kinematics(
                    segment.strain_parameterization,
                    segment.link.reference_strain,
                    point,
                    q_link,
                    qd_link,
                    angular_scale=scale,
                )

            operators = _magnus.magnus_kinematics(
                model.segment_lengths[i] * width,
                sample(start + model.Z1 * width),
                sample(start + model.Z2 * width),
            )
            omega, gradient, rate, bias = operators
            gradient = jnp.pad(gradient[:, inverse], ((0, 0), (0, model.max_dof - nl)))
            return (
                omega,
                gradient,
                rate,
                bias,
                jnp.pad(qd_link[inverse], (0, model.max_dof - nl)),
            )

        points = model.integration_points[i, : count + 1]
        terms.append(jax.vmap(cell_terms)(points[:-1], jnp.diff(points)))
    operators = jax.tree.map(lambda *xs: jnp.concatenate(xs), *terms)
    poses, inverse_adjoints, subspaces, velocities, biases = jax.vmap(
        lambda *args: _cell_motion(model, *args)
    )(*operators)
    *_, indices, inertias = _node_layout(model, q.dtype)
    return (
        _Nodes(inverse_adjoints, subspaces, velocities, biases, indices, inertias),
        (base_j, base_v, base_bias, base_g),
        (poses, base_pose),
    )


def _body_inertia_actions(inertia, jacobian, velocity, bias, gravity):
    """Return mass-Jacobian, convective, and gravity wrench columns at one node.

    Args:
        inertia: Quadrature-weighted spatial inertia in diagonal or full storage.
        jacobian: Body-frame geometric Jacobian, shape ``(6, nv)``.
        velocity: Local spatial or coordinate velocity used in the contraction.
        bias: Spatial acceleration at zero generalized acceleration.
        gravity: Gravity expressed in the same frame as the body motion.

    Returns:
        Mass-action columns followed by convective and gravity wrench columns.
    """
    momentum = spatial_mass_action(inertia, velocity)
    force = spatial_mass_action(inertia, bias) + se3.coadjoint_action(
        velocity, momentum
    )
    return jnp.concatenate(
        (
            spatial_mass_action(inertia, jacobian),
            force[:, None],
            -spatial_mass_action(inertia, gravity)[:, None],
        ),
        axis=-1,
    )


def _parallel_motion(nodes: _Nodes, initial):
    """Compute body histories with associative composition for CUDA assembly.

    A local operator maps parent motion to ``J' = X J + S``, ``v' = X v + u``
    and ``b' = X b + c + ad(X v) u``. Adjoint transforms preserve the Lie bracket,
    so composition is associative and admits a parallel prefix. This avoids a
    host-controlled GPU loop without changing the Magnus discretization.

    Args:
        nodes: Local body operators with global velocity indices.
        initial: Root body Jacobian, velocity, acceleration bias, and gravity.

    Returns:
        Body Jacobians, velocities, acceleration biases, and gravity at every node,
        with the same shapes and ordering as ``_motion(nodes, initial)``.
    """
    base_j, base_v, base_bias, base_g = initial

    def scatter(s, ids):
        """Motion-subspace matrix scattered into global velocity columns.

        Args:
            s: Local motion-subspace matrix before global column scattering.
            ids: Global velocity indices for the local subspace columns.

        Returns:
            Motion-subspace matrix scattered into global velocity columns.
        """
        return jnp.zeros_like(base_j).at[:, ids].add(s, mode="drop")

    local_j = jax.vmap(scatter)(nodes.subspaces, nodes.indices)

    def compose(parent, child):
        """Combined motion prefix mapping the distal state to the proximal prefix.

        Args:
            parent: Motion-transform and derivative state of the proximal chain prefix.
            child: Motion-transform and derivative state of the distal chain suffix.

        Returns:
            Combined motion prefix mapping the distal state to the proximal prefix.
        """
        px, pj, pv, pb = parent
        cx, cj, cv, cb = child
        velocity = cx @ pv
        return (
            cx @ px,
            cx @ pj + cj,
            velocity + cv,
            cx @ pb + cb + se3.small_adjoint_action(velocity, cv),
        )

    xs, js, vs, bs = lax.associative_scan(
        jax.vmap(compose),
        (nodes.inverse_adjoints, local_j, nodes.velocities, nodes.biases),
    )

    def apply(x, j, v, b):
        """Propagated body Jacobian, velocity, acceleration bias, and gravity.

        Args:
            x: Composed motion transport and affine prefix operands.
            j: Root geometric Jacobian.
            v: Spatial velocity carried by the motion recurrence.
            b: Spatial acceleration bias carried by the motion recurrence.

        Returns:
            Propagated body Jacobian, velocity, acceleration bias, and gravity.
        """
        pv = x @ base_v
        return (
            x @ base_j + j,
            pv + v,
            x @ base_bias + b + se3.small_adjoint_action(pv, v),
            x @ base_g,
        )

    return jax.vmap(apply)(xs, js, vs, bs)


def _motion(
    nodes: _Nodes,
    initial,
    qdd: Array | None = None,
    *,
    mass: bool = True,
    inertia_actions: bool = False,
):
    """Propagate body motion and optionally form each node's inertia action.

    With ``inertia_actions=True``, motion histories stay in the scan carry;
    only wrench columns are stored for the backward sweep.

    Args:
        nodes: Local joint and cell operators in chain order.
        initial: Root body Jacobian, velocity, acceleration bias and gravity.
        qdd: Generalized acceleration of shape ``(num_velocities,)``;
            ``None`` computes the velocity-dependent bias only.
        mass: Whether to propagate the body Jacobian needed for mass assembly.
        inertia_actions: Whether to emit inertia-weighted Jacobian columns,
            convective wrench and negative gravity wrench instead of motion.

    Returns:
        With ``inertia_actions=True``, wrench columns of shape
        ``(nodes, 6, num_velocities + 2)``. Otherwise, node histories of the
        body Jacobian, velocity, acceleration bias and gravity. Jacobian
        histories are meaningful only when ``mass=True``.
    """
    base_j, base_v, base_bias, base_g = initial
    if qdd is not None:
        base_bias = base_bias + base_j @ qdd
        padded = jnp.pad(qdd, (0, 1))
        local_a = jax.vmap(lambda s, ids: s @ padded[ids])(
            nodes.subspaces, nodes.indices
        )
    else:
        local_a = jnp.zeros_like(nodes.biases)

    def step(carry, inputs):
        """Transport motion through one node and add its local contribution.

        Args:
            carry: Parent body Jacobian, velocity, acceleration bias and gravity.
            inputs: Inverse adjoint, motion subspace, relative velocity and bias,
                global indices, local acceleration action and weighted inertia.

        Returns:
            Updated motion carry and either its inertia actions or its motion
            state, according to ``inertia_actions``.
        """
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
            own = _body_inertia_actions(inertia, j, velocity, bias, gravity)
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
    )[1]


def _backward(model: GVS, nodes: _Nodes, own: Array, base_j: Array):
    """Transport composite wrenches and project them onto local coordinates.

    Cells on the same rod share coordinates. Their contributions are summed
    before assembling the corresponding generalized-force rows.

    Args:
        model: GVS model providing the coordinate and segment structure.
        nodes: Local joint and cell operators in chain order.
        own: Node wrench columns, shape ``(nodes, 6, columns)``.
        base_j: Root body Jacobian, shape ``(6, num_velocities)``.

    Returns:
        Projected generalized-force columns, shape ``(num_velocities, columns)``.
    """

    def step(child, inputs):
        """Add a node wrench and transport the composite to its parent.

        Args:
            child: Composite wrench columns arriving from downstream nodes.
            inputs: Node inverse adjoint and its own wrench columns.

        Returns:
            Composite wrench in the parent frame and in the current node frame.
        """
        x, wrench = inputs
        total = child + wrench
        return x.T @ total, total

    root, totals = lax.scan(
        step,
        jnp.zeros_like(own[0]),
        (nodes.inverse_adjoints, own),
        reverse=True,
    )
    return _project_wrenches(model, nodes.subspaces, totals, root, base_j)


def _project_wrenches(
    model: GVS, subspaces: Array, totals: Array, root: Array, base_j: Array
) -> Array:
    """Project node wrenches using the shared-coordinate layout.

    Accepting subspaces independently also supports the product rule in the
    analytical state recurrence using the shared rod-coordinate layout.

    Args:
        model: GVS model providing the shared-coordinate layout.
        subspaces: Local motion subspaces, shape ``(nodes, 6, max_dof)``,
            expressed in the same frames as ``totals``.
        totals: Composite node wrenches, shape ``(nodes, 6, columns)``.
        root: Composite root wrench, shape ``(6, columns)``.
        base_j: Root body Jacobian, shape ``(6, num_velocities)``.

    Returns:
        Generalized-force columns, shape ``(num_velocities, columns)``.
    """
    # Cells of one rod share coordinates. Their subspaces and composite
    # wrenches contribute to the same generalized-force block.
    blocks = []
    if model.floating_base:
        blocks.append(base_j[:, : model.num_base_velocities].T @ root)
    node = 0
    prefix = 0
    for i, segment in enumerate(model.structure.segments):
        joint_dofs = min(Joint.DICT_JOINT_TYPE_DOF[segment.joint.type], model.max_dof)
        if joint_dofs:
            blocks.append(subspaces[node, :, :joint_dofs].T @ totals[node])
            node += 1
        link_dofs = model.active_dof_prefixes[i] - prefix - joint_dofs
        prefix = model.active_dof_prefixes[i]
        count = segment.num_gauss_points + 1
        if not model._has_custom_inertia and i == model.num_segments - 1:
            count -= 1
        if link_dofs:
            link_subspaces = subspaces[node : node + count, :, :link_dofs].reshape(
                count * 6, link_dofs
            )
            composite = totals[node : node + count].reshape(count * 6, totals.shape[-1])
            force = link_subspaces.T @ composite
            order = coordinate_order(model.params.segments[i].strain_parameterization)
            if order != tuple(range(link_dofs)):
                force = force[jnp.asarray(order, dtype=jnp.int32)]
            blocks.append(force)
        node += count
    return (
        jnp.concatenate(blocks, axis=0)
        if blocks
        else jnp.zeros((0, totals.shape[-1]), dtype=totals.dtype)
    )


def assemble_dynamics_terms(model: GVS, q: Array, qd: Array):
    """Assemble mass, convective force and gravity from spatial sweeps.

    Args:
        model: GVS model with its current physical parameters.
        q: Configuration, shape ``(num_coordinates,)``.
        qd: Generalized velocity, shape ``(num_velocities,)``.

    Returns:
        Mass matrix of shape ``(num_velocities, num_velocities)``, convective
        force ``C @ qd`` and gravity force, each of shape ``(num_velocities,)``.
        Passive and applied forces are excluded.
    """
    nodes, initial, _ = _prepare(model, q, qd)
    return _assemble_prepared(model, nodes, initial)


def _assemble_prepared(model: GVS, nodes: _Nodes, initial):
    """Assemble dynamics terms from already prepared local motion.

    Args:
        model: GVS model supplying the coordinate layout.
        nodes: Local body operators, coordinate indices, and weighted spatial inertias.
        initial: Root body Jacobian, velocity, acceleration bias, and gravity.

    Returns:
        Mass matrix (nv, nv), convective force (nv,), and gravity force (nv,).
    """

    def recursive(nodes, initial):
        # Intermediate motion histories stay local to the forward sweep.
        """Mass matrix, convective effort, and gravity effort assembled by backward wrench
        accumulation.

        Args:
            nodes: Prepared local motion operators, global indices, and weighted
                inertias.
            initial: Root body Jacobian, velocity, acceleration bias, and gravity.

        Returns:
            Mass matrix, convective effort, and gravity effort assembled by backward
            wrench accumulation.
        """
        own = _motion(nodes, initial, inertia_actions=True)
        result = _backward(model, nodes, own, initial[0])
        return result[:, :-2], result[:, -2], result[:, -1]

    def project(nodes, initial, *, parallel=False):
        """Mass matrix, convective effort, and gravity effort assembled by body-Jacobian
        projection.

        Args:
            nodes: Prepared local motion operators, global indices, and weighted
                inertias.
            initial: Root body Jacobian, velocity, acceleration bias, and gravity.
            parallel: Whether to use a parallel prefix for motion propagation.

        Returns:
            Mass matrix, convective effort, and gravity effort assembled by
            body-Jacobian projection.
        """
        jacobians, velocities, biases, gravity = (
            _parallel_motion if parallel else _motion
        )(nodes, initial)
        if parallel:
            # Reuse completed histories in both inertia actions and projection.
            # Without this boundary XLA expands the prefix into a large fusion.
            jacobians, velocities, biases, gravity = lax.optimization_barrier(
                (jacobians, velocities, biases, gravity)
            )
        own = jax.vmap(_body_inertia_actions)(
            nodes.inertias, jacobians, velocities, biases, gravity
        )
        dofs = model.num_velocities
        rows = jacobians.shape[0] * jacobians.shape[1]
        result = jacobians.reshape(rows, dofs).T @ own.reshape(rows, dofs + 2)
        return result[:, :-2], result[:, -2], result[:, -1]

    assembly = model.backend_params.jax_inertia_assembly
    if assembly == "recursive":
        return recursive(nodes, initial)
    if assembly == "projection":
        return lax.platform_dependent(
            nodes,
            initial,
            cuda=lambda nodes, initial: project(nodes, initial, parallel=True),
            default=project,
        )

    # Projection has quadratic per-node cost. CUDA benefits through the measured
    # 96-coordinate layouts; CPU general fields use it through 48 coordinates.
    # Larger models and CPU fixed-basis models retain recursive assembly.
    return lax.platform_dependent(
        nodes,
        initial,
        cuda=(
            recursive
            if model.num_velocities > 96
            else lambda nodes, initial: project(nodes, initial, parallel=True)
        ),
        default=(
            recursive
            if model._uses_fixed_strain_basis or model.num_velocities > 48
            else project
        ),
    )


@eqx.filter_jit
def inverse_dynamics(model: GVS, q: Array, qd: Array, qdd: Array) -> Array:
    """Compute inertial and gravitational effort without assembling a mass matrix.

    Args:
        model: GVS model with its current physical parameters.
        q: Configuration, shape ``(num_coordinates,)``.
        qd: Generalized velocity, shape ``(num_velocities,)``.
        qdd: Generalized acceleration, shape ``(num_velocities,)``.

    Returns:
        ``M @ qdd + C @ qd + G``, shape ``(num_velocities,)``.
        Elasticity, damping and applied forces are excluded.
    """
    nodes, initial, _ = _prepare(model, q, qd)
    _, velocity, bias, gravity = _motion(nodes, initial, qdd, mass=False)
    momentum = spatial_mass_action(nodes.inertias, velocity)
    wrench = spatial_mass_action(nodes.inertias, bias - gravity) + jax.vmap(
        se3.coadjoint_action
    )(velocity, momentum)
    return _backward(model, nodes, wrench[..., None], initial[0])[:, 0]


@eqx.filter_jit
def coriolis_matrix(model: GVS, q: Array, qd: Array) -> Array:
    """Assemble the model's explicit Coriolis matrix by wrench projection.

    Fixed-base models use the directional derivative of the body Jacobians.
    Floating-base models use half the velocity derivative of the quadratic
    convective force, matching the public matrix convention.

    Args:
        model: GVS model with its current physical parameters.
        q: Configuration, shape ``(num_coordinates,)``.
        qd: Generalized velocity, shape ``(num_velocities,)``.

    Returns:
        Coriolis matrix of shape ``(num_velocities, num_velocities)`` whose
        product with ``qd`` equals the convective force.
    """
    if model.floating_base:
        return 0.5 * jax.jacfwd(lambda vi: assemble_dynamics_terms(model, q, vi)[1])(qd)
    nodes, initial, _ = _prepare(model, q, qd)
    jacobians, velocity, _, _ = _motion(nodes, initial)

    def body_jacobians(qi):
        """Evaluate body Jacobians for the configuration directional derivative.

        Args:
            qi: Configuration, shape ``(num_coordinates,)``.

        Returns:
            Body Jacobians, shape ``(nodes, 6, num_velocities)``.
        """
        ni, ii, _ = _prepare(model, qi, qd)
        return _motion(ni, ii)[0]

    derivative = jax.jvp(body_jacobians, (q,), (qd,))[1]
    momentum = spatial_mass_action(nodes.inertias, jacobians)
    coadjoint_columns = jax.vmap(se3.coadjoint_action, in_axes=(None, 1), out_axes=1)
    own = spatial_mass_action(nodes.inertias, derivative) + jax.vmap(coadjoint_columns)(
        velocity, momentum
    )
    return _backward(model, nodes, own, initial[0])


def inertia_action(model: GVS, nodes: _Nodes, base_j: Array, acceleration: Array):
    """Apply physical inertia through spatial sweeps without assembling a mass matrix.

    Args:
        model: GVS model supplying the coordinate layout and base type.
        nodes: Local body operators and weighted spatial inertias in chain order.
        base_j: Root body velocity map, shape (6, num_velocities).
        acceleration: Generalized acceleration, shape (num_velocities,).

    Returns:
        Generalized inertial force, shape (num_velocities,); padded coordinates
        contribute zero.
    """

    def step(parent, inputs):
        """Propagate one node acceleration from its parent.

        Args:
            parent: Parent spatial acceleration, shape (6,).
            inputs: Node inverse adjoint, motion subspace, and coordinate indices.

        Returns:
            Node spatial acceleration as both the next carry and scan output.
        """
        inverse_adjoint, subspace, indices = inputs
        local = jnp.take(acceleration, indices, mode="fill", fill_value=0)
        value = inverse_adjoint @ parent + subspace @ local
        return value, value

    _, body_acceleration = lax.scan(
        step,
        base_j @ acceleration,
        (nodes.inverse_adjoints, nodes.subspaces, nodes.indices),
    )
    wrench = spatial_mass_action(nodes.inertias, body_acceleration)
    return _backward(model, nodes, wrench[..., None], base_j)[:, 0]


def inertial_bias(model, nodes, initial):
    """Accumulate convective and gravity forces without mass-matrix columns.

    Args:
        model: GVS model supplying the coordinate projection.
        nodes: Local body operators and weighted spatial inertias.
        initial: Root body Jacobian, velocity, acceleration bias, and gravity.

    Returns:
        Combined convective and gravity force, shape (num_velocities,).
    """
    _, velocity, bias, gravity = _motion(nodes, initial, mass=False)
    momentum = spatial_mass_action(nodes.inertias, velocity)
    wrench = spatial_mass_action(nodes.inertias, bias - gravity) + jax.vmap(
        se3.coadjoint_action
    )(velocity, momentum)
    return _backward(model, nodes, wrench[..., None], initial[0])[:, 0]


def prepare_articulated_solver(model, nodes, initial):
    """Prepare an implicit spatial inertia solve with reusable local factors.

    Args:
        model: GVS model supplying segment layout and base type.
        nodes: Local body operators and weighted spatial inertias.
        initial: Root body Jacobian, velocity, acceleration bias, and gravity.

    Returns:
        Callable accepting force vectors or columns and returning generalized
        accelerations; AD differentiates the spatial inertia equation.
    """

    factored = _articulated.factor(model, nodes, initial[0])

    def solve(rhs):
        """Solve one or several forces and differentiate the spatial equation implicitly.

        Args:
            rhs: Generalized force vector (nv,) or force columns (nv, columns).

        Returns:
            Generalized accelerations with the same shape as rhs.
        """
        if rhs.ndim == 2:
            return jax.vmap(solve, in_axes=1, out_axes=1)(rhs)
        return lax.custom_linear_solve(
            lambda value: inertia_action(model, nodes, initial[0], value),
            rhs,
            solve=lambda _, value: factored(value),
            symmetric=True,
        )

    return solve


def forward_dynamics(model, t, y, args):
    """Evaluate serial GVS forward dynamics with spatial block elimination.

    Args:
        model: GVS model and its physical parameters.
        t: Integration time, accepted for the autonomous dynamics interface.
        y: Packed configuration, velocity, and auxiliary state.
        args: Optional (control,) or (control, external_force) tuple.

    Returns:
        Packed configuration rate, generalized acceleration, and zero auxiliary rates,
        with the same shape as y.
    """
    del t
    q, qd, auxiliary = model.split_state(y)
    u, external = model._actuation_inputs(args, y.dtype)
    nodes, initial, _ = _prepare(model, q, qd)
    solve = prepare_articulated_solver(model, nodes, initial)
    acceleration = solve(
        model._applied_force(q, qd, u, external) - inertial_bias(model, nodes, initial)
    )
    return model.pack_state(
        model.configuration_derivative(q, qd), acceleration, jnp.zeros_like(auxiliary)
    )


def prepare_inertia_solver(model: GVS, q: Array):
    """Prepare reusable spatial inertia solves.

    Args:
        model: GVS model supplying local motion and physical inertias.
        q: Configuration, shape (num_coordinates,).

    Returns:
        Callable solving force vectors or columns on the executing device.
    """
    nodes, initial, _ = _prepare(
        model, q, jnp.zeros(model.num_velocities, dtype=q.dtype)
    )
    return prepare_articulated_solver(model, nodes, initial)


def validate_strain_backend(model, backend):
    """Evaluate validate strain backend.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        backend: Execution backend selection: ``"auto"``, ``"jax"``, or ``"warp"``.

    Returns:
        None. Raises an exception when the requested backend cannot execute the strain
        layout.
    """
    requested = model.backend if backend is None else backend
    if requested == "warp":
        raise NotImplementedError(
            "No native Warp adapter is available for this strain parameterization."
        )
    if requested not in ("auto", "jax"):
        raise ValueError("backend must be 'auto', 'jax', or 'warp'.")


def gravitational_energy(model, q):
    """Scalar gravitational potential energy of distributed and attached inertias.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.

    Returns:
        Scalar gravitational potential energy of distributed and attached inertias.
    """
    _, poses, _ = model._integration_pose_jacobians(
        q, include_tip=model._has_custom_inertia
    )
    if model._has_custom_inertia:
        matrices = model.weighted_inertias.reshape(
            (*model.weighted_inertias.shape[:2], 6, 6)
        )
        mass, first = mass_first_moment(matrices)
        positions = mass[..., None] * poses[..., :3, 3] + jnp.einsum(
            "...ij,...j->...i", poses[..., :3, :3], first
        )
    else:
        positions = model.weighted_inertias[..., 3, None] * poses[..., :3, 3]
    return -jnp.sum(positions @ model.g[3:])
