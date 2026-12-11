"""GVS state recurrences composed with shared dynamics differentiation."""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp

from soromox.execution.inertia_solvers import dispatch_inertia_solver
from soromox.systems import _dynamics, _inertia_derivatives
from soromox.systems.gvs import _dynamics as spatial
from soromox.utils._linear_action import linear_action
from soromox.utils.integration import gauss_quadrature
from soromox.utils.lie_algebra import se3, so3
from soromox.utils.motion_subspace import (
    motion_subspace_with_derivatives,
    motion_subspace_wrench_jacobian,
)
from soromox.utils.numerics import safe_divide, safe_norm, safe_normalize

from . import _kinematics, _magnus, _sampling
from .strain_parameterization._layout import coordinate_order


def terms_jvp(
    primals: _dynamics.TermsPrimals, tangents: _dynamics.TermsTangents
) -> tuple[_dynamics.Terms, _dynamics.Terms]:
    """Return dynamics terms and their directional derivatives.

    Args:
        primals: GVS model, configuration, and generalized velocity.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Dynamics terms and their directional derivatives.
    """
    robot = primals[0]
    action = (
        robot._dynamics_terms_with_state_pushforward
        if robot._supports_analytical_inertia()
        else None
    )
    return _dynamics.terms_jvp(primals, tangents, state_action=action)


def _prepared_state_action(residuals, dq, dqd):
    """Apply one inertial state direction using prepared local motion.

    Args:
        residuals: Model, state, solved acceleration, prepared primal node operators,
            indices, inertias, and local directional callable.
        dq: Configuration direction, shape (num_coordinates,).
        dqd: Velocity direction, shape (num_velocities,).

    Returns:
        Inertial-effort direction, shape (num_velocities,).
    """
    model, q, qd, acceleration, primal, indices, inertias, local_action = residuals
    directions = local_action(dq, dqd)[0][1::2]
    local = tuple(
        value for pair in zip(primal, directions, strict=True) for value in pair
    )
    return _inertia_derivatives.dynamics_pushforward(
        model, q, qd, dq, dqd, acceleration, prepared=(local, indices, inertias)
    )[1][:, 0]


def _prepared_state_pullback(residuals, cotangent):
    """Evaluate the analytical reverse recurrence for one effort cotangent.

    Args:
        residuals: Model, state, solved acceleration, prepared primal node operators,
            indices, inertias, and local directional callable.
        cotangent: Generalized inertial-effort cotangent, shape (num_velocities,).

    Returns:
        Configuration and velocity cotangents in the scalar linear-action layout.
    """
    return _inertia_derivatives._scalar_inertial_state_pullback(
        residuals[:4], cotangent
    )


def _prepared_state_columns(residuals, dq, dqd):
    """Assemble shared blocks for multiple inertial state directions.

    Args:
        residuals: Model, state, solved acceleration, prepared primal node operators,
            indices, inertias, and local directional callable.
        dq: Configuration directions, shape (num_coordinates, columns).
        dqd: Velocity directions, shape (num_velocities, columns).

    Returns:
        Inertial-effort direction columns, shape (num_velocities, columns).
    """
    model, q, qd, acceleration, *_ = residuals
    return _inertia_derivatives._column_inertial_action(
        (model, q, qd, acceleration), dq, dqd
    )


def _prepare_forward_motion(model, q, qd, dq, dqd):
    """Prepare local motion once for primal forces and analytical directions.

    Args:
        model: GVS model and its physical parameters.
        q: Configuration, shape (num_coordinates,).
        qd: Generalized velocity, shape (num_velocities,).
        dq: Configuration direction with the same shape as q.
        dqd: Velocity direction with the same shape as qd.

    Returns:
        Node operators, initial root motion, and a callable mapping acceleration to the
        inertial-effort state direction.
    """
    # The analytical node rule is already linear in its direction arguments.
    # Linearizing only those arguments separates its reusable primal operands
    # from the directional work, without differentiating the state kinematics.
    prepared, local_action = jax.linearize(
        lambda dq, dqd: model._recursive_state_pushforward_nodes(q, qd, dq, dqd),
        jnp.zeros_like(q),
        jnp.zeros_like(qd),
    )
    local, indices, inertias = prepared
    motion, base, _ = _inertia_derivatives.root_state(
        model, q, qd, jnp.zeros_like(qd), dq[:, None], dqd[:, None]
    )
    velocity, bias, gravity, *_ = motion
    base_j = jnp.zeros((6, model.num_velocities), dtype=q.dtype)
    if model.floating_base:
        base_j = base_j.at[:, :6].set(base)
    nodes = spatial._Nodes(local[0], local[2], local[4], local[6], indices, inertias)
    initial = (base_j, velocity, bias, gravity)

    def action(acceleration):
        # Keep the complete directional calculation inside the dispatch boundary:
        # a batched transpose can then select column assembly without propagating
        # zero cotangents through an unused scalar preparation graph.
        """Apply the prepared inertial state direction at a solved acceleration.

        Args:
            acceleration: Generalized acceleration held fixed in the state derivative,
                shape (nv,).

        Returns:
            Directional derivative of M(q) @ acceleration + c(q, qd) + g(q), shape
            (nv,).
        """
        return linear_action(
            _prepared_state_action,
            _prepared_state_columns,
            (model, q, qd, acceleration, local[::2], indices, inertias, local_action),
            (dq[:, None], dqd[:, None]),
            model.num_velocities,
            scalar_transpose=_prepared_state_pullback,
        )[:, 0]

    return nodes, initial, action


def _prepare_forward_state_action(model, q, qd, dq, dqd):
    """Compose dense dynamics terms with a prepared state-direction action.

    Args:
        model: GVS model and its physical parameters.
        q: Configuration, shape (num_coordinates,).
        qd: Generalized velocity, shape (num_velocities,).
        dq: Configuration direction with the same shape as q.
        dqd: Velocity direction with the same shape as qd.

    Returns:
        The tuple (mass, convective force, gravity force) and an acceleration-to-
        direction callable.
    """
    nodes, initial, action = _prepare_forward_motion(model, q, qd, dq, dqd)
    return spatial._assemble_prepared(model, nodes, initial), action


def _spatial_forward_jvp(primals, tangents, prepared=None):
    """Differentiate forward dynamics using spatial block elimination.

    Args:
        primals: Model, time, packed state, and optional actuation arguments.
        tangents: Corresponding directions, with None for inactive inputs.
        prepared: Optional nodes, root motion, and inertial-direction callable shared
            across platform branches.

    Returns:
        Packed state derivative and its direction, each with the same shape as the input
        state.
    """
    model, _, y, args = primals
    dmodel, _, dy, dargs = tangents
    if _dynamics.has_tangent(dmodel):
        return eqx.filter_jvp(spatial.forward_dynamics, primals, tangents)
    q, qd, auxiliary = model.split_state(y)
    dq, dqd, _ = (None, None, None) if dy is None else model.split_state(dy)
    if dy is None:
        nodes, initial, _ = spatial._prepare(model, q, qd)

        def action(acceleration):
            """Return the inactive inertial state contribution.

            Args:
                acceleration: Solved generalized acceleration used to select shape and
                    dtype.

            Returns:
                A zero inertial-effort direction with the same shape as acceleration.
            """
            return jnp.zeros_like(acceleration)
    else:
        nodes, initial, action = (
            _prepare_forward_motion(model, q, qd, dq, dqd)
            if prepared is None
            else prepared
        )
    u, external = model._actuation_inputs(args, y.dtype)
    du = None if dargs is None else dargs[0]
    dext = dargs[1] if dargs is not None and len(dargs) == 2 else None
    force, dforce = _dynamics.applied_force_jvp(
        (model, q, qd, u, external), (dmodel, dq, dqd, du, dext)
    )
    solve = spatial.prepare_articulated_solver(model, nodes, initial)
    acceleration = solve(force - spatial.inertial_bias(model, nodes, initial))
    da = solve(dforce - action(acceleration))
    qdot, dqdot = eqx.filter_jvp(
        lambda m, q, v: m.configuration_derivative(q, v),
        (model, q, qd),
        (dmodel, dq, dqd),
    )
    return (
        model.pack_state(qdot, acceleration, jnp.zeros_like(auxiliary)),
        model.pack_state(
            _dynamics.instantiate(dqdot, qdot), da, jnp.zeros_like(auxiliary)
        ),
    )


def forward_dynamics_jvp(
    primals: _dynamics.ForwardPrimals, tangents: _dynamics.ForwardTangents
) -> tuple[jax.Array, jax.Array]:
    """Compose inertial state directions with force and input directions.

    Args:
        primals: GVS model, time, packed state, and optional actuation inputs.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Packed state derivative and its direction, sharing an inertia solve.
    """
    if primals[0]._supports_analytical_inertia():
        prepared = None
        if tangents[2] is not None and not _dynamics.has_tangent(tangents[0]):
            q, qd, _ = primals[0].split_state(primals[2])
            dq, dqd, _ = primals[0].split_state(tangents[2])
            prepared = _prepare_forward_motion(primals[0], q, qd, dq, dqd)
        return dispatch_inertia_solver(
            primals[0],
            spatial=lambda: _spatial_forward_jvp(primals, tangents, prepared),
            dense=lambda: _dense_forward_jvp(primals, tangents, prepared),
            backend="jax",
        )
    return _dense_forward_jvp(primals, tangents)


def _dense_forward_jvp(primals, tangents, prepared=None):
    """Compose the dense dynamics derivative rule for accelerator execution.

    Args:
        primals: Model, time, packed state, and optional actuation arguments.
        tangents: Corresponding directions, with None for inactive inputs.
        prepared: Optional nodes, root motion, and inertial-direction callable shared
            across platform branches.

    Returns:
        Packed state derivative and its direction, each with the same shape as the input
        state.
    """

    def prepare(q, qd, dq, dqd):
        """Reuse or prepare the dense terms and state action.

        Args:
            q: Configuration, shape (num_coordinates,).
            qd: Generalized velocity, shape (num_velocities,).
            dq: Configuration direction with the same shape as q.
            dqd: Velocity direction with the same shape as qd.

        Returns:
            Dense mass, convective and gravity terms, paired with the acceleration-to-
            direction callable.
        """
        if prepared is None:
            return _prepare_forward_state_action(primals[0], q, qd, dq, dqd)
        nodes, initial, action = prepared
        return spatial._assemble_prepared(primals[0], nodes, initial), action

    return _dynamics.forward_dynamics_jvp(
        primals,
        tangents,
        terms_action=terms_jvp,
        prepare_state_action=(
            prepare if primals[0]._supports_analytical_inertia() else None
        ),
        inertial_state_action=partial(
            _dynamics.inertial_state_action,
            primals[0]._inertial_force_state_pushforward,
        ),
    )


def inverse_dynamics_jvp(
    primals: _dynamics.InversePrimals, tangents: _dynamics.InverseTangents
) -> tuple[jax.Array, jax.Array]:
    """Compose inertial state directions with passive-force directions.

    Args:
        primals: GVS model, configuration, velocity, and acceleration.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Required generalized effort and its direction.
    """
    return _dynamics.inverse_dynamics_jvp(
        primals,
        tangents,
        inertial_effort_action=partial(
            _inertia_derivatives.inertial_force_pushforward, primals[0]
        ),
    )


def local_twists(model, q, qd, dq, dqd):
    """Yield active local twist actions, in each node's execution coordinate order.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        qd: Generalized velocities corresponding to the configuration.
        dq: Configuration direction with the same shape as ``q``.
        dqd: Velocity direction with the same shape as ``qd``.

    Returns:
        Iterator of local integrated-twist values and directional derivatives in chain
        order.
    """
    _, velocity = model.split_velocity(qd)
    _, dvelocity = model.split_velocity(dqd)
    _, direction = model.split_configuration(dq)
    for i, (q_joint, q_link, offset) in enumerate(
        _kinematics.segment_coordinates(model, q)
    ):
        nj, nl = q_joint.size, q_link.size
        if nj:
            basis = model.B_joint[i, :, :nj]
            zero = jnp.zeros_like(basis)
            yield (
                (basis @ q_joint + model.xi_ref_joint[i], basis, zero),
                (basis @ direction[offset : offset + nj], zero, zero),
                velocity[offset : offset + nj],
                dvelocity[offset : offset + nj],
            )
        start_coordinate = offset + nj
        qd_link = velocity[start_coordinate : start_coordinate + nl]
        dq_link = direction[start_coordinate : start_coordinate + nl]
        dqd_link = dvelocity[start_coordinate : start_coordinate + nl]
        segment = model.params.segments[i]
        field, link = segment.strain_parameterization, segment.link
        scale = 1 / link.length if model.scale_rotational_basis_by_length else 1.0
        inverse = jnp.argsort(jnp.asarray(coordinate_order(field), dtype=jnp.int32))
        count = model.structure.segments[i].num_gauss_points + 1
        if not model._has_custom_inertia and i == model.num_segments - 1:
            count -= 1
        for k in range(count):
            start = model.integration_points[i, k]
            width = model.integration_points[i, k + 1] - start

            def sample(
                z,
                field=field,
                link=link,
                start=start,
                width=width,
                q_link=q_link,
                qd_link=qd_link,
                dq_link=dq_link,
                dqd_link=dqd_link,
                scale=scale,
            ):
                """Sample local strain motion and its direction at one Magnus node.

                Args:
                    z: Normalized quadrature fraction within the current integration cell.
                    field: Strain parameterization with static coordinate layout and
                        numeric leaves.
                    link: Physical link parameters including reference strain, section,
                        and material.
                    start: Normalized start abscissa of the current integration cell.
                    width: Normalized cell width along the reference link.
                    q_link: Active link coordinates in public parameterization order,
                        shape ``(n,)``.
                    qd_link: Link coordinate rates, shape ``(n,)``.
                    dq_link: Direction in the active link coordinates, shape ``(n,)``.
                    dqd_link: Direction in the link coordinate rates, shape ``(n,)``.
                    scale: Angular strain scale for this link.

                Returns:
                    Strain-motion values and directions at one Magnus node.
                """
                return _sampling.strain_motion_jvp(
                    field,
                    link.reference_strain,
                    start + z * width,
                    q_link,
                    qd_link,
                    None,
                    jnp.zeros_like(link.reference_strain),
                    jnp.zeros_like(start),
                    dq_link,
                    dqd_link,
                    angular_scale=scale,
                )

            first, dfirst = sample(model.Z1)
            second, dsecond = sample(model.Z2)
            values, directions = _magnus.magnus_operators_jvp(
                link.length * width,
                first,
                second,
                dfirst,
                dsecond,
                qd_link,
                dqd_link,
            )

            def reorder(parts, inverse=inverse):
                """Sample values with Jacobian and Jacobian-rate columns permuted to
                execution order.

                Args:
                    parts: Per-point or per-component intermediate results to combine.
                    inverse: Permutation from public link columns to execution columns.

                Returns:
                    Sample values with Jacobian and Jacobian-rate columns permuted to
                    execution order.
                """
                return parts[0], parts[1][:, inverse], parts[2][:, inverse]

            yield (
                reorder(values),
                reorder(directions),
                qd_link[inverse],
                dqd_link[inverse],
            )


def pushforward_nodes(model, q, qd, dq, dqd):
    """Prepare body motion and directions without a constant-Hessian assumption.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        qd: Generalized velocities corresponding to the configuration.
        dq: Configuration direction with the same shape as ``q``.
        dqd: Velocity direction with the same shape as ``qd``.

    Returns:
        Local operator values and directions, global coordinate indices, and weighted
        inertias.
    """
    nodes = []
    for values, directions, velocity, dvelocity in local_twists(model, q, qd, dq, dqd):
        local = _inertia_derivatives.local_operators_pushforward(
            model, *values, *directions, velocity, dvelocity
        )
        padding = model.max_dof - velocity.size
        nodes.append(
            tuple(
                jnp.pad(value, ((0, 0), (0, padding))) if i in (2, 3) else value
                for i, value in enumerate(local)
            )
        )
    local = jax.tree.map(lambda *xs: jnp.stack(xs), *nodes)
    *_, indices, inertias = spatial._node_layout(model, q.dtype)
    return local, indices, inertias


def derivative_nodes(model, q, qd, qdd):
    """Prepare shared column blocks, contracting third derivatives before assembly.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        qd: Generalized velocities corresponding to the configuration.
        qdd: Generalized accelerations, held fixed when differentiating configuration.

    Returns:
        Stacked analytical node derivative operators, global indices, and weighted
        inertias.
    """
    zero_q, zero_v = jnp.zeros_like(q), jnp.zeros_like(qd)
    values = list(local_twists(model, q, qd, zero_q, zero_v))
    # Symmetry gives D²G[qd,qd] = D_q(DG[qd] @ qd). Only a 6-by-n
    # contraction is required, never a tensor of third coordinate derivatives.
    q_velocity = jnp.pad(
        qd[model.num_base_velocities :], (model.num_base_coordinates, 0)
    )
    q_acceleration = jnp.pad(
        qdd[model.num_base_velocities :], (model.num_base_coordinates, 0)
    )
    curvature = list(local_twists(model, q, qd, q_velocity, zero_v))
    acceleration = list(local_twists(model, q, qd, q_acceleration, zero_v))
    *_, indices, inertias = spatial._node_layout(model, q.dtype)
    local_a = jnp.pad(qdd, (0, 1))[indices]
    nodes = []
    for index, ((primal, _, velocity, _), curved, accelerated) in enumerate(
        zip(values, curvature, acceleration, strict=True)
    ):
        omega, basis, rate = primal
        n = velocity.size
        a = local_a[index, :n]
        g, subspace, subspace_rate, velocity_q, acceleration_q = (
            motion_subspace_with_derivatives(
                omega,
                basis,
                velocity,
                a,
                basis_dot=rate,
                basis_acceleration=accelerated[1][1],
                basis_curvature=curved[1][2],
                eps=model.global_eps,
                tangent_eps=model.tangent_eps,
            )
        )

        def pad(matrix, n=n):
            """Local matrix with zero columns added to the model padding width.

            Args:
                matrix: Local derivative matrix before scattering or padding.
                n: Number of active columns before padding.

            Returns:
                Local matrix with zero columns added to the model padding width.
            """
            return jnp.pad(matrix, ((0, 0), (0, model.max_dof - n)))

        # Quadratic-factor slots are unused: the model supplies general wrench
        # projection actions below, retaining the shared recurrence layout.
        zero = jnp.zeros((6, model.max_dof), dtype=q.dtype)
        nodes.append(
            (
                se3.adjoint_inverse(g),
                pad(subspace),
                pad(subspace_rate),
                pad(velocity_q),
                pad(acceleration_q),
                omega,
                pad(basis),
                zero,
                zero,
                jnp.zeros((), dtype=q.dtype),
                subspace @ velocity,
                subspace @ a + subspace_rate @ velocity,
            )
        )
    return jax.tree.map(lambda *xs: jnp.stack(xs), *nodes), indices, inertias


def projection_directions(model, q, qd, totals, dq):
    """Differentiate local S.T @ wrench, including each changing strain Jacobian.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        qd: Generalized velocities corresponding to the configuration.
        totals: Accumulated spatial wrenches projected by the local motion subspaces.
        dq: Configuration direction with the same shape as ``q``.

    Returns:
        Directional changes of projected node wrenches, with directions on the final
        axis.
    """

    def column(direction):
        """Project one configuration direction through every node wrench.

        Args:
            direction: One configuration direction in public coordinate order.

        Returns:
            Projected-wrench changes at all nodes for one configuration direction.
        """
        results = []
        for i, (values, directions, velocity, _) in enumerate(
            local_twists(model, q, qd, direction, jnp.zeros_like(qd))
        ):
            omega, basis, _ = values
            domega, dbasis, _ = directions
            result = motion_subspace_wrench_jacobian(
                omega,
                basis,
                totals[i],
                twist_directions=domega[:, None],
                basis_wrench_directions=(
                    dbasis.T
                    @ (se3.left_jacobian(omega, eps=model.tangent_eps).T @ totals[i])
                )[:, None],
                eps=model.tangent_eps,
            )[:, 0]
            results.append(jnp.pad(result, (0, model.max_dof - velocity.size)))
        return jnp.stack(results)

    return jax.vmap(column, in_axes=1, out_axes=2)(dq)


def path_length_derivatives(model, q, routing):
    """Fixed material-frame path derivatives with changing strain Jacobians.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        routing: Threadlike paths and their active segment ranges.

    Returns:
        Path lengths, coordinate gradients, and Hessians in public coordinate order.
    """
    lengths = jnp.zeros(routing.num_paths, dtype=q.dtype)
    gradients = jnp.zeros((routing.num_paths, q.size), dtype=q.dtype)
    hessians = jnp.zeros((routing.num_paths, q.size, q.size), dtype=q.dtype)
    for i, (q_joint, q_link, offset) in enumerate(
        _kinematics.segment_coordinates(model, q)
    ):
        segment = model.params.segments[i]
        field, link = segment.strain_parameterization, segment.link
        points, weights, _ = gauss_quadrature(
            model.structure.segments[i].num_gauss_points
        )
        scale = 1 / link.length if model.scale_rotational_basis_by_length else 1.0

        def station(s, field=field, link=link, q_link=q_link, scale=scale, i=i):
            """Evaluate routed path densities and derivatives at one quadrature station.

            Args:
                s: Backbone abscissa at which to evaluate the requested quantity.
                field: Strain parameterization with static coordinate layout and numeric
                    leaves.
                link: Physical link parameters including reference strain, section, and
                    material.
                q_link: Active link coordinates in public parameterization order, shape
                    ``(n,)``.
                scale: Angular strain scale for this link.
                i: Row or segment index selected by the surrounding operation.

            Returns:
                Routed path-length densities, gradients, and Hessians at one quadrature
                station.
            """
            position = model.segment_end_positions[i] + link.length * s
            value, _ = _sampling.strain_motion_jvp(
                field,
                link.reference_strain,
                s,
                q_link,
                jnp.zeros_like(q_link),
                None,
                jnp.zeros(6, dtype=q.dtype),
                jnp.zeros_like(s),
                jnp.zeros_like(q_link),
                jnp.zeros_like(q_link),
                angular_scale=scale,
            )
            strain, g, _ = value

            def path(params, first_segment, last_segment):
                """Evaluate one active routed path and its coordinate derivatives.

                Args:
                    params: Typed physical parameters with the existing coordinate and
                        segment layout.
                    first_segment: First segment crossed by the routed path.
                    last_segment: Last segment crossed by the routed path.

                Returns:
                    Active path-length density, its coordinate gradient, and Hessian.
                """
                offset = routing.offset(params, position)
                mapping = jnp.concatenate(
                    (-so3.skew(offset), jnp.eye(3, dtype=q.dtype)), axis=1
                )
                tangent = mapping @ strain + routing.derivative(params, position)
                norm = safe_norm(tangent)
                unit = safe_normalize(tangent, eps=model.global_eps)
                unit_q = (
                    safe_divide(
                        jnp.eye(3, dtype=q.dtype) - jnp.outer(unit, unit),
                        norm,
                        model.global_eps,
                    )
                    @ mapping
                    @ g
                )

                def column(dq):
                    """Form one curvature contribution to the path-length Hessian.

                    Args:
                        dq: Configuration direction with the same shape as ``q``.

                    Returns:
                        Strain-curvature contribution to one path-length Hessian column.
                    """
                    _, change = _sampling.strain_motion_jvp(
                        field,
                        link.reference_strain,
                        s,
                        q_link,
                        jnp.zeros_like(q_link),
                        None,
                        jnp.zeros(6, dtype=q.dtype),
                        jnp.zeros_like(s),
                        dq,
                        jnp.zeros_like(q_link),
                        angular_scale=scale,
                    )
                    return change.jacobian.T @ mapping.T @ unit

                hessian = g.T @ mapping.T @ unit_q + jax.vmap(
                    column, in_axes=1, out_axes=1
                )(jnp.eye(q_link.size, dtype=q.dtype))
                active = (first_segment <= i) & (i <= last_segment)
                return active * norm, active * (unit @ mapping @ g), active * hessian

            return jax.vmap(path)(
                routing.params,
                routing.params.start_segment_index_array,
                routing.params.end_segment_index_array,
            )

        local = jax.vmap(station)(points)
        length, gradient, hessian = (
            link.length * jnp.einsum("s,s...->...", weights, part) for part in local
        )
        start = model.num_base_coordinates + offset + q_joint.size
        end = start + q_link.size
        lengths = lengths + length
        gradients = gradients.at[:, start:end].add(gradient)
        hessians = hessians.at[:, start:end, start:end].add(hessian)
    return lengths, gradients, hessians
