"""General JAX kinematics with active, segment-local strain coordinates.

The existing linear traversal remains in core.py. This traversal handles mixed
and nonlinear parameterizations, using the same joint, quadrature, Magnus, and
SE(3) conventions. All loops have static bounds and support reverse-mode AD.
"""

import jax
import jax.numpy as jnp

from soromox.utils.lie_algebra import se3

from . import _magnus, _sampling


def _promote_coordinates(model, q, *values):
    """Keep scan/conditional carries in the combined model and query precision."""
    dtype = jnp.result_type(
        q, model.g0, model.integration_points, *jax.tree.leaves(model.params), *values
    )
    return jnp.asarray(q, dtype=dtype)


def validate_query(model, q, s, backend=None, *, batched=False):
    requested = model.backend if backend is None else backend
    if requested == "warp":
        raise NotImplementedError(
            "No native Warp adapter is available for this strain parameterization."
        )
    if requested not in ("jax", "auto"):
        raise ValueError("backend must be 'jax', 'auto', or 'warp'.")
    q, s = jnp.asarray(q), jnp.asarray(s)
    if q.shape != (model.num_coordinates,):
        raise ValueError(f"q must have shape ({model.num_coordinates},).")
    if s.ndim != int(batched):
        raise ValueError(
            "s must be a vector of abscissae." if batched else "s must be scalar."
        )
    return q, s


def segment_coordinates(model, q):
    """Yield active joint/link slices in public order; never evaluate padding."""
    _, internal = model.split_configuration(q)
    offset = 0
    for segment in model.params.segments:
        nj = segment.joint.stiffness.shape[0]
        nl = segment.strain_parameterization.num_coordinates
        yield (
            internal[offset : offset + nj],
            internal[offset + nj : offset + nj + nl],
            offset,
        )
        offset += nj + nl


def sample(model, index, s_normalized, q_link, *, linearize=False):
    segment = model.params.segments[index]
    scale = 1 / segment.link.length if model.scale_rotational_basis_by_length else 1.0
    fn = _sampling.linearize_strain if linearize else _sampling.evaluate_strain
    return fn(
        segment.strain_parameterization,
        segment.link.reference_strain,
        s_normalized,
        q_link,
        angular_scale=scale,
    )


def link_pose(model, index, q_link, x, *, linearize=False):
    """Integrate to normalized x, including a resampled final partial cell."""
    q_link = _promote_coordinates(model, q_link, x)
    count = model.structure.segments[index].num_gauss_points + 1
    nodes = model.integration_points[index, : count + 1]
    length = model.params.segments[index].link.length
    # Strict inequalities retain the selected one-sided derivative at endpoints.
    x = jnp.where(x < 0, 0.0, jnp.where(x > 1, 1.0, x))
    last = jnp.clip(jnp.searchsorted(nodes, x, side="left") - 1, 0, count - 1)
    widths = jnp.where(
        jnp.arange(count) < last,
        jnp.diff(nodes),
        jnp.where(jnp.arange(count) == last, x - nodes[:-1], 0.0),
    )

    def advance(carry, pair):
        start, width = pair
        a = sample(model, index, start + model.Z1 * width, q_link, linearize=linearize)
        b = sample(model, index, start + model.Z2 * width, q_link, linearize=linearize)
        if linearize:
            pose, jacobian = carry
            twist, gradient = _magnus.magnus_linearization(length * width, a, b)
        else:
            pose = carry
            twist = _magnus.magnus_value(length * width, a, b)
        step = se3.exp(twist, model.global_eps)
        if linearize:
            tangent = se3.left_jacobian(twist, eps=model.tangent_eps)
            result = (
                pose @ step,
                se3.adjoint_inverse(step) @ (jacobian + tangent @ gradient),
            )
        else:
            result = pose @ step
        return result, None

    initial = jnp.eye(4, dtype=q_link.dtype)
    if linearize:
        initial = initial, jnp.zeros((6, q_link.size), dtype=q_link.dtype)

    def serial(carry):
        return jax.lax.scan(advance, carry, (nodes[:-1], widths))[0]

    if linearize:
        return serial(initial)

    def batched(carry):
        # Each advance from the identity gives one independent relative pose.
        # Batch the expensive exponentials; only their product is sequential.
        steps = jax.vmap(lambda start, width: advance(carry, (start, width))[0])(
            nodes[:-1], widths
        )
        return jax.lax.scan(lambda pose, step: (pose @ step, None), carry, steps)[0]

    # Small serial cells are cheap on CPU. On accelerators, placing their
    # exponentials inside the scan incurs repeated device-kernel launches.
    return jax.lax.platform_dependent(initial, cpu=serial, default=batched)


def pose(model, q, s, *, linearize=False):
    """Absolute pose and optionally a body Jacobian in generalized velocities."""
    q = _promote_coordinates(model, q, s)
    target, _ = model.classify_segment(s)
    if model.floating_base:
        g = model.base_transform_from_configuration(q)
        if linearize:
            base = model._floating_base_body_kinematics(
                q, jnp.zeros(model.num_velocities, dtype=q.dtype)
            )[0]
            jacobian = jnp.pad(base, ((0, 0), (0, model.num_internal_dofs)))
    else:
        g = model.g0
        if linearize:
            jacobian = jnp.zeros((6, model.num_velocities), dtype=q.dtype)
    carry = (g, jacobian) if linearize else g
    base_width = model.num_base_velocities if model.floating_base else 0
    for i, (q_joint, q_link, offset) in enumerate(segment_coordinates(model, q)):

        def advance(carry, i=i, q_joint=q_joint, q_link=q_link, offset=offset):
            joint_basis = model.B_joint[i, :, : q_joint.size]
            joint_twist = joint_basis @ q_joint + model.xi_ref_joint[i]
            joint = se3.exp(joint_twist, model.global_eps)
            x = jnp.where(
                i < target,
                1.0,
                (s - model.segment_end_positions[i]) / model.segment_lengths[i],
            )
            if not linearize:
                return carry @ joint @ link_pose(model, i, q_link, x)
            g, jacobian = carry
            joint_gradient = (
                jnp.zeros_like(jacobian)
                .at[:, base_width + offset : base_width + offset + q_joint.size]
                .set(joint_basis)
            )
            jacobian = se3.adjoint_inverse(joint) @ (
                jacobian
                + se3.left_jacobian(joint_twist, eps=model.tangent_eps) @ joint_gradient
            )
            link, local = link_pose(model, i, q_link, x, linearize=True)
            jacobian = se3.adjoint_inverse(link) @ jacobian
            start = base_width + offset + q_joint.size
            jacobian = jacobian.at[:, start : start + q_link.size].add(local)
            return g @ joint @ link, jacobian

        carry = jax.lax.cond(i <= target, advance, lambda c: c, carry)
    return carry


def inertial(model, q, s):
    g, body = pose(model, q, s, linearize=True)
    return g, model._body_jacobian_to_inertial(g, body)


def jacobian_rate(model, q, qd, s, *, body=False):
    qdot = model.configuration_derivative(q, qd)
    fn = (
        (lambda q: pose(model, q, s, linearize=True)[1])
        if body
        else (lambda q: inertial(model, q, s)[1])
    )
    return jax.jvp(fn, (q,), (qdot,))


def strain_query(model, q, s, *, segment_index=None, linearize=False):
    """Sample at global reference abscissa; optional explicit side at a joint."""
    target, _ = model.classify_segment(s)
    if segment_index is not None:
        target = segment_index
    branches = []
    for i, (_, q_link, offset) in enumerate(segment_coordinates(model, q)):

        def evaluate(_, i=i, q_link=q_link, offset=offset):
            x = (s - model.segment_end_positions[i]) / model.segment_lengths[i]
            result = sample(model, i, x, q_link, linearize=linearize)
            if not linearize:
                return result
            start = (
                (model.num_base_coordinates if model.floating_base else 0)
                + offset
                + model.params.segments[i].joint.stiffness.shape[0]
            )
            jacobian = (
                jnp.zeros((6, model.num_coordinates), dtype=result.jacobian.dtype)
                .at[:, start : start + q_link.size]
                .set(result.jacobian)
            )
            return result.strain, jacobian

        branches.append(evaluate)
    return jax.lax.switch(target, tuple(branches), None)


def relative_segments(model, q):
    q = _promote_coordinates(model, q)
    links, jacobians, joints = [], [], []
    base_width = model.num_base_coordinates if model.floating_base else 0
    for i, (q_joint, q_link, offset) in enumerate(segment_coordinates(model, q)):
        g, local = link_pose(
            model, i, q_link, jnp.array(1.0, dtype=q.dtype), linearize=True
        )
        start = base_width + offset + q_joint.size
        links.append(g)
        jacobians.append(
            jnp.zeros((6, model.num_coordinates), dtype=q.dtype)
            .at[:, start : start + q_link.size]
            .set(local)
        )
        joints.append(
            se3.exp(
                model.B_joint[i, :, : q_joint.size] @ q_joint + model.xi_ref_joint[i],
                model.global_eps,
            )
        )
    return jnp.stack(links), jnp.stack(jacobians), jnp.stack(joints)


def quadrature(model, q, *, include_tip=False):
    """Body kinematics on the prepared quadrature grid, including padded nodes.

    Padded nodes have zero integration weight. With ``include_tip``, the last
    slot holds the link tip and a unit weight, matching the inertia convention.
    Jacobians map all generalized velocities, including a floating base.
    """
    stop = None if include_tip else -1
    points = (
        model.segment_end_positions[:-1, None]
        + model.segment_lengths[:, None] * model.integration_points[:, 1:stop]
    )
    weights = model._inner_quadrature_weights()
    if include_tip:
        weights = jnp.concatenate((weights, jnp.ones_like(weights[:, :1])), axis=1)
    g, jacobian = jax.vmap(jax.vmap(lambda s: pose(model, q, s, linearize=True)))(
        points
    )
    return weights, g, jacobian
