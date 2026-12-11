"""JAX GVS pose integration with shared joint, quadrature, and SE(3) conventions.

Fixed-basis point queries reuse cached complete cells at segment tips. General
parameterizations use active, segment-local coordinates. All integration loops
have static bounds and support reverse-mode AD.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from soromox.utils.lie_algebra import se3

from . import _magnus, _sampling


def _fixed_basis_endpoint(model, segment_index, s):
    """Global physical abscissa of the selected segment tip.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        segment_index: Static zero-based segment index; omitted queries use the proximal
            boundary convention.
        s: Backbone abscissa at which to evaluate the requested quantity.

    Returns:
        Global physical abscissa of the selected segment tip.
    """
    endpoint = model.segment_end_positions[segment_index + 1]
    if segment_index == model.num_segments - 1:
        # sum and cumsum can differ by an ulp; recognize either public tip.
        endpoint = jnp.where(s == model.length, model.length, endpoint)
    return endpoint


def _fixed_basis_link_pose_value(
    model, segment_index, q_link, g_joint, s, s_local, cell_steps
):
    """Homogeneous query pose, reusing completed cell transforms at an exact tip.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        segment_index: Static zero-based segment index; omitted queries use the proximal
            boundary convention.
        q_link: Active link coordinates in public parameterization order, shape
            ``(n,)``.
        g_joint: Homogeneous transform at the proximal end of the link.
        s: Backbone abscissa at which to evaluate the requested quantity.
        s_local: Physical abscissa measured from the selected link base, in metres.
        cell_steps: Prepared full-cell transforms in backbone order.

    Returns:
        Homogeneous query pose, reusing completed cell transforms at an exact tip.
    """
    at_tip = s == _fixed_basis_endpoint(model, segment_index, s)
    return jax.lax.cond(
        at_tip,
        lambda: jax.lax.scan(lambda g, step: (g @ step, None), g_joint, cell_steps)[0],
        lambda: _fixed_basis_partial_link_pose(
            model, segment_index, q_link, g_joint, s, s_local, cell_steps
        ),
    )


def fixed_basis_link_pose(
    model, segment_index, q_link, g_joint, s, s_local, cell_steps
):
    """Select the measured fast path without adding a runtime dispatch cost.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        segment_index: Static zero-based segment index; omitted queries use the proximal
            boundary convention.
        q_link: Active link coordinates in public parameterization order, shape
            ``(n,)``.
        g_joint: Homogeneous transform at the proximal end of the link.
        s: Backbone abscissa at which to evaluate the requested quantity.
        s_local: Physical abscissa measured from the selected link base, in metres.
        cell_steps: Prepared full-cell transforms in backbone order.

    Returns:
        Homogeneous query pose with configuration and abscissa derivatives preserved.
    """
    # The extra tip branch slows some multi-segment CPU executables. Keep their
    # existing path; single-segment CPU and accelerator queries benefit from
    # composing complete cached cells. Both paths use the same discretization.
    if model.num_segments > 1 and jax.default_backend() == "cpu":
        return _fixed_basis_partial_link_pose(
            model, segment_index, q_link, g_joint, s, s_local, cell_steps
        )
    return _cached_fixed_basis_link_pose(
        model, segment_index, q_link, g_joint, s, s_local, cell_steps
    )


@eqx.filter_custom_jvp
def _cached_fixed_basis_link_pose(
    model, segment_index, q_link, g_joint, s, s_local, cell_steps
):
    """Compose cached complete cells at a tip, retaining moving-endpoint derivatives.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        segment_index: Static zero-based segment index; omitted queries use the proximal
            boundary convention.
        q_link: Active link coordinates in public parameterization order, shape
            ``(n,)``.
        g_joint: Homogeneous transform at the proximal end of the link.
        s: Backbone abscissa at which to evaluate the requested quantity.
        s_local: Physical abscissa measured from the selected link base, in metres.
        cell_steps: Prepared full-cell transforms in backbone order.

    Returns:
        Homogeneous query pose using the endpoint value cache where applicable.
    """
    return _fixed_basis_link_pose_value(
        model, segment_index, q_link, g_joint, s, s_local, cell_steps
    )


@_cached_fixed_basis_link_pose.def_jvp
def _fixed_basis_link_pose_jvp(primals, tangents):
    # Even a configuration-only direction must retain its dependence on the
    # moving endpoint, so subsequent mixed abscissa derivatives remain correct.
    # Reuse the reference primal too: computing a second, cached primal would
    # duplicate work when a preceding link's value feeds the next link's JVP.
    """Query pose and its direction evaluated through the differentiable partial-cell rule.

    Args:
        primals: Primal arguments in the decorated function signature order.
        tangents: Corresponding tangent arguments; ``None`` denotes an inactive input.

    Returns:
        Query pose and its direction evaluated through the differentiable partial-cell
        rule.
    """
    return eqx.filter_jvp(_fixed_basis_partial_link_pose, primals, tangents)


def _fixed_basis_partial_link_pose(
    model, segment_index, q_link, g_joint, s, s_local, cell_steps
):
    """Integrate a moving partial cell using the same Magnus discretization.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        segment_index: Static zero-based segment index; omitted queries use the proximal
            boundary convention.
        q_link: Active link coordinates in public parameterization order, shape
            ``(n,)``.
        g_joint: Homogeneous transform at the proximal end of the link.
        s: Backbone abscissa at which to evaluate the requested quantity.
        s_local: Physical abscissa measured from the selected link base, in metres.
        cell_steps: Prepared full-cell transforms in backbone order.

    Returns:
        Homogeneous query pose including the current partial-cell contribution.
    """
    Xs_i = model.integration_points[segment_index]
    length_i = model.segment_lengths[segment_index]
    cell_indices = jnp.arange(model.max_num_integration_points - 1)
    x = s_local / length_i
    endpoint = _fixed_basis_endpoint(model, segment_index, s)
    at_tip = s == endpoint
    last = model.structure.segments[segment_index].num_gauss_points
    j = jnp.clip(
        jnp.searchsorted(Xs_i, x) - 1,
        0,
        model.max_num_integration_points - 2,
    )
    j = jnp.where(at_tip, last, j)
    H = Xs_i[j + 1] - Xs_i[j]
    # Endpoint-relative arithmetic keeps an exact tip at width H,
    # even when subtracting cumulative lengths would round x past 1.
    width = jnp.where(j == last, H + (s - endpoint) / length_i, x - Xs_i[j])
    # Retain the interior one-sided derivative at either boundary.
    Hp = jnp.where(width < 0, 0.0, jnp.where(width > H, H, width))

    # compose complete cells up to j-1 without dynamic-length arange
    def full_cell_masked(carry: jax.Array, inputs) -> tuple[jax.Array, None]:
        """Advance a cell only if `idx < j`, keep state otherwise.

        Args:
            carry (jax.Array): Current transform, shape (4, 4).
            inputs: Cell index and relative transform.

        Returns:
            Tuple[jax.Array, None]: Next transform (or unchanged), and dummy output.
        """
        g_prev = carry
        idx, step = inputs
        g_next = g_prev @ step
        return jax.lax.select(idx < j, g_next, g_prev), None

    g_in, _ = jax.lax.scan(
        full_cell_masked,
        g_joint,
        (cell_indices, cell_steps),
    )

    # enter the (partial) cell j
    Xp = jnp.array([Xs_i[j] + model.Z1 * Hp, Xs_i[j] + model.Z2 * Hp])
    Bp = _sampling.fixed_basis_at_cell_tip(model, segment_index, Xp, at_tip)
    Bp_Z1 = Bp[0]
    Bp_Z2 = Bp[1]

    if model.scale_rotational_basis_by_length:
        Bp_Z1 = Bp_Z1.at[:3, :].divide(length_i)
        Bp_Z2 = Bp_Z2.at[:3, :].divide(length_i)

    xi_Z1_j = (Bp_Z1 @ q_link) + model.xi_ref_Z1[segment_index][j]
    xi_Z2_j = (Bp_Z2 @ q_link) + model.xi_ref_Z2[segment_index][j]

    # Magnus expansion
    ad_xi_Z1_j = se3.small_adjoint(xi_Z1_j)
    Magnus_p = (Hp / 2) * length_i * (xi_Z1_j + xi_Z2_j) + (
        jnp.sqrt(3) * (length_i**2) * Hp**2 / 12
    ) * (ad_xi_Z1_j @ xi_Z2_j)

    g_p = se3.exp(Magnus_p, model.global_eps)

    g_out = g_in @ g_p
    return g_out


def _promote_coordinates(model, q, *values):
    """Keep scan/conditional carries in the combined model and query precision.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        values: Additional query operands whose dtypes participate in promotion.

    Returns:
        Configuration array promoted to a floating dtype compatible with the model.
    """
    dtype = jnp.result_type(
        q, model.g0, model.integration_points, *jax.tree.leaves(model.params), *values
    )
    return jnp.asarray(q, dtype=dtype)


def validate_query(model, q, s, backend=None, *, batched=False):
    """Validate and normalize a configuration/abscissa query.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        s: Backbone abscissa at which to evaluate the requested quantity.
        backend: Execution backend selection: ``"auto"``, ``"jax"``, or ``"warp"``.
        batched: Whether the abscissa input has a leading sample axis.

    Returns:
        Normalized configuration and abscissa arrays after shape and backend validation.
    """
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
    """Yield active joint/link slices in public order; never evaluate padding.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.

    Returns:
        Iterator yielding joint coordinates, link coordinates, and internal-coordinate
        offsets.
    """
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
    """Physical strain, or a strain/Jacobian pair when linearization is requested.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        index: Zero-based segment or work-item index for the selected operation.
        s_normalized: Reference link abscissa divided by link length, in ``[0, 1]``.
        q_link: Active link coordinates in public parameterization order, shape
            ``(n,)``.
        linearize: Whether to return the coordinate Jacobian along with the value.

    Returns:
        Physical strain, or a strain/Jacobian pair when linearization is requested.
    """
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
    """Integrate to normalized x, including a resampled final partial cell.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        index: Zero-based segment or work-item index for the selected operation.
        q_link: Active link coordinates in public parameterization order, shape
            ``(n,)``.
        x: Local abscissa or array operand for this evaluation.
        linearize: Whether to return the coordinate Jacobian along with the value.

    Returns:
        Link-relative homogeneous pose, optionally paired with its local body Jacobian.
    """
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
        """Propagate the link pose and Jacobian through one cell.

        Args:
            carry: Current scan state, including the accumulated pose or polynomial
                values.
            pair: Current integration-cell start and normalized width.

        Returns:
            Updated pose/Jacobian scan state and an unused scan output.
        """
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
        """Accumulated link pose or pose/Jacobian state after sequential integration.

        Args:
            carry: Current scan state, including the accumulated pose or polynomial
                values.

        Returns:
            Accumulated link pose or pose/Jacobian state after sequential integration.
        """
        return jax.lax.scan(advance, carry, (nodes[:-1], widths))[0]

    if linearize:
        return serial(initial)

    def batched(carry):
        # Each advance from the identity gives one independent relative pose.
        # Batch the expensive exponentials; only their product is sequential.
        """Accumulated link pose using prepared cell steps.

        Args:
            carry: Current scan state, including the accumulated pose or polynomial
                values.

        Returns:
            Accumulated link pose using prepared cell steps.
        """
        steps = jax.vmap(lambda start, width: advance(carry, (start, width))[0])(
            nodes[:-1], widths
        )
        return jax.lax.scan(lambda pose, step: (pose @ step, None), carry, steps)[0]

    # Small serial cells are cheap on CPU. On accelerators, placing their
    # exponentials inside the scan incurs repeated device-kernel launches.
    return jax.lax.platform_dependent(initial, cpu=serial, default=batched)


def pose(model, q, s, *, linearize=False):
    """Absolute pose and optionally a body Jacobian in generalized velocities.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        s: Backbone abscissa at which to evaluate the requested quantity.
        linearize: Whether to return the coordinate Jacobian along with the value.

    Returns:
        Global homogeneous pose, optionally paired with its body-frame geometric
        Jacobian.
    """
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
            """Propagate the query pose through the selected joint and link.

            Args:
                carry: Current scan state, including the accumulated pose or polynomial
                    values.
                i: Row or segment index selected by the surrounding operation.
                q_joint: Active coordinates of the segment joint.
                q_link: Active link coordinates in public parameterization order, shape
                    ``(n,)``.
                offset: Starting coordinate index in the packed internal configuration.

            Returns:
                Pose or pose/Jacobian state after the selected joint and link.
            """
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
    """Global pose and inertial-frame geometric Jacobian.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        s: Backbone abscissa at which to evaluate the requested quantity.

    Returns:
        Global pose and inertial-frame geometric Jacobian.
    """
    g, body = pose(model, q, s, linearize=True)
    return g, model._body_jacobian_to_inertial(g, body)


def jacobian_rate(model, q, qd, s, *, body=False):
    """Geometric Jacobian and its time derivative along the supplied generalized velocity.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        qd: Generalized velocities corresponding to the configuration.
        s: Backbone abscissa at which to evaluate the requested quantity.
        body: Whether to express the geometric Jacobian in the body frame.

    Returns:
        Geometric Jacobian and its time derivative along the supplied generalized
        velocity.
    """
    qdot = model.configuration_derivative(q, qd)
    fn = (
        (lambda q: pose(model, q, s, linearize=True)[1])
        if body
        else (lambda q: inertial(model, q, s)[1])
    )
    return jax.jvp(fn, (q,), (qdot,))


def strain_query(model, q, s, *, segment_index=None, linearize=False):
    """Sample at global reference abscissa; optional explicit side at a joint.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        s: Backbone abscissa at which to evaluate the requested quantity.
        segment_index: Static zero-based segment index; omitted queries use the proximal
            boundary convention.
        linearize: Whether to return the coordinate Jacobian along with the value.

    Returns:
        Physical strain, optionally paired with its full configuration Jacobian.
    """
    target, _ = model.classify_segment(s)
    if segment_index is not None:
        target = segment_index
    branches = []
    for i, (_, q_link, offset) in enumerate(segment_coordinates(model, q)):

        def evaluate(_, i=i, q_link=q_link, offset=offset):
            """Sample the strain and optional Jacobian on the selected link.

            Args:
                _: Unused scan input or conditional-branch operand.
                i: Row or segment index selected by the surrounding operation.
                q_link: Active link coordinates in public parameterization order, shape
                    ``(n,)``.
                offset: Starting coordinate index in the packed internal configuration.

            Returns:
                Strain value, optionally paired with the full coordinate Jacobian.
            """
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
    """Relative link transforms, link Jacobians, and joint transforms in segment order.

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.

    Returns:
        Relative link transforms, link Jacobians, and joint transforms in segment order.
    """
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

    Args:
        model: GVS model with resolved layout, physical parameters, and prepared arrays.
        q: Configuration coordinates in the ordering expected by this operation.
        include_tip: Whether to include endpoint samples needed by attached tip
            inertias.

    Returns:
        Physical integration weights, homogeneous poses, and body Jacobians at active
        quadrature nodes.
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
