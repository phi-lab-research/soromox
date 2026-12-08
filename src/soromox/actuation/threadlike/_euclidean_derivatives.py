"""Analytical length derivatives for straight spans and joint guide connections."""

import jax.numpy as jnp
from jax import lax, vmap

from soromox.utils.lie_algebra import se3, so3

from ._geometry import guide_kinematics


def _compose(increments, n, eps, tangent_eps, dtype):
    """Compose integrated twists and their body-Jacobian derivatives.

    Args:
        increments: Sequence of ``(omega, basis, b1, b2, coefficient)`` tuples.
            Each basis has shape ``(6, n)``; the final three entries describe
            the quadratic Lie-bracket contribution to the integrated twist.
        n: Configuration dimension.
        eps: Exponential small-angle threshold.
        tangent_eps: Tangent-map small-angle threshold.
        dtype: Scalar dtype of the configuration.

    Returns:
        Transform ``(4, 4)``, body Jacobian ``(6, n)``, and its configuration
        derivative ``(6, n, n)``, with the derivative coordinate on the last axis.
    """
    g = jnp.eye(4, dtype=dtype)
    j = jnp.zeros((6, n), dtype=dtype)
    dj = jnp.zeros((6, n, n), dtype=dtype)
    zero = jnp.zeros(6, dtype=dtype)

    def advance(state, increment):
        g, j, dj = state
        omega, basis, b1, b2, coefficient = increment
        x = se3.adjoint_inverse(se3.exp(omega, eps))
        t = se3.left_jacobian(omega, tangent_eps)
        s = t @ basis

        def subspace_direction(direction, z1, z2):
            dt = se3._kinematic_operators_with_state_directional_derivatives(
                omega, zero, direction, zero, eps, tangent_eps
            )[3]
            db = coefficient * (se3.small_adjoint(z1) @ b2 - se3.small_adjoint(z2) @ b1)
            return dt @ basis + t @ db

        ds = vmap(subspace_direction, in_axes=(1, 1, 1), out_axes=2)(basis, b1, b2)
        dj = vmap(
            lambda d, ds, z: x @ (d + ds - se3.small_adjoint(z) @ (j + s)),
            in_axes=(2, 2, 1),
            out_axes=2,
        )(dj, ds, s)
        j = x @ (j + s)
        g = g @ se3.exp(omega, eps)
        return (g, j, dj), None

    stacked = tuple(jnp.stack(items) for items in zip(*increments, strict=True))
    return lax.scan(advance, (g, j, dj), stacked)[0]


def _distance_derivatives(kinematics, start, end, coincident=False):
    """Differentiate the Euclidean distance between two prescribed guides.

    Args:
        kinematics: Relative transform, body Jacobian, and its derivative.
        start: Guide position in the proximal frame, shape ``(3,)``.
        end: Guide position in the distal frame, shape ``(3,)``.
        coincident: Whether the guides coincide for every configuration.

    Returns:
        Length, gradient ``(n,)``, and Hessian ``(n, n)``. Permanently coincident
        guides contribute zeros. A collapsed moving connection yields NaN derivatives.
    """
    g, j, dj = kinematics
    rotation = g[:3, :3]
    displacement = g[:3, 3] + rotation @ end - start
    length = jnp.linalg.norm(displacement)
    valid = length > 1e-12
    denominator = jnp.where(valid, length, 1.0)
    unit = displacement / denominator
    local = j[3:] - so3.skew(end) @ j[:3]
    gradient_position = rotation @ local
    hessian_position = vmap(
        lambda angular, derivative: (
            rotation
            @ (
                so3.skew(angular) @ local
                + derivative[3:]
                - so3.skew(end) @ derivative[:3]
            )
        ),
        in_axes=(1, 2),
        out_axes=2,
    )(j[:3], dj)
    gradient = unit @ gradient_position
    hessian = gradient_position.T @ (
        jnp.eye(3, dtype=j.dtype) - jnp.outer(unit, unit)
    ) @ gradient_position / denominator + jnp.einsum(
        "a,aij->ij", unit, hessian_position
    )
    return (
        jnp.where(coincident, 0.0, length),
        jnp.where(coincident, 0.0, jnp.where(valid, gradient, jnp.nan)),
        jnp.where(coincident, 0.0, jnp.where(valid, hessian, jnp.nan)),
    )


def path_length_derivatives(robot, q, routing):
    """Assemble straight-span length gradients and Hessians in physical path order.

    Args:
        robot: Spatial host supplying ``_routing_motion_increments(q)``.
        q: Configuration, shape ``(n,)``.
        routing: Straight-span routing with prescribed guide offsets and connectivity.

    Returns:
        Lengths ``(p,)``, gradients ``(p, n)``, and Hessians ``(p, n, n)``, or
        ``None`` when the host has no analytical motion-increment provider.
        Joint guide connections and invalid-geometry semantics match the primal route.
    """
    if robot.floating_base:
        _, internal = robot.split_configuration(q)
        result = path_length_derivatives(
            robot._fixed_base_robot_at_pose(), internal, routing
        )
        if result is None:
            return None
        length, gradient, hessian = result
        width = robot.num_base_coordinates
        return (
            length,
            jnp.pad(gradient, ((0, 0), (width, 0))),
            jnp.pad(hessian, ((0, 0), (width, 0), (width, 0))),
        )
    provider = getattr(robot, "_routing_motion_increments", None)
    if provider is None:
        return None
    increments = provider(q)
    if increments is None:
        return None
    routing.validate_structure_for_robot(robot)
    links, joints = increments
    spans = routing.spans
    lengths = jnp.zeros(spans.num_paths, dtype=q.dtype)
    gradients = jnp.zeros((spans.num_paths, q.size), dtype=q.dtype)
    hessians = jnp.zeros((spans.num_paths, q.size, q.size), dtype=q.dtype)
    previous, cache = {}, {}
    for index, (path, first, last) in enumerate(
        zip(
            spans.span_path_index,
            spans.start_segment_index,
            spans.end_segment_index,
            strict=True,
        )
    ):
        if (first, last) not in cache:
            sequence = list(links[first])
            for segment in range(first + 1, last + 1):
                sequence.extend((joints[segment], *links[segment]))
            cache[first, last] = _compose(
                sequence, q.size, robot.global_eps, robot.tangent_eps, q.dtype
            )
        values = _distance_derivatives(
            cache[first, last], spans.start_offset[index], spans.end_offset[index]
        )
        if path in previous:
            upstream, downstream = (
                spans.end_offset[previous[path]],
                spans.start_offset[index],
            )
            _, _, coincident = guide_kinematics(robot, q, first, upstream, downstream)
            joint = _compose(
                (joints[first],), q.size, robot.global_eps, robot.tangent_eps, q.dtype
            )
            connection = _distance_derivatives(joint, upstream, downstream, coincident)
            values = tuple(x + y for x, y in zip(values, connection, strict=True))
        lengths = lengths.at[path].add(values[0])
        gradients = gradients.at[path].add(values[1])
        hessians = hessians.at[path].add(values[2])
        previous[path] = index
    return lengths, gradients, hessians
