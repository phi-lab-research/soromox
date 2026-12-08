"""Shared force derivatives for material-frame and Euclidean threadlike paths."""

import jax.numpy as jnp
from jax import vmap

from soromox.utils.lie_algebra import so3
from soromox.utils.numerics import safe_divide, safe_norm, safe_normalize


def path_length_derivatives(robot, q, routing):
    """Evaluate path lengths, gradients, and Hessians for supported routing.

    Material-frame routing integrates the host's affine strain basis.
    Euclidean routing differentiates relative guide positions, including joint
    connections, using the host's analytical motion increments.

    Args:
        robot: Host implementing affine-strain quadrature or routing motion increments.
        q: Configuration, shape ``(n,)``.
        routing: Fixed material-frame or straight-span routing with ``p`` paths.

    Returns:
        Lengths, gradients, and Hessians with shapes ``(p,)``, ``(p, n)``,
        and ``(p, n, n)``, or ``None`` when the host does not support the
        analytical geometry. Normalization uses the host's singularity policy.
    """
    from .fixed_routing import ThreadlikeRouting
    from .straight_span import StraightSpanRouting

    if type(routing) is StraightSpanRouting:
        from ._euclidean_derivatives import (
            path_length_derivatives as euclidean_derivatives,
        )

        return euclidean_derivatives(robot, q, routing)
    if type(routing) is not ThreadlikeRouting:
        return None
    quadrature = getattr(robot, "_affine_strain_quadrature", None)
    if quadrature is None:
        return None
    samples = quadrature(q)
    if samples is None:
        return None
    segments, points, weights, strains, bases = samples

    def sample(segment, point, strain, basis):
        def path(params, start, end):
            offset = routing.offset(params, point)
            offset_derivative = routing.derivative(params, point)
            tangent_map = jnp.concatenate(
                (-so3.skew(offset), jnp.eye(3, dtype=q.dtype)), axis=1
            )
            tangent = tangent_map @ strain + offset_derivative
            tangent_basis = tangent_map @ basis
            norm = safe_norm(tangent)
            unit = safe_normalize(tangent, eps=robot.global_eps)
            unit_derivative = safe_divide(
                jnp.eye(3, dtype=q.dtype) - jnp.outer(unit, unit),
                norm,
                robot.global_eps,
            )
            active = (start <= segment) & (segment <= end)
            return (
                active * norm,
                active * (unit @ tangent_basis),
                active * (tangent_basis.T @ unit_derivative @ tangent_basis),
            )

        return vmap(path)(
            routing.params,
            routing.params.start_segment_index_array,
            routing.params.end_segment_index_array,
        )

    lengths, gradients, hessians = vmap(sample)(segments, points, strains, bases)
    return (
        jnp.einsum("s,sp->p", weights, lengths),
        jnp.einsum("s,spi->pi", weights, gradients),
        jnp.einsum("s,spij->pij", weights, hessians),
    )


def direct_force_jacobians(robot, q, u, routing, scale):
    """Differentiate a frictionless direct-effort path actuator.

    Args:
        robot: Host providing analytical geometry for the selected routing.
        q: Configuration, shape ``(n,)``.
        u: Direct efforts, shape ``(p,)``.
        routing: Fixed material-frame or Euclidean routing.
        scale: Signed coordinate scales, shape ``(p,)``.

    Returns:
        Force Jacobians with respect to configuration, velocity, and controls,
        with shapes ``(n, n)``, ``(n, n)``, and ``(n, p)``; or ``None`` for
        unsupported geometry.
    """
    geometry = path_length_derivatives(robot, q, routing)
    if geometry is None:
        return None
    _, gradient, hessian = geometry
    return (
        jnp.einsum("p,pij->ij", scale * u, hessian),
        jnp.zeros((q.size, q.size), dtype=q.dtype),
        gradient.T * scale[None, :],
    )


def impedance_force_jacobians(robot, q, v, element, *, damping_only=False):
    """Differentiate required spring and damping effort from routed paths.

    Args:
        robot: Host providing analytical geometry for the selected routing.
        q: Configuration, shape ``(n,)``.
        v: Generalized velocity, shape ``(n,)``.
        element: Routed impedance with stiffness, damping, and rest lengths.
        damping_only: Exclude elastic effort before forming derivatives.

    Returns:
        Configuration and velocity Jacobians of positive required passive
        effort, each shape ``(n, n)``, or ``None`` for unsupported geometry.
    """
    geometry = path_length_derivatives(robot, q, element.routing)
    if geometry is None:
        return None
    lengths, gradient, hessian = geometry
    stiffness, damping = element.params.stiffness, element.params.damping
    if damping_only:
        stiffness = jnp.zeros_like(stiffness)
    effort = stiffness * (lengths - element.params.rest_length) + damping * (
        gradient @ v
    )
    effort_q = stiffness[:, None] * gradient + damping[:, None] * jnp.einsum(
        "pij,i->pj", hessian, v
    )
    return (
        jnp.einsum("p,pij->ij", effort, hessian) + gradient.T @ effort_q,
        gradient.T @ (damping[:, None] * gradient),
    )
