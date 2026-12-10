"""Shared force derivatives for threadlike routing strategies."""

import jax.numpy as jnp

from .fixed_routing import ThreadlikeRouting
from .straight_span import StraightSpanRouting


def path_length_derivatives(robot, q, routing):
    """Evaluate path lengths, gradients, and Hessians for supported routing.

    Material-frame routing integrates the host's strain derivatives, including
    the changing strain Jacobian for configuration-dependent parameterizations.
    Euclidean routing differentiates relative guide positions, including joint
    connections, using the host's analytical motion increments.

    Args:
        robot: Host implementing strain derivative actions or routing motion increments.
        q: Configuration, shape ``(n,)``.
        routing: Fixed material-frame or straight-span routing with ``p`` paths.

    Returns:
        Lengths, gradients, and Hessians with shapes ``(p,)``, ``(p, n)``,
        and ``(p, n, n)``, or ``None`` when the host does not support the
        analytical geometry. Normalization uses the host's singularity policy.
    """
    if type(routing) in (StraightSpanRouting, ThreadlikeRouting):
        return routing.path_length_derivatives(robot, q)
    return None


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


def impedance_force_jacobians(robot, q, qd, element, *, damping_only=False):
    """Differentiate required spring and damping effort from routed paths.

    Args:
        robot: Host providing analytical geometry for the selected routing.
        q: Configuration, shape ``(n,)``.
        qd: Generalized velocity, shape ``(n,)``.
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
        gradient @ qd
    )
    effort_q = stiffness[:, None] * gradient + damping[:, None] * jnp.einsum(
        "pij,i->pj", hessian, qd
    )
    return (
        jnp.einsum("p,pij->ij", effort, hessian) + gradient.T @ effort_q,
        gradient.T @ (damping[:, None] * gradient),
    )
