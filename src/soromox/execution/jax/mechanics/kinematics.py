"""Evaluate attached frames and their velocity maps with shared Lie group operations."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array

from .... import model as sm
from ....utils.lie_algebra import se3, so3
from ... import mechanics as mech
from ...mechanics import layout

PoseFunction = Callable[[Array], tuple[Array, Array]]


def frame_pose(
    model: sm.Model,
    p: Array,
    q: Array,
    site: mech.Site,
    coordinate: Array,
    com: Array,
) -> tuple[Array, Array]:
    """Locate a point fixed to a moving frame in a single world.

    Args:
        model: Built model defining the strain or joint order.
        p: Physical fields packed in the order of ``mechanics.fields``.
        q: Generalized configuration of shape ``(nq,)``.
        site: Attachment and its rigid offset.
        coordinate: Material abscissa in meters or a fraction of rod length.
        com: Additional point offset in the attachment frame, in meters.

    Returns:
        Local to world rotation of shape ``(3, 3)`` and world position in
        meters of shape ``(3,)``, in the input precision.
    """
    rot = jnp.eye(3, dtype=q.dtype)
    pos = jnp.zeros(3, dtype=q.dtype)
    active = mech.components(model)
    if active and site.depth:
        s = coordinate * p[layout.LENGTH] if site.fraction else coordinate
        xi = (
            p[layout.REFERENCE_STRAIN : layout.ROD_END].at[jnp.array(active)].add(q) * s
        )
        transform = se3.exp(xi, eps=1e-10)
        rot, pos = transform[:3, :3], transform[:3, 3]
    elif site.depth:
        rot = so3.exp(q[0] * p[layout.FIRST_JOINT : layout.FIRST_JOINT + layout.REST])
        if site.depth == 2:
            assert model.spec.root.tip_transform is not None
            pos = rot @ jnp.array(model.spec.root.tip_transform.xyz, dtype=q.dtype)
            rot = rot @ so3.exp(
                q[1] * p[layout.SECOND_JOINT : layout.SECOND_JOINT + layout.REST]
            )
    local = site.transform
    pos = pos + rot @ jnp.asarray(local.xyz, dtype=q.dtype)
    rot = rot @ jnp.asarray(local.rotation, dtype=q.dtype)
    return rot, pos + rot @ com


def frame_jacobian(pose: PoseFunction, q: Array) -> Array:
    """Differentiate a frame pose with respect to its configuration.

    Args:
        pose: Map from one configuration to world rotation and position.
        q: Generalized coordinates of shape ``(nq,)`` with ``q_dot = v``.

    Returns:
        Matrix of shape ``(6, nq)``. Multiplication by velocity gives world
        angular velocity in rad/s followed by origin velocity in m/s.
    """
    rotation, _ = pose(q)
    dr, dx = jax.jacfwd(pose)(q)
    angular = jax.vmap(
        lambda derivative: so3.vee(derivative @ rotation.T), in_axes=2, out_axes=1
    )(dr)
    return jnp.concatenate((angular, dx))
