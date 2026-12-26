"""Evaluate attached frames and their velocity maps with shared Lie group operations."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array

from .... import model as sm
from ... import mechanics as mech
from ...mechanics import layout
from ..math.lie_algebra import se3, so3

PoseFunction = Callable[[Array], tuple[Array, Array]]


def frame_pose(
    model: sm.Model,
    packed_params: Array,
    q: Array,
    site: mech.Site,
    coordinate: Array,
    com: Array,
) -> tuple[Array, Array]:
    """Locate a point fixed to a moving frame in a single world.

    Args:
        model: Built model defining the strain or joint order.
        packed_params: Physical fields packed in the order of ``mechanics.fields``.
        q: Generalized configuration of shape ``(nq,)``.
        site: Attachment and its rigid offset.
        coordinate: Material abscissa in meters or a fraction of rod length.
        com: Additional point offset in the attachment frame, in meters.

    Returns:
        Local to world rotation of shape ``(3, 3)`` and world position in
        meters of shape ``(3,)``, in the input precision.
    """
    rotation = jnp.eye(3, dtype=q.dtype)
    position = jnp.zeros(3, dtype=q.dtype)
    strain_indices = mech.components(model)
    if strain_indices and site.joint_depth:
        s = coordinate * packed_params[layout.LENGTH] if site.fraction else coordinate
        xi = (
            packed_params[layout.REFERENCE_STRAIN : layout.ROD_END]
            .at[jnp.array(strain_indices)]
            .add(q)
            * s
        )
        transform = se3.exp(xi, eps=1e-10)
        rotation, position = transform[:3, :3], transform[:3, 3]
    elif site.joint_depth:
        rotation = so3.exp(
            q[0] * packed_params[layout.FIRST_JOINT : layout.FIRST_JOINT + layout.REST]
        )
        if site.joint_depth == 2:
            assert model.spec.root.tip_transform is not None
            position = rotation @ jnp.array(
                model.spec.root.tip_transform.xyz, dtype=q.dtype
            )
            rotation = rotation @ so3.exp(
                q[1]
                * packed_params[layout.SECOND_JOINT : layout.SECOND_JOINT + layout.REST]
            )
    local = site.transform
    position = position + rotation @ jnp.asarray(local.xyz, dtype=q.dtype)
    rotation = rotation @ jnp.asarray(local.rotation, dtype=q.dtype)
    return rotation, position + rotation @ com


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
