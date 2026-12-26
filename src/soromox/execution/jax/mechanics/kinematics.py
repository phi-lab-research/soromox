"""Evaluate attached frames and their velocity maps with shared Lie group operations."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array

from .... import model as sm
from ... import mechanics as mech
from ...mechanics import layout, serial
from ..math.lie_algebra import se3, so3
from .joints import eval_joint_motion
from .links import eval_link_motion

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


def eval_frame_motion(
    plan: serial.Traversal, params: Array, q: Array, coordinates: Array
) -> tuple[Array, Array]:
    """Compose relative increments in parent order.

    Args:
        plan: Resolved steps and target indices.
        params: Physical fields in one world.
        q: One configuration.
        coordinates: Endpoints for the world.

    Returns:
        Homogeneous poses in site order and a scalar validity flag.
    """
    steps = jnp.asarray(plan.steps, dtype=q.dtype)
    fixed = steps[:, serial.POSE :].reshape(-1, 4, 4)
    joint = eval_joint_motion(steps, params, q)
    link, valid = eval_link_motion(plan, steps, params, q, coordinates)
    increments = fixed @ jax.vmap(se3.exp)(joint + link)
    parents = steps[:, serial.PARENT].astype(int)

    def compose(index: int, poses: Array) -> Array:
        """Propagate an increment from its parent.

        Args:
            index: Current node.
            poses: World poses computed so far.

        Returns:
            Pose table with one more resolved entry.
        """
        return poses.at[index].set(poses[parents[index]] @ increments[index])

    poses = jax.lax.fori_loop(1, steps.shape[0], compose, increments)
    return poses[jnp.asarray(plan.targets)], valid


def point_jacobians(poses: Array, derivatives: Array) -> Array:
    """Convert matrix derivatives to point velocity columns.

    Args:
        poses: World poses at selected sites.
        derivatives: Configuration derivatives with coordinate axis last.

    Returns:
        World angular and point velocity columns of shape (sites, 6, nv).
    """
    spin = jnp.einsum("sikn,sjk->sijn", derivatives[:, :3, :3], poses[:, :3, :3])
    angular = spin[:, [2, 0, 1], [1, 2, 0], :]
    return jnp.concatenate((angular, derivatives[:, :3, 3]), axis=1)


def sample_frames(
    plan: serial.Traversal, params: Array, q: Array, coordinates: Array, jacobian: bool
) -> tuple[Array, Array]:
    """Evaluate one world of the kinematic query.

    Args:
        plan: Shared traversal.
        params: Physical values.
        q: Configuration.
        coordinates: Frame coordinates.
        jacobian: Request velocity maps instead of poses.

    Returns:
        Frames with original sample axes and a domain flag.
    """

    def poses(configuration: Array) -> tuple[Array, tuple[Array, Array]]:
        """Retain the primal pose for the velocity map.

        Args:
            configuration: Differentiable coordinates.

        Returns:
            Pose values with auxiliary transforms and validity.
        """
        result = eval_frame_motion(plan, params, configuration, coordinates)
        return result[0], result

    if jacobian:
        derivatives, (values, valid) = jax.jacfwd(poses, has_aux=True)(q)
        values = point_jacobians(values, derivatives)
    else:
        values, valid = eval_frame_motion(plan, params, q, coordinates)
    return values.reshape((*plan.sample_shape, *values.shape[1:])), valid
