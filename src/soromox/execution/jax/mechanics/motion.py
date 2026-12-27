"""Transport local pose variations, velocities and bias accelerations in one serial traversal."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import traversal
from ..math.lie_algebra.so3 import skew, vee
from .configuration import configuration_rate_matrix
from .kinematics import eval_relative_motion, point_jacobians


def _compose(parent: Array, local: Array) -> Array:
    """Apply the first and second product rules to a moving attachment.

    Args:
        parent: World transform followed by compressed pose variations,
            the time derivative and the second derivative at zero acceleration.
        local: Relative transforms and derivatives in the same order.

    Returns:
        World transform and derivatives for the child frame.
    """
    pose = parent[0] @ local[0]
    variations = parent[0] @ local[1:] + parent[1:] @ local[0]
    pose_ddot = variations[-1] + 2 * (parent[-2] @ local[-2])
    return jnp.concatenate((pose[None], variations[:-1], pose_ddot[None]))


def _traverse(path: traversal.Traversal, local: Array) -> Array:
    """Compose internal frames in order and evaluate terminal samples together.

    Args:
        path: Static parent indices, with the world at node zero.
        local: Local transforms, variations and time derivatives per node.

    Returns:
        World motion in traversal order, including every mass sample.
    """
    parents = path.steps[:, traversal.PARENT].astype(np.int32)
    internal, indices = np.unique(parents, return_inverse=True)
    if len(internal) == 1:
        return local
    incoming = indices[internal[1:]]
    if np.array_equal(incoming, np.arange(len(incoming))):

        def advance(parent: Array, child: Array) -> tuple[Array, Array]:
            """Advance along a chain without carrying the full pose table.

            Args:
                parent: Previous world motion.
                child: Relative motion to compose.

            Returns:
                New carry and the same motion for subsequent sampling.
            """
            result = _compose(parent, child)
            return result, result

        _, chain = jax.lax.scan(advance, local[0], local[internal[1:]])
        nodes = jnp.concatenate((local[:1], chain))
    else:
        # A clipped metric attachment may follow a second sequence of
        # increments with a common entrance and different intermediate poses.
        previous = jnp.asarray(incoming)

        def advance_branch(i: int, nodes: Array) -> Array:
            """Resolve a node whose parent precedes it in the internal table.

            Args:
                i: Child index in the compact table.
                nodes: Motions with all earlier parents resolved.

            Returns:
                Updated table with the new world motion.
            """
            return nodes.at[i].set(_compose(nodes[previous[i - 1]], nodes[i]))

        nodes = jax.lax.fori_loop(1, len(internal), advance_branch, local[internal])
    leaves = np.setdiff1d(np.arange(len(parents)), internal)
    tips = jax.vmap(_compose)(nodes[indices[leaves]], local[leaves])
    order = np.argsort(np.concatenate((internal, leaves)))
    return jnp.concatenate((nodes, tips))[order]


def eval_motion(
    path: traversal.Traversal,
    params: Array,
    q: Array,
    v: Array,
    grid: Array,
    seeds: Array,
    com: Array,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Evaluate center motion and compressed spatial columns together.

    Args:
        path: Serial motion and mass targets.
        params: Packed physical fields for one world.
        q: Configuration in storage order.
        v: Generalized velocities.
        grid: Material coordinates in traversal order.
        seeds: One simultaneous velocity direction per local block column.
        com: Center of mass offsets in local coordinates.

    Returns:
        Center poses, spatial columns about the world origin at every node,
        angular velocities, angular and linear bias accelerations, and validity.
    """

    def rate(x: Array, velocity: Array) -> Array:
        """Map free root velocities to quaternion rates.

        Args:
            x: Configuration in storage order.
            velocity: One velocity vector or a stack of seed columns.

        Returns:
            Configuration rates with the same trailing axes.
        """
        if x.size == v.size:
            return velocity
        return jnp.concatenate(
            (configuration_rate_matrix(x[:7]) @ velocity[:6], velocity[6:])
        )

    def local_velocity(x: Array) -> tuple[Array, tuple[Array, Array, Array]]:
        """Differentiate only the independent joint and Magnus increments.

        Args:
            x: Trial configuration.

        Returns:
            Time derivative, with local poses, compressed variations and
            the validity flag as auxiliary data.
        """
        pose, push, valid = jax.linearize(
            lambda y: eval_relative_motion(path, params, y, grid), x, has_aux=True
        )
        variations = jax.vmap(push, in_axes=1, out_axes=1)(rate(x, seeds))
        return push(rate(x, v)), (pose, variations, valid)

    velocity, pose_ddot, (poses, variations, valid) = jax.jvp(
        local_velocity, (q,), (rate(q, v),), has_aux=True
    )
    local = jnp.concatenate(
        (poses[:, None], variations, velocity[:, None], pose_ddot[:, None]), axis=1
    )
    world = _traverse(path, local)
    poses = world[:, 0]
    columns = point_jacobians(poses, jnp.moveaxis(world[:, 1:-2], 1, -1))
    columns = columns.at[:, 3:].add(jax.vmap(skew)(poses[:, :3, 3]) @ columns[:, :3])
    samples = world[path.targets]
    centers = samples[:, 0]
    rotation = centers[:, :3, :3]
    centers = centers.at[:, :3, 3].add((rotation @ com[..., None])[..., 0])
    first = samples[:, -2, :3, :3]
    second = samples[:, -1, :3]
    omega = jax.vmap(vee)(first @ rotation.mT)
    # The centrifugal part of R'' R^T is symmetric and vanishes under vee.
    alpha = jax.vmap(vee)(second[:, :, :3] @ rotation.mT)
    acceleration = second[:, :, 3] + (second[:, :, :3] @ com[..., None])[..., 0]
    return centers, columns, omega, alpha, acceleration, valid
