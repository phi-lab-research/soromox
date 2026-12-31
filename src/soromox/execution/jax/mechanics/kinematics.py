"""Evaluate attached frames and their velocity maps with shared Lie group operations."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import traversal
from ...mechanics.blocks import BlockSchedule
from ...mechanics.scheduling import LevelSchedule
from ..math.lie_algebra import se2, se3
from ..math.rotations import quaternion_to_rotation_matrix
from .configuration import configuration_rate_matrix
from .joints import eval_joint_motion, eval_screw_motion
from .links import eval_link_motion


def _planar_increments(xi: Array) -> tuple[Array, Array]:
    """Exponentiate planar strains and check the omitted components.

    Args:
        xi: Six exponential coordinates per backbone interval.

    Returns:
        Embedded poses and a flag indicating that all motions lie in the xy plane.
    """
    valid = jnp.all(xi[:, jnp.array([0, 1, 5])] == 0.0)
    return jax.vmap(se3.from_planar_pose)(jax.vmap(se2.exp_pose)(xi[:, 2:5])), valid


def eval_relative_motion(
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    reference_abscissas: Array,
    metric_intervals: tuple[np.ndarray, Array] | None = None,
) -> tuple[Array, Array]:
    """Evaluate independent local increments before traversing the tree.

    Args:
        motion_traversal: Resolved steps and target indices.
        packed_params: Physical fields in one world.
        q: One configuration.
        reference_abscissas: Endpoints for the world.
        metric_intervals: Sample rows and the selected lower bounds in this world.

    Returns:
        Parent relative poses in traversal order and a scalar validity flag.
    """
    steps = jnp.asarray(motion_traversal.steps, dtype=q.dtype)
    if metric_intervals is not None:
        rows, lower = metric_intervals
        steps = steps.at[rows, traversal.LOWER].set(lower)
    fixed = steps[:, traversal.POSE : traversal.COEFFICIENT_START].reshape(-1, 4, 4)
    uses_quaternion_base = q.shape[0] != len(motion_traversal.strain_basis.components)
    values = q[1:] if uses_quaternion_base else q
    links, _, valid = eval_link_motion(
        motion_traversal, steps, packed_params, values, reference_abscissas
    )
    groups = motion_traversal.motion_groups
    # Keep the local exponentials compact through differentiation. Only
    # the final poses need to be in parent order for tree propagation.
    parts = [fixed[groups.fixed]]
    for group, xi in zip(groups.strain, links, strict=True):
        if group.planar:
            poses, planar_valid = _planar_increments(xi)
            valid &= planar_valid
            parts.append(poses)
        else:
            parts.append(jax.vmap(se3.exp)(xi))
    # Only screws read pitch. Apply the exponential once across all scalar motions.
    motions = []
    if len(groups.joints):
        motions.append(eval_joint_motion(steps[groups.joints], packed_params, values))
    if len(groups.screws):
        motions.append(eval_screw_motion(steps[groups.screws], packed_params, values))
    if motions:
        parts.append(jax.vmap(se3.exp)(jnp.concatenate(motions)))
    increments = jnp.concatenate(parts)[groups.order]
    for i in range(1, min(len(motion_traversal.steps), 3)):
        kind = motion_traversal.steps[i, traversal.KIND]
        if kind == traversal.FREE:
            valid &= jnp.linalg.norm(q[:4]) > 0
            increments = (
                increments.at[i, :3, :3]
                .set(quaternion_to_rotation_matrix(q[:4]))
                .at[i, :3, 3]
                .set(q[4:7])
            )
        if kind == traversal.PLANAR:
            increments = increments.at[i].set(se3.from_planar_pose(q[:3]))
    return increments, valid


def eval_node_motion(
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    reference_abscissas: Array,
    targets: np.ndarray | None = None,
) -> tuple[Array, Array]:
    """Compose relative increments in parent order.

    Args:
        motion_traversal: Resolved steps and target indices.
        packed_params: Physical fields in one world.
        q: One configuration.
        reference_abscissas: Endpoints for the world.
        targets: Optional node indices in requested order.

    Returns:
        Homogeneous poses in traversal or target order and a scalar validity flag.
    """
    increments, valid = eval_relative_motion(
        motion_traversal, packed_params, q, reference_abscissas
    )
    return compose_tree(motion_traversal, increments, jnp.matmul, targets), valid


def block_entrances(
    motion_traversal: traversal.Traversal, block_schedule: BlockSchedule | None
) -> np.ndarray | None:
    """Locate the first moving increments of independent coordinate blocks.

    Args:
        motion_traversal: Parent and velocity ranges in traversal order.
        block_schedule: Local coordinate ownership, or None for full directions.

    Returns:
        A node mask, or None when no direction can overlap an ancestor.
    """
    if block_schedule is None or not np.any(block_schedule.blocks[:, 2] >= 0):
        return None
    spans = motion_traversal.velocity_ranges()
    starts = spans[:, 1] > spans[:, 0]
    starts[block_schedule.prefixes[:, 0]] = False
    return starts


def compose_block_motion(
    motion_traversal: traversal.Traversal,
    local: Array,
    compose: Callable[[Array, Array], Array],
    block_schedule: BlockSchedule | None,
    first_column: int,
    column_count: int,
) -> Array:
    """Transport derivatives from each block entrance while composing full motion.

    Args:
        motion_traversal: Parent and target indices.
        local: Increment records with derivative rows on the second axis.
        compose: Composition of two motion records.
        block_schedule: Local coordinate ownership, or None for full directions.
        first_column: First row of the local Jacobian.
        column_count: Number of rows occupied by the Jacobian.

    Returns:
        Composed records. Pose, velocity and bias always include the ancestors.
    """
    starts = block_entrances(motion_traversal, block_schedule)
    if not column_count or starts is None:
        return compose_tree(motion_traversal, local, compose)
    # Carry the entrance flag with the increment through serial and tree scans.
    marker = jnp.broadcast_to(
        jnp.asarray(starts, local.dtype).reshape((-1,) + (1,) * (local.ndim - 1)),
        local[:, :1].shape,
    )
    end = first_column + column_count

    def compose_at_entrance(parent: Array, child: Array) -> Array:
        """Compose two records, clearing only the incoming derivative rows.

        Args:
            parent: Composed parent record and marker.
            child: Local increment and entrance marker.

        Returns:
            Composed child record and marker.
        """
        columns = jnp.where(child[-1].reshape(-1)[0] != 0, 0, parent[first_column:end])
        base = jnp.concatenate((parent[:first_column], columns, parent[end:-1]))
        return jnp.concatenate((compose(base, child[:-1]), child[-1:]))

    records = jnp.concatenate((local, marker), axis=1)
    return compose_tree(motion_traversal, records, compose_at_entrance)[:, :-1]


def compose_tree(
    motion_traversal: traversal.Traversal,
    local: Array,
    compose: Callable[[Array, Array], Array],
    targets: np.ndarray | None = None,
) -> Array:
    """Compose internal frames in order and evaluate terminal samples together.

    Args:
        motion_traversal: Static parent indices, with the world at node zero.
        local: Local pose or motion data at each node.
        compose: Combine the parent value with a child increment.
        targets: Optional node indices in the order requested by a frame query.

    Returns:
        World motion in target order or full traversal order.
    """
    parents = motion_traversal.steps[:, traversal.PARENT].astype(np.int32)
    internal, indices = np.unique(parents, return_inverse=True)
    if len(internal) == 1:
        return local if targets is None else local[targets]
    incoming = indices[internal]
    if np.array_equal(incoming[1:], np.arange(len(internal) - 1)):
        # A serial scan needs neither a batch dimension nor a parent gather.
        def advance(parent: Array, child: Array) -> tuple[Array, Array]:
            """Compose a single child along the chain.

            Args:
                parent: Motion of the preceding node.
                child: Relative motion of the next node.

            Returns:
                World motion as the carry and output of this step.
            """
            result = compose(parent, child)
            return result, result

        if len(internal) == len(parents) - 1:
            # A single leaf means every node is already in chain order.
            # Node zero is the world identity, so the first increment is global.
            # Compose two increments per loop to amortize scan overhead while
            # keeping the compiled loop body bounded for long chains.
            _, chain = jax.lax.scan(advance, local[1], local[2:], unroll=2)
            nodes = jnp.concatenate((local[:2], chain))
            return nodes if targets is None else nodes[targets]
        if (
            targets is not None
            and np.array_equal(parents[targets], internal[1:])
            and not np.any(np.isin(targets, internal))
        ):
            # Each internal pose has one terminal sample. CPUs benefit from
            # consuming the pose immediately. GPUs can batch all samples.
            def sample(parent: Array, pair: tuple[Array, Array]) -> tuple[Array, Array]:
                """Advance the chain and sample its side branch.

                Args:
                    parent: Previous chain pose.
                    pair: Chain increment and relative sample.

                Returns:
                    Next chain pose and its terminal sample.
                """
                child = compose(parent, pair[0])
                return child, compose(child, pair[1])

            return jax.lax.platform_dependent(
                local,
                cpu=lambda steps: jax.lax.scan(
                    sample, steps[0], (steps[internal[1:]], steps[targets]), unroll=4
                )[1],
                default=lambda steps: compose_tree(motion_traversal, steps, compose)[
                    targets
                ],
            )
        _, chain = jax.lax.scan(advance, local[0], local[internal[1:]])
        nodes = jnp.concatenate((local[:1], chain))
    else:
        nodes = _compose_levels(incoming, internal, local, compose)
    if targets is not None and not np.any(np.isin(targets, internal)):
        return jax.vmap(compose)(nodes[indices[targets]], local[targets])
    leaves = np.setdiff1d(np.arange(len(parents)), internal)
    tips = jax.vmap(compose)(nodes[indices[leaves]], local[leaves])
    order = np.argsort(np.concatenate((internal, leaves)))
    return jnp.concatenate((nodes, tips))[order if targets is None else order[targets]]


def _compose_levels(
    incoming: np.ndarray,
    internal: np.ndarray,
    local: Array,
    compose: Callable[[Array, Array], Array],
) -> Array:
    """Compose independent internal motions together at each depth.

    Args:
        incoming: Parent indices in the compact internal node table.
        internal: Traversal indices of internal nodes.
        local: Relative motions of all nodes.
        compose: Combine the parent value with a child increment.

    Returns:
        World motions in internal node order.
    """
    # The known identity at node zero seeds the first level.
    schedule = LevelSchedule.from_parents(incoming[1:] - 1)
    internal = internal[1:]
    batches = [local[:1]]

    def advance(parent: Array, inputs: tuple[Array, Array]) -> tuple[Array, Array]:
        """Advance all internal nodes of one level.

        Args:
            parent: Motions at the preceding level.
            inputs: Parent offsets and local increments.

        Returns:
            Composed motions as both carry and output.
        """
        offsets, increments = inputs
        result = jax.vmap(compose)(parent[offsets], increments)
        return result, result

    # Trace once per run of equal widths, even for long parallel chains.
    last = local[:1]
    for run in schedule.runs:
        rows = run.nodes
        offsets = run.parent_indices
        width = rows.shape[1]
        increments = local[internal[rows]]
        if len(rows) == 1:
            last, _ = advance(last, (offsets[0], increments[0]))
            batches.append(last)
        else:
            # The first level may fork or shrink relative to the carry.
            last, motions = jax.lax.scan(
                advance,
                last[offsets[0]],
                (np.vstack([np.arange(width), offsets[1:]]), increments),
            )
            batches.append(motions.reshape(-1, *local.shape[1:]))
    order = np.concatenate(([0], schedule.order + 1))
    return jnp.concatenate(batches)[order]


def eval_frame_motion(
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    reference_abscissas: Array,
) -> tuple[Array, Array]:
    """Select the requested frames from the tree traversal.

    Args:
        motion_traversal: Resolved steps and target indices.
        packed_params: Physical fields in one world.
        q: One configuration.
        reference_abscissas: Reference abscissas in this world.

    Returns:
        Homogeneous poses in site order and a scalar validity flag.
    """
    first = motion_traversal.metric_grid_start
    if first:
        rows = motion_traversal.steps
        targets = motion_traversal.targets
        offsets = rows[targets, traversal.KIND] == traversal.FIXED
        samples = np.where(offsets, rows[targets, traversal.PARENT], targets).astype(
            int
        )
        last = int(rows[samples[0], traversal.PARENT])
        length = packed_params[int(rows[first, traversal.FIELD])]
        boundaries = jnp.asarray(rows[first : last + 1, traversal.UPPER], dtype=q.dtype)
        fraction = reference_abscissas[samples] / length
        interval = jnp.searchsorted(boundaries, fraction)
        lower = jnp.concatenate((jnp.zeros(1, dtype=q.dtype), boundaries))[interval]
        # Repeated targets refer to the same sample, including its derivative.
        unique, indices = np.unique(samples, return_index=True)
        increments, valid = eval_relative_motion(
            motion_traversal,
            packed_params,
            q,
            reference_abscissas,
            (unique, lower[indices]),
        )
        prefix = np.r_[int(rows[first, traversal.PARENT]), np.arange(first, last + 1)]
        poses = compose_tree(motion_traversal, increments, jnp.matmul, prefix)
        result = poses[interval] @ increments[samples]
        if offsets.any():
            result = result @ increments[targets]
        return result, valid

    return eval_node_motion(
        motion_traversal,
        packed_params,
        q,
        reference_abscissas,
        np.asarray(motion_traversal.targets, dtype=np.int32),
    )


def point_jacobians(poses: Array, derivatives: Array) -> Array:
    """Convert matrix derivatives to point velocity columns.

    Args:
        poses: World poses at selected sites.
        derivatives: Configuration derivatives with coordinate axis last.

    Returns:
        World angular and point velocity columns of shape (sites, 6, nv).
    """
    # Only the three off-diagonal entries of each skew matrix are needed.
    angular = jnp.sum(
        derivatives[:, [2, 0, 1], :3, :] * poses[:, [1, 2, 0], :3, None],
        axis=2,
    )
    return jnp.concatenate((angular, derivatives[:, :3, 3]), axis=1)


def sample_frames(
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    reference_abscissas: Array,
    jacobian: bool,
) -> tuple[Array, Array | None, Array]:
    """Evaluate one world of the kinematic query.

    Args:
        motion_traversal: Shared traversal.
        packed_params: Physical values.
        q: Configuration.
        reference_abscissas: Frame coordinates.
        jacobian: Include velocity maps for the sampled poses.

    Returns:
        Poses, optional Jacobians with the original sample axes and a domain flag.
    """

    def poses(configuration: Array) -> tuple[Array, tuple[Array, Array]]:
        """Retain the primal pose for the velocity map.

        Args:
            configuration: Differentiable coordinates.

        Returns:
            Pose values with auxiliary transforms and validity.
        """
        result = eval_frame_motion(
            motion_traversal, packed_params, configuration, reference_abscissas
        )
        return result[0], result

    if jacobian:
        derivatives, (values, valid) = jax.jacfwd(poses, has_aux=True)(q)
        columns = point_jacobians(values, derivatives)
        if q.shape[0] != len(motion_traversal.strain_basis.components):
            columns = columns @ configuration_rate_matrix(q)
        columns = columns.reshape((*motion_traversal.sample_shape, *columns.shape[1:]))
    else:
        columns = None
        values, valid = eval_frame_motion(
            motion_traversal, packed_params, q, reference_abscissas
        )
    return (
        values.reshape((*motion_traversal.sample_shape, *values.shape[1:])),
        columns,
        valid,
    )


def eval_planar_increments(
    motion_traversal: traversal.Traversal,
    packed_params: Array,
    q: Array,
    reference_abscissas: Array,
) -> tuple[Array, Array]:
    """Evaluate fixed and deforming planar increments in three coordinates.

    Args:
        motion_traversal: Fixed mounts and planar strain increments.
        packed_params: One row of physical values.
        q: Generalized positions.
        reference_abscissas: Interval endpoints for this world.

    Returns:
        Relative angle and xy translation at each node, plus validity of the sample.
    """
    groups = motion_traversal.motion_groups
    steps = motion_traversal.steps
    mounts = steps[groups.fixed, traversal.POSE : traversal.COEFFICIENT_START].reshape(
        -1, 4, 4
    )
    fixed = np.column_stack(
        (np.arctan2(mounts[:, 1, 0], mounts[:, 0, 0]), mounts[:, :2, 3])
    )
    for node in motion_traversal.root_translations:
        fixed[groups.fixed == node, 1:] = 0.0
    increments, _, valid = eval_link_motion(
        motion_traversal,
        jnp.asarray(steps, dtype=q.dtype),
        packed_params,
        q,
        reference_abscissas,
    )
    xi = jnp.concatenate(increments)
    valid &= jnp.all(xi[:, jnp.array([0, 1, 5])] == 0)
    local = jax.vmap(se2.exp_pose)(xi[:, 2:5])
    ordered = jnp.concatenate((jnp.asarray(fixed, dtype=q.dtype), local))[groups.order]
    return ordered, valid
