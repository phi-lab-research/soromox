"""Assemble and eliminate local inertia and effort blocks in tree order."""

from collections.abc import Callable
from functools import partial
from itertools import groupby

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import layout
from ...mechanics.blocks import BlockSchedule, dependency_levels
from ...status import StatusCode
from ..math.linear_algebra import (
    factor_block,
    small_matrix_product,
    solve_block,
    solve_with_factors,
)
from .assembly import _mass_properties, eval_joint_terms, mass_path
from .motion import attachment_motion_maps, eval_motion


# Reduced precision products can turn a positive Schur complement into a
# failed pivot. Keep full precision in the requested dtype throughout the solve.
@jax.default_matmul_precision("highest")
def eval_recursive_dynamics(
    plan: layout.Dynamics,
    schedule: BlockSchedule,
    packed_params: Array,
    q: Array,
    v: Array,
    *,
    name: str,
    generalized_input: Array,
    coordinates: Array,
) -> tuple[Array, Array]:
    """Evaluate tree dynamics without materializing station Jacobians or M.

    Args:
        plan: Mass points and traversal.
        schedule: Joint and strain blocks for this traversal.
        packed_params: Packed physical fields.
        q: Configuration in storage coordinates.
        v: Generalized velocities.
        name: Mechanical query to evaluate.
        generalized_input: Prescribed acceleration or applied effort.
        coordinates: Material positions.

    Returns:
        Generalized effort or acceleration and status code.
    """
    free = q.size != v.size
    reduced = q[1:] if free else q
    mass, com, inertia, passive, valid = _mass_properties(plan, packed_params, reduced)
    armature, passive, joints_valid = eval_joint_terms(
        plan, packed_params, reduced, v, passive
    )
    valid &= joints_valid
    width = max(schedule.width, 1)
    first, stop, parents, anchors, begin, end = schedule.blocks.T
    count = len(first)
    local = np.arange(width, dtype=np.int32)
    active = local[None, :] < (stop - first)[:, None]
    indices = np.where(active, first[:, None] + local[None, :], v.size)
    seeds = jnp.eye(width, dtype=q.dtype)[np.broadcast_to(local, active.shape)[active]]
    (
        poses,
        positions,
        columns,
        omega,
        angular_bias_acceleration,
        linear_bias_acceleration,
        ok,
    ) = eval_motion(mass_path(plan), packed_params, q, v, coordinates, seeds, com)
    valid &= (
        ok
        & jnp.isfinite(packed_params).all()
        & jnp.isfinite(q).all()
        & jnp.isfinite(v).all()
        & jnp.isfinite(generalized_input).all()
    )
    rotation = poses[:, :3, :3]
    tensor = small_matrix_product(small_matrix_product(rotation, inertia), rotation.mT)
    if not v.size:
        return generalized_input, jnp.where(valid, 0, int(StatusCode.INVALID_INPUT))

    # One six-dimensional boundary plus the local coordinates. Discard
    # stationary masses attached directly to the world.
    owners = np.repeat(np.arange(count, dtype=np.int32), end - begin)
    selected = schedule.sources[:, 1] >= 0
    owners = owners[selected]
    targets, sites = schedule.sources[selected, :2].T
    angular, linear = attachment_motion_maps(
        positions, columns, anchors[owners], targets, centers=poses[sites, :3, 3]
    )
    kinetic = small_matrix_product(
        small_matrix_product(angular.mT, tensor[sites]), angular
    ) + mass[sites, None, None] * (small_matrix_product(linear.mT, linear))
    blocks = _group_sum(kinetic, owners, count)
    # Unit pivots on unused padding keep local solves independent of block width.
    diagonal = jnp.append(armature, 1)[indices]
    blocks = blocks.at[:, 6 + local, 6 + local].add(diagonal)
    levels = dependency_levels(parents)
    # A root has no incoming velocity. Give it its own anchor so the unused
    # map never reads the last block through a negative parent index.
    parent_anchors = anchors[np.where(parents < 0, np.arange(count), parents)]
    transport = jnp.concatenate(
        attachment_motion_maps(positions, columns, parent_anchors, anchors), axis=1
    )
    parents = jnp.asarray(parents)

    def pack_local_loads(vector: Array) -> Array:
        """Pack generalized loads beside empty boundary entries.

        Args:
            vector: One direction or load in velocity order.

        Returns:
            One padded row per local block.
        """
        return (
            jnp.zeros((count, 6 + width), q.dtype)
            .at[:, 6:]
            .set(jnp.append(vector, 0)[indices])
        )

    # Project bias wrenches onto boundary and local coordinates. The inward
    # pass transmits both to the parent alongside the condensed inertia.
    forward = name == "forward_dynamics"
    loads = pack_local_loads(generalized_input if forward else jnp.zeros_like(v))
    if name != "inertia_product":
        spin = (small_matrix_product(tensor, omega[..., None]))[..., 0]
        moment = (small_matrix_product(tensor, angular_bias_acceleration[..., None]))[
            ..., 0
        ] + jnp.cross(omega, spin)
        force = mass[:, None] * (linear_bias_acceleration - packed_params[:3])
        projected_loads = (
            small_matrix_product(angular.mT, moment[sites, :, None])
            + small_matrix_product(linear.mT, force[sites, :, None])
        )[..., 0]
        loads -= _group_sum(projected_loads, owners, count)
        loads -= pack_local_loads(passive)

    def recover_accelerations(
        factors: Array, attachment_maps: Array, solved: Array
    ) -> Array:
        """Recover local accelerations in parent order.

        Args:
            factors: Matrices containing the solved coupling maps.
            attachment_maps: Parent attachment transforms.
            solved: Condensed and solved right hand sides.

        Returns:
            Unpadded accelerations in velocity order.
        """

        def advance(i: int, values: Array) -> Array:
            """Substitute the parent's acceleration into the current block.

            Args:
                i: Block index.
                values: Solved boundary and local accelerations.

            Returns:
                Updated acceleration rows.
            """
            base = jnp.where(
                parents[i] >= 0, attachment_maps[i] @ values[parents[i]], 0
            )
            acceleration = solved[i, 6:] - factors[i, 6:, :6] @ base
            return values.at[i].set(jnp.concatenate((base, acceleration)))

        result = jax.lax.fori_loop(0, count, advance, jnp.zeros_like(solved))
        return result[:, 6:].reshape(-1)[np.flatnonzero(active)]

    def eliminate_blocks(
        matrices: Array, attachment_maps: Array, forces: Array
    ) -> tuple[Array, Array]:
        """Combine elimination and load condensation in one inward pass.

        Args:
            matrices: Original kinetic blocks.
            attachment_maps: Parent attachment transforms.
            forces: Boundary and local loads.

        Returns:
            Generalized acceleration and reusable Cholesky and coupling blocks.
        """

        condense_block = partial(
            _condense, combine_projections=plan.path.motion_groups is not None
        )
        if len(levels) < count:
            return _solve_levels(
                matrices,
                attachment_maps,
                forces,
                schedule.blocks[:, 2],
                levels,
                active,
                condense_block,
            )

        def eliminate(step: int, carry: tuple[Array, Array]) -> tuple[Array, Array]:
            """Eliminate a local block after incorporating child contributions.

            Args:
                step: Index from the tip.
                carry: Partial kinetic blocks and net loads.

            Returns:
                Updated matrices and forces including the parent contribution.
            """
            table, rhs = carry
            i = count - 1 - step
            matrix = table[i]
            load = rhs[i]
            lower, solved, projected, net = condense_block(
                matrix, attachment_maps[i], load
            )
            table = table.at[i, 6:, 6:].set(lower).at[i, 6:, :6].set(solved[:, :6])
            rhs = rhs.at[i, 6:].set(solved[:, 6])
            dest = jnp.where(parents[i] < 0, count, parents[i])
            return (
                table.at[dest].add(projected, mode="drop"),
                rhs.at[dest].add(net, mode="drop"),
            )

        factors, solved = jax.lax.fori_loop(0, count, eliminate, (matrices, forces))
        return recover_accelerations(factors, attachment_maps, solved), factors

    def effort_residual(
        matrices: Array, attachment_maps: Array, forces: Array, direction: Array
    ) -> Array:
        """Evaluate inertial effort minus applied loads.

        Args:
            matrices: Local kinetic forms before elimination.
            attachment_maps: Parent attachment transforms.
            forces: Local loads including boundary contributions.
            direction: Acceleration in velocity order.

        Returns:
            Generalized force residual in velocity order.
        """

        def propagate(i: int, values: Array) -> Array:
            """Evaluate the incoming motion of one block.

            Args:
                i: Index in parent order.
                values: Boundary and local motion directions.

            Returns:
                Motion rows including the current boundary.
            """
            base = jnp.where(
                parents[i] >= 0, attachment_maps[i] @ values[parents[i]], 0
            )
            return values.at[i, :6].set(base)

        def project(step: int, values: Array) -> Array:
            """Accumulate the transpose action at a child attachment.

            Args:
                step: Index from the tip.
                values: Accumulated spatial and local efforts.

            Returns:
                Efforts with the current boundary projected into its parent.
            """
            i = count - 1 - step
            dest = jnp.where(parents[i] < 0, count, parents[i])
            return values.at[dest].add(
                attachment_maps[i].T @ values[i, :6], mode="drop"
            )

        motions = jax.lax.fori_loop(0, count, propagate, pack_local_loads(direction))
        loads = jnp.einsum("ijk,ik->ij", matrices, motions) - forces
        result = jax.lax.fori_loop(0, count, project, loads)
        return result[:, 6:].reshape(-1)[np.flatnonzero(active)]

    def solve_with_saved_factors(
        reduced: Array, attachment_maps: Array, force: Array
    ) -> Array:
        """Solve for a new load with the retained local factors.

        Args:
            reduced: Previously computed factors.
            attachment_maps: Parent attachment transforms.
            force: Generalized force in velocity order.

        Returns:
            Accelerations in velocity order.
        """
        loads = pack_local_loads(force)

        def condense(step: int, values: Array) -> Array:
            """Transfer a child load to its parent boundary.

            Args:
                step: Index from the tip.
                values: Boundary and local loads.

            Returns:
                Updated loads and solved local right hand side.
            """
            i = count - 1 - step
            load = values[i]
            solved = solve_block(reduced[i, 6:, 6:], load[6:])
            boundary_load = load[:6] - reduced[i, 6:, :6].T @ load[6:]
            dest = jnp.where(parents[i] < 0, count, parents[i])
            return (
                values.at[i, 6:]
                .set(solved)
                .at[dest]
                .add(attachment_maps[i].T @ boundary_load, mode="drop")
            )

        loads = jax.lax.fori_loop(0, count, condense, loads)

        return recover_accelerations(reduced, attachment_maps, loads)

    if forward:
        value = solve_with_factors(
            eliminate_blocks,
            solve_with_saved_factors,
            effort_residual,
            blocks,
            transport,
            loads,
        )
    else:
        value = effort_residual(blocks, transport, loads, generalized_input)
    singular = forward & ~jnp.isfinite(value).all()
    code = jnp.where(
        valid & (singular | jnp.isfinite(value).all()),
        jnp.where(singular, int(StatusCode.SINGULAR), 0),
        int(StatusCode.INVALID_INPUT),
    )
    return jnp.where(code == 0, value, jnp.nan), code


def _group_sum(values: Array, owners: np.ndarray, count: int) -> Array:
    """Reduce equal contiguous groups directly and retain irregular ownership.

    Args:
        values: Site or child contributions in traversal order.
        owners: Destination of each contribution.
        count: Number of receiving blocks, including empty groups.

    Returns:
        Summed contributions in block order.
    """
    width, remainder = divmod(len(owners), count)
    if not remainder and np.array_equal(owners, np.repeat(np.arange(count), width)):
        return values.reshape(count, width, *values.shape[1:]).sum(axis=1)
    return jax.ops.segment_sum(values, jnp.asarray(owners), num_segments=count)


def _condense(
    matrix: Array, attachment_map: Array, load: Array, *, combine_projections: bool
) -> tuple[Array, Array, Array, Array]:
    """Eliminate a block and project its boundary terms into its parent.

    Args:
        matrix: Local kinetic form including six incoming directions.
        attachment_map: Map from parent coordinates to the incoming motion.
        load: Local force and boundary load.
        combine_projections: Contract all seven solved columns together.

    Returns:
        Cholesky factor, solved coupling and load, projected inertia and load.
    """
    # The two coupling blocks must remain exact transposes. Otherwise the
    # Schur complement amplifies their roundoff mismatch down long chains.
    coupling = matrix[6:, :6]
    lower = factor_block(matrix[6:, 6:])
    solved = solve_block(lower, jnp.column_stack((coupling, load[6:])))
    if combine_projections:
        update = small_matrix_product(coupling.T, solved)
        condensed = matrix[:6, :6] - update[:, :6]
        net = load[:6] - update[:, 6]
    else:
        condensed = matrix[:6, :6] - coupling.T @ solved[:, :6]
        net = load[:6] - coupling.T @ solved[:, 6]
    return (
        lower,
        solved,
        attachment_map.T @ condensed @ attachment_map,
        attachment_map.T @ net,
    )


_CondenseBlock = Callable[[Array, Array, Array], tuple[Array, Array, Array, Array]]


def _solve_levels(
    matrices: Array,
    attachment_maps: Array,
    forces: Array,
    parents: np.ndarray,
    levels: tuple[np.ndarray, ...],
    active: np.ndarray,
    condense_block: _CondenseBlock,
) -> tuple[Array, Array]:
    """Batch independent eliminations and substitutions at each tree depth.

    Args:
        matrices: Local inertia blocks in coordinate order.
        attachment_maps: Motion maps at the actual child attachments.
        forces: Boundary and local loads.
        parents: Parent block indices, negative for roots.
        levels: Independent block indices from root to leaves.
        active: Mask of real coordinates in padded blocks.
        condense_block: Local elimination with the selected projection order.

    Returns:
        Accelerations in velocity order and factors for implicit derivatives.
    """
    # A parent may have no children, or children at different material frames.
    owners = [
        np.searchsorted(levels[i - 1], parents[level])
        for i, level in enumerate(levels)
        if i
    ]
    # Keep changes in width outside scans. In a run of equally wide levels,
    # only a fork paired with a terminating branch needs a reduction.
    runs = []
    start = 0
    for width, group in groupby(levels, key=len):
        rows = np.stack(list(group))
        stop = start + len(rows)
        offsets = np.asarray(owners[start : stop - 1], dtype=np.int32).reshape(
            -1, width
        )
        runs.append((start, stop, rows, offsets))
        start = stop

    factors = []
    solutions = []
    projected = loads = None
    for _, stop, rows, offsets in reversed(runs):
        indices = rows[-1]
        matrix, rhs = matrices[indices], forces[indices]
        if projected is not None and loads is not None:
            matrix += _group_sum(projected, owners[stop - 1], len(indices))
            rhs += _group_sum(loads, owners[stop - 1], len(indices))
        lower, solved, projected, loads = jax.vmap(condense_block)(
            matrix, attachment_maps[indices], rhs
        )
        factor = jnp.concatenate((solved[:, :, :6], lower), axis=2)
        if len(rows) == 1:
            factors.append(factor)
            solutions.append(solved[None])
            continue

        (projected, loads), (previous_factors, previous_solutions) = _condense_run(
            matrices,
            attachment_maps,
            forces,
            rows[:-1],
            offsets,
            projected,
            loads,
            condense_block,
        )
        factors.append(
            jnp.concatenate((previous_factors.reshape(-1, *factor.shape[1:]), factor))
        )
        solutions.append(jnp.concatenate((previous_solutions, solved[None])))

    motions = []
    last = None
    for (start, _, rows, offsets), solved in zip(
        runs, reversed(solutions), strict=True
    ):
        indices = rows[0]
        if last is None:
            base = jnp.zeros((len(indices), 6), dtype=solved.dtype)
        else:
            parent = last[owners[start - 1]]
            base = (attachment_maps[indices] @ parent[..., None])[..., 0]
        first = _recover_level(base, solved[0])
        last = first
        motions.append(first)
        if len(rows) > 1:
            last, rest = jax.lax.scan(
                _recover_next, first, (attachment_maps[rows[1:]], offsets, solved[1:])
            )
            motions.append(rest.reshape(-1, first.shape[-1]))
    order = np.argsort(np.concatenate(levels))
    acceleration = jnp.concatenate(motions)[order, 6:].reshape(-1)[
        np.flatnonzero(active)
    ]
    return acceleration, matrices.at[:, 6:, :].set(
        jnp.concatenate(factors[::-1])[order]
    )


def _condense_run(
    matrices: Array,
    attachment_maps: Array,
    forces: Array,
    rows: np.ndarray,
    offsets: np.ndarray,
    projected: Array,
    loads: Array,
    condense_block: _CondenseBlock,
) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
    """Scan inward across consecutive levels of equal width.

    Args:
        matrices: Local kinetic forms.
        attachment_maps: Parent attachment transforms.
        forces: Uncondensed loads.
        rows: Block indices by depth, excluding the deepest level.
        offsets: Parent position of each child within its preceding level.
        projected: Inertia contributions from the deepest level.
        loads: Corresponding load contributions.
        condense_block: Local elimination with the selected projection order.

    Returns:
        Parent contributions and retained factors and solutions in depth order.
    """
    width = rows.shape[1]
    independent = np.all(offsets == np.arange(width))

    def inward(
        carry: tuple[Array, Array], inputs: tuple[Array, Array, Array, Array]
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        """Reduce children and eliminate one level.

        Args:
            carry: Child inertias and loads.
            inputs: Local matrices, attachment maps, loads and parent offsets.

        Returns:
            Condensed contributions and local factors and solutions.
        """
        matrix, attachment_map, force, parents = inputs
        inertia, load = carry
        if not independent:
            inertia = jax.ops.segment_sum(inertia, parents, num_segments=width)
            load = jax.ops.segment_sum(load, parents, num_segments=width)
        lower, solved, inertia, load = jax.vmap(condense_block)(
            matrix + inertia, attachment_map, force + load
        )
        factor = jnp.concatenate((solved[:, :, :6], lower), axis=2)
        return (inertia, load), (factor, solved)

    return jax.lax.scan(
        inward,
        (projected, loads),
        (matrices[rows], attachment_maps[rows], forces[rows], offsets),
        reverse=True,
    )


def _recover_level(base: Array, solved: Array) -> Array:
    """Substitute incoming accelerations at one depth.

    Args:
        base: Incoming boundary accelerations.
        solved: Solved coupling and load columns.

    Returns:
        Boundary and local accelerations for each block.
    """
    acceleration = solved[:, :, 6] - (solved[:, :, :6] @ base[..., None])[..., 0]
    return jnp.concatenate((base, acceleration), axis=1)


def _recover_next(
    parent: Array, inputs: tuple[Array, Array, Array]
) -> tuple[Array, Array]:
    """Propagate one level along a run of equal widths.

    Args:
        parent: Boundary and local accelerations at the preceding depth.
        inputs: Attachment maps, parent offsets and solved columns.

    Returns:
        Child accelerations as carry and scan output.
    """
    attachment_maps, offsets, solved = inputs
    base = (attachment_maps @ parent[offsets, :, None])[..., 0]
    result = _recover_level(base, solved)
    return result, result
