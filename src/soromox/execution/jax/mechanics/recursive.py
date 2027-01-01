"""Assemble and eliminate local inertia and effort blocks in tree order."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import layout
from ...mechanics.blocks import BlockSchedule
from ...mechanics.coordinate_impedance import CoordinateImpedanceDecomposition
from ...mechanics.scheduling import LevelSchedule
from ...status import StatusCode
from ..math.linear_algebra import (
    factor_and_solve_block,
    small_matrix_product,
    solve_block,
    solve_with_factors,
)
from .coordinate_impedance import solve_with_coordinate_impedance
from .dense import solve_composite_inertia
from .inertia import (
    RecursiveInertia,
    project_planar_inertia,
    project_planar_wrench,
    project_spatial_inertia,
    project_spatial_inertia_components,
    project_spatial_wrench,
)
from .mechanical_properties import mechanical_properties
from .motion import attachment_motion_maps, eval_motion, planar_attachment_map


# Reduced precision products can turn a positive Schur complement into a
# failed pivot. Keep full precision in the requested dtype throughout the solve.
@jax.default_matmul_precision("highest")
def eval_recursive_dynamics(
    dynamics_layout: layout.DynamicsLayout,
    block_schedule: BlockSchedule,
    packed_params: Array,
    q: Array,
    v: Array,
    *,
    name: str,
    assemble_composite_inertia: bool = False,
    generalized_input: Array,
    reference_abscissas: Array,
    solve_additional_loads: Array | None = None,
    physical_inertia: RecursiveInertia | None = None,
    retain_inertia: bool = False,
    dt: float = 0.0,
    impedance_decomposition: CoordinateImpedanceDecomposition | None = None,
) -> tuple[Array | tuple[Array, RecursiveInertia], Array]:
    """Evaluate tree dynamics from local kinetic blocks and net loads.

    Args:
        dynamics_layout: Mass points and traversal.
        block_schedule: Joint and strain blocks for this traversal.
        packed_params: Packed physical fields.
        q: Configuration in storage coordinates.
        v: Generalized velocities.
        name: Mechanical query to evaluate.
        assemble_composite_inertia: Assemble the dense matrix of a uniform chain before solving.
        generalized_input: Prescribed acceleration or effort with optional extra load rows.
        reference_abscissas: Reference endpoints in meters or link fractions.
        solve_additional_loads: Solve columns after the first when true or None. False returns zeros for those columns.
        physical_inertia: Physical blocks and motion columns at this configuration.
        retain_inertia: Return physical blocks and columns with the response.
        dt: Implicit passive interval in seconds, or zero.
        impedance_decomposition: Nonlocal impedance directions or None for independent blocks.

    Returns:
        Generalized effort or acceleration and status code. When requested,
        pair the response with its physical blocks and motion columns before elimination.
    """
    compute_bias = name not in ("inertia_product", "inertia_response")
    uses_quaternion_base = q.size != v.size
    aligned_q = q[1:] if uses_quaternion_base else q
    max_block_dofs = max(block_schedule.width, 1)
    first, stop, parents, anchors, begin, end = block_schedule.blocks.T
    count = len(first)
    local = np.arange(max_block_dofs, dtype=np.int32)
    active = local[None, :] < (stop - first)[:, None]
    indices = np.where(active, first[:, None] + local[None, :], v.size)
    velocity_directions = (
        jnp.eye(max_block_dofs, dtype=q.dtype)[block_schedule.local_columns]
        if dt
        else None
    )
    (
        mass,
        com,
        inertia,
        passive_force,
        joint_armature,
        valid,
        effective_inertia_correction,
    ) = mechanical_properties(
        dynamics_layout, packed_params, aligned_q, v, dt, velocity_directions
    )
    (
        poses,
        positions,
        columns,
        omega,
        angular_bias_acceleration,
        linear_bias_acceleration,
        ok,
    ) = eval_motion(
        dynamics_layout.mass_traversal,
        packed_params,
        q,
        v,
        reference_abscissas,
        velocity_directions=None,
        com=com,
        compute_bias=compute_bias,
        block_schedule=block_schedule,
        retained_columns=None if physical_inertia is None else physical_inertia.columns,
    )
    valid &= (
        ok
        & jnp.isfinite(packed_params).all()
        & jnp.isfinite(q).all()
        & jnp.isfinite(v).all()
        & jnp.isfinite(generalized_input).all()
    )
    multiple = generalized_input.ndim == 2
    if not v.size:
        return generalized_input.T, jnp.where(valid, 0, int(StatusCode.INVALID_INPUT))

    # A collection of root blocks has no incoming motion. A planar child
    # inherits rotation about z and translation along x and y only.
    planar = dynamics_layout.supports_planar_inertia
    boundary_width = 3 if planar else 6
    if not np.any(parents >= 0):
        boundary_width = 0
    # Discard stationary masses attached directly to the world.
    owners = np.repeat(np.arange(count, dtype=np.int32), end - begin)
    selected = block_schedule.sources[:, 1] >= 0
    owners = owners[selected]
    targets, sites = block_schedule.sources[selected, :2].T
    # Each block owns a contiguous run of sites. Equal runs can be
    # contracted in one batched operation without a matrix for each site.
    site_counts = np.bincount(owners, minlength=count)
    uniform_site_counts = bool(np.all(site_counts == site_counts[0]))
    if planar:
        num_groups = count if uniform_site_counts else len(sites)
        sites_per_group = int(site_counts[0]) if uniform_site_counts else 1
        maps = planar_attachment_map(
            positions,
            columns,
            anchors[owners],
            targets,
            centers=poses[sites],
            incoming=bool(boundary_width),
        )
        num_columns = maps.shape[-1]
        angular_z = maps[:, 0].reshape(num_groups, sites_per_group, num_columns)
        linear_xy = maps[:, 1:].reshape(num_groups, sites_per_group, 2, num_columns)
        inertia_zz = inertia[sites, 2, 2].reshape(num_groups, sites_per_group)
        site_mass = mass[sites].reshape(num_groups, sites_per_group)
    else:
        angular, linear = attachment_motion_maps(
            positions, columns, anchors[owners], targets, centers=poses[sites, :3, 3]
        )
        if not boundary_width:
            angular, linear = angular[:, :, 6:], linear[:, :, 6:]
        rotation = poses[:, :3, :3]
        tensor = small_matrix_product(
            small_matrix_product(rotation, inertia), rotation.mT
        )
    if physical_inertia is not None:
        blocks = physical_inertia.blocks
    else:
        if planar:
            kinetic = jax.vmap(project_planar_inertia)(
                angular_z, linear_xy, inertia_zz, site_mass
            )
            blocks = (
                kinetic if uniform_site_counts else _group_sum(kinetic, owners, count)
            )
        elif uniform_site_counts and q.dtype == jnp.float64:
            # Retain the original ordered reductions in single precision.
            sites_per_block = int(site_counts[0])
            tensors = tensor[sites].reshape(count, sites_per_block, 3, 3)
            masses = mass[sites].reshape(count, sites_per_block)
            shape = (count, sites_per_block, 3, angular.shape[-1])

            def combined(angular_map: Array, linear_map: Array) -> Array:
                """Project angular and translational motion in one reduction.

                Args:
                    angular_map: Grouped angular velocity columns.
                    linear_map: Grouped center velocity columns.

                Returns:
                    Local kinetic matrices in block order.
                """
                maps = jnp.concatenate((angular_map, linear_map), axis=2)
                return jax.vmap(project_spatial_inertia)(maps, tensors, masses)

            angular_map, linear_map = angular.reshape(shape), linear.reshape(shape)
            if boundary_width:
                blocks = combined(angular_map, linear_map)
            else:
                # On GPU, keeping root maps separate avoids a large temporary
                # for the combined contraction. CPU benefits from one reduction.
                blocks = jax.lax.platform_dependent(
                    angular_map,
                    linear_map,
                    cpu=combined,
                    default=lambda a, b: jax.vmap(project_spatial_inertia_components)(
                        a, b, tensors, masses
                    ),
                )
        else:
            kinetic = small_matrix_product(
                small_matrix_product(angular.mT, tensor[sites]), angular
            ) + mass[sites, None, None] * small_matrix_product(linear.mT, linear)
            blocks = _group_sum(kinetic, owners, count)
        # Unit pivots on unused padding keep local solves independent of block width.
        diagonal = jnp.append(joint_armature, 1)[indices]
        blocks = blocks.at[:, boundary_width + local, boundary_width + local].add(
            diagonal
        )
    physical_blocks = blocks
    if effective_inertia_correction is not None:
        local_inertia_correction = jnp.pad(
            effective_inertia_correction, ((0, 1), (0, 0))
        )[indices]
        blocks = blocks.at[:, boundary_width:, boundary_width:].add(
            local_inertia_correction
        )
    levels = block_schedule.levels
    active_indices = np.flatnonzero(active)
    # A root has no incoming velocity. Give it its own anchor so the unused
    # map never reads the last block through a negative parent index.
    parent_anchors = anchors[np.where(parents < 0, np.arange(count), parents)]
    if not boundary_width:
        transport = jnp.zeros((count, 0, columns.shape[-1]), dtype=q.dtype)
    elif planar:
        transport = planar_attachment_map(positions, columns, parent_anchors, anchors)
    else:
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
        return jnp.pad(jnp.append(vector, 0)[indices], ((0, 0), (boundary_width, 0)))

    # Project bias wrenches onto boundary and local coordinates. The inward
    # pass transmits both to the parent alongside the condensed inertia.
    forward = name in ("forward_dynamics", "inertia_response")
    effort = generalized_input[0] if multiple else generalized_input
    extra_loads = generalized_input[1:] if multiple else None
    loads = pack_local_loads(effort if forward else jnp.zeros_like(v))
    if compute_bias:
        if planar:
            # Rotation about z leaves Izz invariant. The gyroscopic term has
            # no z component, including for non-diagonal center inertias.
            moment_z = inertia_zz * angular_bias_acceleration[sites, 0].reshape(
                num_groups, sites_per_group
            )
            force_xy = site_mass[..., None] * (
                linear_bias_acceleration[sites, :2] - packed_params[:2]
            ).reshape(num_groups, sites_per_group, 2)
            projected_loads = jax.vmap(project_planar_wrench)(
                angular_z, linear_xy, moment_z, force_xy
            )
            loads -= (
                projected_loads
                if uniform_site_counts
                else _group_sum(projected_loads, owners, count)
            )
        else:
            spin = (small_matrix_product(tensor, omega[..., None]))[..., 0]
            moment = (
                small_matrix_product(tensor, angular_bias_acceleration[..., None])
            )[..., 0] + jnp.cross(omega, spin)
            force = mass[:, None] * (linear_bias_acceleration - packed_params[:3])
            if uniform_site_counts and q.dtype == jnp.float64:
                shape = (count, int(site_counts[0]), 3, angular.shape[-1])
                loads -= jax.vmap(project_spatial_wrench)(
                    angular.reshape(shape),
                    linear.reshape(shape),
                    moment[sites].reshape(shape[:-1]),
                    force[sites].reshape(shape[:-1]),
                )
            else:
                projected_loads = (
                    small_matrix_product(angular.mT, moment[sites, :, None])
                    + small_matrix_product(linear.mT, force[sites, :, None])
                )[..., 0]
                loads -= _group_sum(projected_loads, owners, count)
        loads -= pack_local_loads(passive_force)

    if assemble_composite_inertia:
        solution, singular = solve_composite_inertia(
            blocks, loads, transport, extra_loads, solve_additional_loads
        )
        code = jnp.where(singular, int(StatusCode.SINGULAR), 0)
        code = jnp.where(
            valid & (singular | jnp.isfinite(solution).all()),
            code,
            int(StatusCode.INVALID_INPUT),
        )
        return jnp.where(code == 0, solution, jnp.nan), code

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
            acceleration = (
                solved[i, boundary_width:] - factors[i, :, :boundary_width] @ base
            )
            return values.at[i].set(jnp.concatenate((base, acceleration)))

        result = jax.lax.fori_loop(0, count, advance, jnp.zeros_like(solved))
        return result[:, boundary_width:].reshape(-1)[active_indices]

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

        if levels is not None:
            lower, solved = _inward_levels(
                levels, _eliminate, (matrices, forces), (attachment_maps,)
            )
            values = _outward_levels(
                levels,
                attachment_maps,
                solved[:, :, boundary_width],
                solved[:, :, :boundary_width],
            )
            factors = jnp.concatenate((solved[:, :, :boundary_width], lower), axis=2)
            return values[:, boundary_width:].reshape(-1)[active_indices], factors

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
            lower, solved, projected, net = _condense(matrix, attachment_maps[i], load)
            table = (
                table.at[i, boundary_width:, boundary_width:]
                .set(lower)
                .at[i, boundary_width:, :boundary_width]
                .set(solved[:, :boundary_width])
            )
            rhs = rhs.at[i, boundary_width:].set(solved[:, boundary_width])
            dest = jnp.where(parents[i] < 0, count, parents[i])
            return (
                table.at[dest].add(projected, mode="drop"),
                rhs.at[dest].add(net, mode="drop"),
            )

        factors, solved = jax.lax.fori_loop(0, count, eliminate, (matrices, forces))
        factors = factors[:, boundary_width:, :]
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

        if levels is not None:
            motions = _outward_levels(
                levels, attachment_maps, jnp.append(direction, 0)[indices]
            )
            loads = jnp.einsum("ijk,ik->ij", matrices, motions) - forces
            (efforts,) = _inward_levels(levels, _project, (loads,), (attachment_maps,))
            return efforts.reshape(-1)[active_indices]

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
            return values.at[i, :boundary_width].set(base)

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
                attachment_maps[i].T @ values[i, :boundary_width], mode="drop"
            )

        motions = jax.lax.fori_loop(0, count, propagate, pack_local_loads(direction))
        loads = jnp.einsum("ijk,ik->ij", matrices, motions) - forces
        result = jax.lax.fori_loop(0, count, project, loads)
        return result[:, boundary_width:].reshape(-1)[active_indices]

    def solve_with_saved_factors(
        recursive_factors: Array, attachment_maps: Array, force: Array
    ) -> Array:
        """Solve for a new load with the retained local factors.

        Args:
            recursive_factors: Previously computed factors.
            attachment_maps: Parent attachment transforms.
            force: Generalized force in velocity order.

        Returns:
            Accelerations in velocity order.
        """
        loads = pack_local_loads(force)

        if levels is not None:
            # The solved coupling transmits each load without a triangular
            # solve. Once all right hand sides are known, solve every block
            # in one batch, including blocks at different depths.
            (rhs,) = _inward_levels(
                levels,
                _transfer_load,
                (loads,),
                (attachment_maps, recursive_factors[:, :, :boundary_width]),
            )
            solved = jax.vmap(solve_block)(
                recursive_factors[:, :, boundary_width:], rhs
            )
            values = _outward_levels(
                levels,
                attachment_maps,
                solved,
                recursive_factors[:, :, :boundary_width],
            )
            return values[:, boundary_width:].reshape(-1)[active_indices]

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
            (projected,), (rhs,) = _transfer_load(
                load, attachment_maps[i], recursive_factors[i, :, :boundary_width]
            )
            solved = solve_block(recursive_factors[i, :, boundary_width:], rhs)
            dest = jnp.where(parents[i] < 0, count, parents[i])
            return (
                values.at[i, boundary_width:]
                .set(solved)
                .at[dest]
                .add(projected, mode="drop")
            )

        loads = jax.lax.fori_loop(0, count, condense, loads)

        return recover_accelerations(recursive_factors, attachment_maps, loads)

    if forward and impedance_decomposition is not None:
        impedance_factor = jnp.asarray(
            impedance_decomposition.impedance_factor, dtype=q.dtype
        )
        projected_load = (
            jnp.asarray(impedance_decomposition.projected_preload, dtype=q.dtype)
            - jnp.asarray(
                impedance_decomposition.projected_spring_coefficients, dtype=q.dtype
            )
            @ aligned_q
            - impedance_factor @ v / dt
        )
        value = solve_with_coordinate_impedance(
            eliminate_blocks,
            solve_with_saved_factors,
            effort_residual,
            blocks,
            transport,
            loads,
            impedance_factor,
            projected_load,
            extra_loads,
            solve_additional_loads,
        )
    elif forward:
        value = solve_with_factors(
            eliminate_blocks,
            solve_with_saved_factors,
            effort_residual,
            blocks,
            transport,
            loads,
            extra_loads,
            solve_additional_loads,
        )
    else:
        value = effort_residual(blocks, transport, loads, generalized_input)
    singular = forward & ~jnp.isfinite(value).all()
    code = jnp.where(
        valid & (singular | jnp.isfinite(value).all()),
        jnp.where(singular, int(StatusCode.SINGULAR), 0),
        int(StatusCode.INVALID_INPUT),
    )
    value = jnp.where(code == 0, value, jnp.nan)
    return (
        (value, RecursiveInertia(physical_blocks, columns)) if retain_inertia else value
    ), code


def _group_sum(values: Array, owners: np.ndarray, count: int) -> Array:
    """Reduce equal contiguous groups directly and retain irregular ownership.

    Args:
        values: Site or child contributions in traversal order.
        owners: Destination of each contribution.
        count: Number of receiving blocks, including empty groups.

    Returns:
        Summed contributions in block order.
    """
    # A moving root can own no mass sites. Reduce the populated blocks
    # before placing them so identical worlds avoid unordered atomic sums.
    if not len(owners):
        return jnp.zeros((count, *values.shape[1:]), values.dtype)
    populated, sizes = np.unique(owners, return_counts=True)
    if np.all(sizes == sizes[0]) and np.all(np.diff(owners) >= 0):
        sums = values.reshape(len(populated), sizes[0], *values.shape[1:]).sum(axis=1)
        if len(populated) == count:
            return sums
        return (
            jnp.zeros((count, *values.shape[1:]), values.dtype).at[populated].set(sums)
        )
    return jax.ops.segment_sum(values, jnp.asarray(owners), num_segments=count)


def _condense(
    matrix: Array, attachment_map: Array, load: Array
) -> tuple[Array, Array, Array, Array]:
    """Eliminate a block and project its boundary terms into its parent.

    Args:
        matrix: Local kinetic form including the incoming motion directions.
        attachment_map: Map from parent coordinates to the incoming motion.
        load: Local force and boundary load.

    Returns:
        Cholesky factor, solved coupling and load, projected inertia and load.
    """
    # The two coupling blocks must remain exact transposes. Otherwise the
    # Schur complement amplifies their roundoff mismatch down long chains.
    boundary_width = attachment_map.shape[0]
    inertia_coupling_columns = matrix[boundary_width:, :boundary_width]
    lower, forward, solved = factor_and_solve_block(
        matrix[boundary_width:, boundary_width:],
        jnp.column_stack((inertia_coupling_columns, load[boundary_width:])),
    )
    # Form the Schur update as a Gram matrix. Sharing the forward substitution
    # keeps both sides symmetric despite roundoff in the backward solve.
    update = small_matrix_product(forward[:, :boundary_width].T, forward)
    condensed = matrix[:boundary_width, :boundary_width] - update[:, :boundary_width]
    net = load[:boundary_width] - update[:, boundary_width]
    return (
        lower,
        solved,
        attachment_map.T @ condensed @ attachment_map,
        attachment_map.T @ net,
    )


_Columns = tuple[Array, ...]


def _eliminate(
    matrix: Array, load: Array, attachment: Array
) -> tuple[_Columns, _Columns]:
    """Condense one block during the inward factorization.

    Args:
        matrix: Inertia including child contributions.
        load: Generalized and incoming boundary forces.
        attachment: Parent to child motion map.

    Returns:
        Contributions to the parent and the factors and solutions for this block.
    """
    lower, solved, inertia, force = _condense(matrix, attachment, load)
    return (inertia, force), (lower, solved)


def _project(load: Array, attachment: Array) -> tuple[_Columns, _Columns]:
    """Project a residual wrench into the parent.

    Args:
        load: Residual including child contributions.
        attachment: Parent to child motion map.

    Returns:
        Transmitted load and the local generalized effort.
    """
    boundary_width = attachment.shape[0]
    return (attachment.T @ load[:boundary_width],), (load[boundary_width:],)


def _transfer_load(
    load: Array, attachment: Array, inertia_coupling_columns: Array
) -> tuple[_Columns, _Columns]:
    """Condense a new load with saved factors.

    Args:
        load: Local and incoming forces including child contributions.
        attachment: Parent to child motion map.
        inertia_coupling_columns: Saved solution for the incoming boundary directions.

    Returns:
        Transmitted load and the local right hand side.
    """
    boundary_width = attachment.shape[0]
    boundary = (
        load[:boundary_width] - inertia_coupling_columns.T @ load[boundary_width:]
    )
    return (attachment.T @ boundary,), (load[boundary_width:],)


def _selection(indices: np.ndarray) -> slice | np.ndarray:
    """Use a view for contiguous blocks and a gather for irregular branches.

    Args:
        indices: Nonempty storage indices for a level or a permutation.

    Returns:
        Equivalent static slice or the original row indices.
    """
    if np.all(np.diff(indices) == 1):
        return slice(int(indices[0]), int(indices[-1]) + 1)
    return indices


def _inward_levels(
    level_schedule: LevelSchedule,
    operation: Callable[..., tuple[_Columns, _Columns]],
    terms: _Columns,
    operands: _Columns,
) -> _Columns:
    """Reduce contributions from children before processing each parent.

    Args:
        level_schedule: Block levels in root to leaf order.
        operation: Single block calculation returning parent contributions and local results.
        terms: Block quantities that receive additive child contributions.
        operands: Remaining inputs such as transforms and retained factors.

    Returns:
        Local results in block storage order.
    """
    step = jax.vmap(operation)
    results = []
    contributions = ()
    owners = None
    for run in reversed(level_schedule.runs):
        rows = run.nodes
        width = rows.shape[1]
        last = _selection(rows[-1])
        data = tuple(x[last] for x in terms)
        if owners is not None:
            data = tuple(
                x + _group_sum(y, owners, width)
                for x, y in zip(data, contributions, strict=True)
            )
        contributions, output = step(*data, *(x[last] for x in operands))
        owners = run.parent_indices[0]
        results.append(output)
        if len(rows) > 1:
            contributions, previous = _scan_inward(
                step,
                run.parent_indices[1:],
                contributions,
                tuple(x[rows[:-1]] for x in terms),
                tuple(x[rows[:-1]] for x in operands),
            )
            results.append(tuple(x.reshape(-1, *x.shape[2:]) for x in previous))
    order = _selection(level_schedule.order)
    return tuple(
        jnp.concatenate(values)[order]
        for values in zip(*reversed(results), strict=True)
    )


def _scan_inward(
    step: Callable[..., tuple[_Columns, _Columns]],
    offsets: np.ndarray,
    contributions: _Columns,
    terms: _Columns,
    operands: _Columns,
) -> tuple[_Columns, _Columns]:
    """Scan the remaining levels of a run after the deepest level.

    Args:
        step: Batched block operation.
        offsets: Child to parent positions in the preceding level.
        contributions: Contributions from the deepest level.
        terms: Additive terms by level and block.
        operands: Other inputs by level and block.

    Returns:
        Parent contributions and results in increasing depth order.
    """
    width = offsets.shape[1]
    independent = np.all(offsets == np.arange(width))

    def inward(
        carry: _Columns, inputs: tuple[Array, _Columns, _Columns]
    ) -> tuple[_Columns, _Columns]:
        """Advance one depth toward the roots.

        Args:
            carry: Contributions of the deeper level.
            inputs: Parent offsets, additive terms and remaining operands.

        Returns:
            New contributions and local results.
        """
        parents, local, args = inputs
        if not independent:
            carry = tuple(
                jax.ops.segment_sum(x, parents, num_segments=width) for x in carry
            )
        return step(*(x + y for x, y in zip(local, carry, strict=True)), *args)

    return jax.lax.scan(inward, contributions, (offsets, terms, operands), reverse=True)


def _outward_levels(
    level_schedule: LevelSchedule,
    maps: Array,
    local: Array,
    inertia_coupling_columns: Array | None = None,
) -> Array:
    """Propagate prescribed directions or recover solved accelerations.

    Args:
        level_schedule: Block levels in root to leaf order.
        maps: Incoming motion maps.
        local: Prescribed directions or solved local right hand sides.
        inertia_coupling_columns: Solved boundary coupling for substitution, omitted for prescribed motion.

    Returns:
        Boundary and local motion in block order.
    """

    def advance(parent: Array, inputs: _Columns) -> tuple[Array, Array]:
        """Transport parent motion and optionally substitute the local solution.

        Args:
            parent: Boundary and local motion of the preceding level.
            inputs: Parent indices, motion maps, local values and optional coupling.

        Returns:
            Child motion as the carry and the output.
        """
        offsets, transforms, values, *blocks = inputs
        base = (transforms @ parent[offsets, :, None])[..., 0]
        if blocks:
            values = values - (blocks[0] @ base[..., None])[..., 0]
        result = jnp.concatenate((base, values), axis=1)
        return result, result

    motions = []
    last = None
    args = (
        (maps, local)
        if inertia_coupling_columns is None
        else (maps, local, inertia_coupling_columns)
    )
    for run in level_schedule.runs:
        rows = run.nodes
        first = _selection(rows[0])
        if last is None:
            last = jnp.pad(local[first], ((0, 0), (maps.shape[1], 0)))
        else:
            last, _ = advance(last, (run.parent_indices[0], *(x[first] for x in args)))
        motions.append(last)
        if len(rows) > 1:
            last, rest = jax.lax.scan(
                advance, last, (run.parent_indices[1:], *(x[rows[1:]] for x in args))
            )
            motions.append(rest.reshape(-1, rest.shape[-1]))
    return jnp.concatenate(motions)[_selection(level_schedule.order)]
