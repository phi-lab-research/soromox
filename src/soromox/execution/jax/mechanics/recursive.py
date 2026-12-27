"""Assemble and eliminate local inertia and effort blocks in serial order."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import layout
from ...mechanics.blocks import BlockSchedule
from ...status import StatusCode
from ..derivatives.forward_dynamics import solve_with_factors
from ..math.lie_algebra.so3 import skew as skew_matrix
from ..math.linear_algebra import factor_block, solve_block
from .assembly import _mass_properties
from .motion import eval_motion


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
    """Evaluate serial dynamics without materializing station Jacobians or M.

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
    joints, axes, fields = plan.joints.T
    valid &= jnp.all(
        jnp.abs(
            jnp.linalg.norm(packed_params[axes[:, None] + jnp.arange(3)], axis=1) - 1
        )
        < 1.0e-5
    )
    armature = jnp.zeros_like(v).at[joints].set(packed_params[fields + layout.ARMATURE])

    width = max(schedule.width, 1)
    first, stop, parents, anchors, begin, end = schedule.blocks.T
    count = len(first)
    local = np.arange(width, dtype=np.int32)
    active = local[None, :] < (stop - first)[:, None]
    indices = np.where(active, first[:, None] + local[None, :], v.size)
    # Each seed excites the same column in every block. Subtract the
    # incoming spatial motion to isolate the current block's columns.
    seeds = jnp.eye(width, dtype=q.dtype)[np.broadcast_to(local, active.shape)[active]]
    poses, columns, omega, alpha, acceleration, ok = eval_motion(
        plan.path, packed_params, q, v, coordinates, seeds, com
    )
    valid &= (
        ok
        & jnp.isfinite(packed_params).all()
        & jnp.isfinite(q).all()
        & jnp.isfinite(v).all()
        & jnp.isfinite(generalized_input).all()
    )
    rotation = poses[:, :3, :3]
    tensor = rotation @ inertia @ rotation.mT
    if not v.size:
        return generalized_input, jnp.where(valid, 0, int(StatusCode.INVALID_INPUT))

    incoming = columns[anchors]
    # One six-dimensional boundary plus the local coordinates. Discard
    # stationary masses attached directly to the world.
    owners = np.repeat(np.arange(count, dtype=np.int32), end - begin)
    selected = schedule.sources[:, 1] >= 0
    owners = owners[selected]
    targets, sites = schedule.sources[selected, :2].T
    eye = jnp.eye(6, dtype=q.dtype)
    local_columns = columns[targets] - incoming[owners]
    basis = jnp.concatenate(
        (jnp.broadcast_to(eye, (len(sites), 6, 6)), local_columns), axis=-1
    )
    angular = basis[:, :3]
    linear = basis[:, 3:] - jax.vmap(skew_matrix)(poses[sites, :3, 3]) @ angular
    kinetic = angular.mT @ tensor[sites] @ angular + mass[sites, None, None] * (
        linear.mT @ linear
    )
    blocks = jax.ops.segment_sum(kinetic, jnp.asarray(owners), num_segments=count)
    # Unit pivots on unused padding keep local solves independent of block width.
    diagonal = jnp.append(armature, 1)[indices]
    blocks = blocks.at[:, 6 + local, 6 + local].add(diagonal)
    parents = jnp.asarray(parents)
    attach = incoming - incoming[parents]
    transport = jnp.concatenate((jnp.broadcast_to(eye, (count, 6, 6)), attach), axis=-1)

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
        spin = (tensor @ omega[..., None])[..., 0]
        moment = (tensor @ alpha[..., None])[..., 0] + jnp.cross(omega, spin)
        force = mass[:, None] * (acceleration - packed_params[:3])
        bias = (
            angular.mT @ moment[sites, :, None] + linear.mT @ force[sites, :, None]
        )[..., 0]
        loads -= jax.ops.segment_sum(bias, jnp.asarray(owners), num_segments=count)
        impedance = jnp.asarray(plan.impedance, dtype=q.dtype)
        passive += impedance[:, 1:] @ jnp.concatenate((reduced, v)) - impedance[:, 0]
        passive = passive.at[joints].add(
            packed_params[fields + layout.STIFFNESS]
            * (reduced[joints] - packed_params[fields + layout.REST])
            + packed_params[fields + layout.DAMPING] * v[joints]
        )
        loads -= pack_local_loads(passive)

    def recover_accelerations(factors: Array, maps: Array, solved: Array) -> Array:
        """Recover local accelerations in parent order.

        Args:
            factors: Matrices containing the solved coupling maps.
            maps: Parent attachment transforms.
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
            base = jnp.where(parents[i] >= 0, maps[i] @ values[parents[i]], 0)
            acceleration = solved[i, 6:] - factors[i, 6:, :6] @ base
            return values.at[i].set(jnp.concatenate((base, acceleration)))

        result = jax.lax.fori_loop(0, count, advance, jnp.zeros_like(solved))
        return result[:, 6:].reshape(-1)[np.flatnonzero(active)]

    def eliminate_blocks(
        matrices: Array, maps: Array, forces: Array
    ) -> tuple[Array, Array]:
        """Combine elimination and load condensation in one inward pass.

        Args:
            matrices: Original kinetic blocks.
            maps: Parent attachment transforms.
            forces: Boundary and local loads.

        Returns:
            Generalized acceleration and reusable Cholesky and coupling blocks.
        """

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
            lower = factor_block(matrix[6:, 6:])
            solved = solve_block(lower, jnp.column_stack((matrix[6:, :6], load[6:])))
            coupling = solved[:, :6]
            table = table.at[i, 6:, 6:].set(lower).at[i, 6:, :6].set(coupling)
            rhs = rhs.at[i, 6:].set(solved[:, 6])
            condensed = matrix[:6, :6] - matrix[:6, 6:] @ coupling
            net = load[:6] - matrix[:6, 6:] @ solved[:, 6]
            dest = jnp.where(parents[i] < 0, count, parents[i])
            return (
                table.at[dest].add(maps[i].T @ condensed @ maps[i], mode="drop"),
                rhs.at[dest].add(maps[i].T @ net, mode="drop"),
            )

        factors, solved = jax.lax.fori_loop(0, count, eliminate, (matrices, forces))
        return recover_accelerations(factors, maps, solved), factors

    def effort_residual(
        matrices: Array, maps: Array, forces: Array, direction: Array
    ) -> Array:
        """Evaluate inertial effort minus applied loads.

        Args:
            matrices: Local kinetic forms before elimination.
            maps: Parent attachment transforms.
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
            base = jnp.where(parents[i] >= 0, maps[i] @ values[parents[i]], 0)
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
            return values.at[dest].add(maps[i].T @ values[i, :6], mode="drop")

        motions = jax.lax.fori_loop(0, count, propagate, pack_local_loads(direction))
        loads = jnp.einsum("ijk,ik->ij", matrices, motions) - forces
        result = jax.lax.fori_loop(0, count, project, loads)
        return result[:, 6:].reshape(-1)[np.flatnonzero(active)]

    def solve_with_saved_factors(reduced: Array, maps: Array, force: Array) -> Array:
        """Solve for a new load with the retained local factors.

        Args:
            reduced: Previously computed factors.
            maps: Parent attachment transforms.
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
                .add(maps[i].T @ boundary_load, mode="drop")
            )

        loads = jax.lax.fori_loop(0, count, condense, loads)

        return recover_accelerations(reduced, maps, loads)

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
