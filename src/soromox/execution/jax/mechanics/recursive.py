"""Project station forces by transposing the forward velocity recursion."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import layout
from ...mechanics.blocks import BlockSchedule
from ...status import StatusCode
from ..derivatives.forward_dynamics import solve_with_factors
from ..math.lie_algebra.so3 import skew as skew_matrix
from .assembly import _mass_properties
from .configuration import configuration_rate_matrix
from .kinematics import eval_frame_motion, eval_node_motion, point_jacobians


def apply(
    plan: layout.Dynamics,
    name: str,
    params: Array,
    q: Array,
    v: Array,
    operand: Array,
    grid: Array,
    schedule: BlockSchedule | None,
) -> tuple[Array, Array]:
    """Evaluate serial dynamics without materializing station Jacobians or M.

    Args:
        plan: Mass points and traversal.
        name: Product or dynamics operation.
        params: Packed physical fields.
        q: Configuration in storage coordinates.
        v: Generalized velocities.
        operand: Acceleration or applied effort.
        grid: Material positions.
        schedule: Joint and strain blocks for forward dynamics.

    Returns:
        Generalized effort or acceleration and status code.
    """
    free = q.size != v.size
    reduced = q[1:] if free else q
    mass, com, inertia, passive, valid = _mass_properties(plan, params, reduced)
    indices, axes, fields = plan.joints.T
    valid &= jnp.all(
        jnp.abs(jnp.linalg.norm(params[axes[:, None] + jnp.arange(3)], axis=1) - 1)
        < 1.0e-5
    )
    armature = jnp.zeros_like(v).at[indices].set(params[fields + layout.ARMATURE])

    def rate(x: Array, u: Array) -> Array:
        """Convert generalized velocity to storage rate.

        Args:
            x: Configuration.
            u: Velocity.

        Returns:
            Configuration derivative.
        """
        return (
            jnp.concatenate((configuration_rate_matrix(x[:7]) @ u[:6], u[6:]))
            if free
            else u
        )

    def centers(x: Array) -> tuple[Array, Array]:
        """Apply the center offsets to each material frame.

        Args:
            x: Stored configuration.

        Returns:
            Center poses and validity.
        """
        frames, ok = eval_frame_motion(plan.path, params, x, grid)
        return frames.at[:, :3, 3].add(
            jnp.einsum("sij,sj->si", frames[:, :3, :3], com)
        ), ok

    def velocity(x: Array, u: Array) -> tuple[Array, Array]:
        """Transport one direction over the parent ordered motion path.

        Args:
            x: Configuration.
            u: Velocity direction.

        Returns:
            Angular and linear rates at every center.
        """
        pose, dpose, _ = jax.jvp(centers, (x,), (rate(x, u),), has_aux=True)
        skew = dpose[:, :3, :3] @ pose[:, :3, :3].transpose(0, 2, 1)
        return skew[:, [2, 0, 1], [1, 2, 0]], dpose[:, :3, 3]

    pose, ok = centers(q)
    valid &= (
        ok
        & jnp.isfinite(params).all()
        & jnp.isfinite(q).all()
        & jnp.isfinite(v).all()
        & jnp.isfinite(operand).all()
    )
    rotation = pose[:, :3, :3]
    tensor = rotation @ inertia @ rotation.transpose(0, 2, 1)
    _, forward = jax.linearize(lambda u: velocity(q, u), v)
    backward = jax.linear_transpose(forward, v)

    def spin(omega: Array) -> Array:
        """Multiply angular velocities by world inertia.

        Args:
            omega: Angular rates.

        Returns:
            Angular momenta.
        """
        return jnp.einsum("sij,sj->si", tensor, omega)

    def product(u: Array) -> Array:
        """Project center momenta and add joint armature.

        Args:
            u: Velocity direction.

        Returns:
            Inertia action.
        """
        angular, linear = forward(u)
        return backward((spin(angular), mass[:, None] * linear))[0] + armature * u

    singular = jnp.array(False)
    if name == "inertia_product":
        value = product(operand)
    else:
        (omega, _), (alpha, acceleration) = jax.jvp(
            lambda x: velocity(x, v), (q,), (rate(q, v),)
        )
        moment = spin(alpha) + jnp.cross(omega, spin(omega))
        force = mass[:, None] * (acceleration - params[:3])
        loads = backward((moment, force))[0] + passive
        impedance = jnp.asarray(plan.impedance, dtype=q.dtype)
        loads += impedance[:, 1:] @ jnp.concatenate((reduced, v)) - impedance[:, 0]
        loads = loads.at[indices].add(
            params[fields + layout.STIFFNESS]
            * (reduced[indices] - params[fields + layout.REST])
            + params[fields + layout.DAMPING] * v[indices]
        )
        if name == "recursive_inverse_dynamics":
            value = loads + product(operand)
        else:
            assert schedule is not None
            value = _solve(
                plan,
                schedule,
                params,
                q,
                grid,
                pose,
                mass,
                tensor,
                armature,
                operand - loads,
            )
            singular = ~jnp.isfinite(value).all()
    code = jnp.where(
        valid & (singular | jnp.isfinite(value).all()),
        jnp.where(singular, int(StatusCode.SINGULAR), 0),
        int(StatusCode.INVALID_INPUT),
    )
    return jnp.where(code == 0, value, jnp.nan), code


def _solve(
    plan: layout.Dynamics,
    schedule: BlockSchedule,
    params: Array,
    q: Array,
    grid: Array,
    poses: Array,
    mass: Array,
    tensor: Array,
    armature: Array,
    rhs: Array,
) -> Array:
    """Project each mass into its local block and eliminate from tip to base.

    Args:
        plan: Inertia and motion layout.
        schedule: Coordinate partition and attachment nodes.
        params: Packed physical fields for one world.
        q: Stored configuration.
        grid: Material endpoints.
        poses: Center of mass poses.
        mass: Mass at each site.
        tensor: Central inertia in world axes.
        armature: Joint armature in velocity order.
        rhs: Applied effort less all generalized bias and passive terms.

    Returns:
        Generalized acceleration, with nonfinite entries for a failed pivot.
    """
    if not rhs.size:
        return rhs
    width = schedule.width
    first, stop, parents, anchors, begin, end = schedule.blocks.T
    count = len(first)
    local = np.arange(width, dtype=np.int32)
    active = local[None, :] < (stop - first)[:, None]
    indices = np.where(active, first[:, None] + local[None, :], rhs.size)
    # Each direction excites the same local column in all blocks. Subtracting
    # the incoming world screw cancels all preceding blocks at once.
    seeds = jnp.eye(width, dtype=q.dtype)[np.broadcast_to(local, active.shape)[active]]
    if q.size != rhs.size:
        seeds = jnp.concatenate(
            (configuration_rate_matrix(q[:7]) @ seeds[:6], seeds[6:])
        )

    def motion(x: Array) -> Array:
        """Evaluate the prefix poses for one configuration.

        Args:
            x: Configuration in storage coordinates.

        Returns:
            All poses including joint and cell entrances.
        """
        return eval_node_motion(plan.path, params, x, grid)[0]

    nodes, push = jax.linearize(motion, q)
    columns = point_jacobians(nodes, jax.vmap(push, in_axes=1, out_axes=-1)(seeds))
    columns = columns.at[:, 3:].add(
        jax.vmap(skew_matrix)(nodes[:, :3, 3]) @ columns[:, :3]
    )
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

    def eliminate(step: int, matrices: Array) -> Array:
        """Condense one block and store its factor and recovery map.

        Args:
            step: Index from the tip.
            matrices: Local kinetic blocks.

        Returns:
            Updated parent inertia and the factored child block.
        """
        i = count - 1 - step
        matrix = matrices[i]
        factor = jnp.linalg.cholesky(matrix[6:, 6:])
        coupling = jax.scipy.linalg.cho_solve((factor, True), matrix[6:, :6])
        matrices = matrices.at[i, 6:, 6:].set(factor).at[i, 6:, :6].set(coupling)
        projection = transport[i]
        condensed = matrix[:6, :6] - matrix[:6, 6:] @ coupling
        dest = jnp.where(parents[i] < 0, count, parents[i])
        return matrices.at[dest].add(projection.T @ condensed @ projection, mode="drop")

    reduced = jax.lax.fori_loop(0, count, eliminate, blocks)

    def local_rows(vector: Array) -> Array:
        """Pack generalized coordinates beside empty boundary entries.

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

    def inertia_action(direction: Array) -> Array:
        """Apply the original local inertia blocks to a velocity direction.

        Reuse the same kinetic forms and attachment maps as elimination.
        This supplies the derivative of inertia times the solved acceleration
        without a second traversal of the material samples.

        Args:
            direction: Acceleration in velocity order.

        Returns:
            Inertial effort including armature.
        """

        def propagate(i: int, values: Array) -> Array:
            """Evaluate the incoming motion of one block.

            Args:
                i: Index in parent order.
                values: Boundary and local motion directions.

            Returns:
                Motion rows including the current boundary.
            """
            base = jnp.where(parents[i] >= 0, transport[i] @ values[parents[i]], 0)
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
            return values.at[dest].add(transport[i].T @ values[i, :6], mode="drop")

        motions = jax.lax.fori_loop(0, count, propagate, local_rows(direction))
        loads = jnp.einsum("ijk,ik->ij", blocks, motions)
        result = jax.lax.fori_loop(0, count, project, loads)
        return result[:, 6:].reshape(-1)[np.flatnonzero(active)]

    def apply_factors(force: Array) -> Array:
        """Solve for a new load with the retained local factors.

        Args:
            force: Generalized force in velocity order.

        Returns:
            Accelerations in velocity order.
        """
        loads = local_rows(force)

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
            solved = jax.scipy.linalg.cho_solve((reduced[i, 6:, 6:], True), load[6:])
            residual = load[:6] - reduced[i, 6:, :6].T @ load[6:]
            dest = jnp.where(parents[i] < 0, count, parents[i])
            return (
                values.at[i, 6:]
                .set(solved)
                .at[dest]
                .add(transport[i].T @ residual, mode="drop")
            )

        loads = jax.lax.fori_loop(0, count, condense, loads)

        def recover(i: int, values: Array) -> Array:
            """Recover accelerations at the solved parent's attachment.

            Args:
                i: Block in parent order.
                values: Boundary and generalized accelerations.

            Returns:
                Table with the current solution filled in.
            """
            base = jnp.where(parents[i] >= 0, transport[i] @ values[parents[i]], 0)
            acceleration = loads[i, 6:] - reduced[i, 6:, :6] @ base
            return values.at[i].set(jnp.concatenate((base, acceleration)))

        result = jax.lax.fori_loop(0, count, recover, jnp.zeros_like(loads))
        return result[:, 6:].reshape(-1)[np.flatnonzero(active)]

    return solve_with_factors(inertia_action, apply_factors, rhs)
