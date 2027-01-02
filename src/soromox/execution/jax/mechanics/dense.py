"""Solve the unconstrained manipulator equation in one JAX world."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ...mechanics import DynamicsTerms
from ..math.linear_algebra import cholesky_solve, implicit_solve, solve_policy


def eval_forward_dynamics(
    terms: DynamicsTerms[Array], tau: Array, solve_additional_loads: Array | None = None
) -> tuple[Array, Array]:
    """Solve for generalized acceleration using a Cholesky factorization.

    Args:
        terms: Inertia and compensation forces in generalized coordinates.
        tau: Applied effort, optionally followed by extra load rows.
        solve_additional_loads: Solve columns after the first when true or None. False returns zeros for those columns.

    Returns:
        Acceleration, optional response columns and a singularity flag.
        The query masks the placeholder solution if factorization fails.
    """
    effort = tau if tau.ndim == 1 else tau[0]
    rhs = effort - terms.coriolis_force - terms.gravity_force - terms.passive_force
    if tau.ndim == 2:
        rhs = jnp.concatenate((rhs[:, None], tau[1:].T), axis=1)
    return solve_inertia(terms.inertia_matrix, rhs, solve_additional_loads)


def solve_inertia(
    matrix: Array,
    rhs: Array,
    solve_additional_loads: Array | None = None,
    *,
    symmetrize_input: bool = True,
) -> tuple[Array, Array]:
    """Factor physical or effective inertia once for all requested loads.

    Args:
        matrix: Symmetric inertia in velocity coordinates.
        rhs: One net effort or a matrix of load columns.
        solve_additional_loads: Solve columns after the first when true or None. False returns zeros for those columns.
        symmetrize_input: Set to False when assembly guarantees exact symmetry
            and factorization can skip averaging the two triangles.

    Returns:
        Solution and the singularity flag for this world.
    """
    # Equilibrate across physical units. Set the theoretical diagonal
    # directly to avoid magnifying scale roundoff at small pivots. The
    # factorization rejects pivots indistinguishable from rounding error.
    scale = None
    if matrix.dtype == jnp.float32:
        diagonal = jnp.diag(matrix)
        scale = jax.lax.rsqrt(diagonal)
        matrix = matrix * (scale[:, None] * scale[None, :])
        valid = (diagonal > 0) & jnp.isfinite(diagonal)
        matrix = matrix.at[jnp.diag_indices(matrix.shape[0])].set(
            jnp.where(valid, 1.0, jnp.nan)
        )
        if rhs.ndim == 2:
            scale = scale[:, None]
        rhs = rhs * scale
    if solve_policy.get() == "mixed":
        result = implicit_solve(
            matrix, rhs, solve_additional_loads, symmetrize_input=symmetrize_input
        )
        singular = ~jnp.isfinite(result).all()
    else:
        result, singular = cholesky_solve(
            matrix, rhs, solve_additional_loads, symmetrize_input=symmetrize_input
        )
    if scale is not None:
        result = scale * result
    return result, singular


def solve_composite_inertia(
    blocks: Array,
    loads: Array,
    transport: Array,
    additional_loads: Array | None,
    solve_additional_loads: Array | None,
) -> tuple[Array, Array]:
    """Form the dense inertia of a chain of equal width mechanical blocks.

    Args:
        blocks: Local inertia on incoming twist and local velocities.
        loads: Applied efforts less bias, including the incoming wrench.
        transport: Map from the parent block to each incoming twist.
        additional_loads: Independent generalized load rows or None.
        solve_additional_loads: Whether to solve the additional columns.

    Returns:
        Cholesky solution and singularity flag.
    """
    count, boundary, total = transport.shape
    width = total - boundary
    num_dofs = count * width

    def accumulate(
        carry: tuple[Array, Array], local: tuple[Array, Array, Array]
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        """Transfer the composite inertia and wrench toward the root.

        Args:
            carry: Inertia and load transferred from the child.
            local: Block matrix, load and parent map.

        Returns:
            Contribution to the parent and completed local rows.
        """
        matrix, load, mapping = local
        matrix = matrix + carry[0]
        load = load + carry[1]
        parent = (
            mapping.T @ (matrix[:boundary, :boundary] @ mapping),
            mapping.T @ load[:boundary],
        )
        return parent, (matrix[boundary:], load[boundary:])

    empty = (jnp.zeros_like(blocks[0]), jnp.zeros_like(loads[0]))
    _, (rows, rhs) = jax.lax.scan(
        accumulate, empty, (blocks, loads, transport), reverse=True
    )

    def propagate(parent: Array, inputs: tuple[Array, Array]) -> tuple[Array, Array]:
        """Propagate the incoming velocity map by one block.

        Args:
            parent: Map at the preceding block.
            inputs: Child transport and offset of the parent coordinates.

        Returns:
            Map at the child for the next iteration and the off-diagonal product.
        """
        mapping, start = inputs
        moved = mapping[:, :boundary] @ parent
        child = jax.lax.dynamic_update_slice_in_dim(
            moved, mapping[:, boundary:], start, axis=1
        )
        return child, child

    root = jnp.zeros((boundary, num_dofs), dtype=blocks.dtype)
    _, maps = jax.lax.scan(
        propagate, root, (transport[1:], jnp.arange(count - 1) * width)
    )
    # Multiply only strict lower blocks. The static permutation assembles
    # both triangles without unrolling the chain in the traced program.
    lower_row, lower_column = np.tril_indices(count, -1)
    incoming = maps.reshape(count - 1, boundary, count, width).transpose(0, 2, 1, 3)
    lower = rows[lower_row, :, :boundary] @ incoming[lower_row - 1, lower_column]
    # Off-diagonal blocks already come in exact transpose pairs. Only
    # diagonal blocks need averaging. In single precision, average after
    # equilibration to preserve the rounding order at small pivots.
    diagonal = rows[:, :, boundary:]
    symmetrize_diagonal_blocks = blocks.dtype == jnp.float64
    if symmetrize_diagonal_blocks:
        diagonal = (diagonal + diagonal.mT) * 0.5
    blocks_by_index = jnp.concatenate((diagonal, lower, lower.mT))
    order = np.diag(np.arange(count, dtype=np.int32))
    indices = np.arange(len(lower_row), dtype=np.int32) + count
    order[lower_row, lower_column] = indices
    order[lower_column, lower_row] = indices + len(indices)
    matrix = blocks_by_index[order].transpose(0, 2, 1, 3).reshape(num_dofs, num_dofs)
    force = rhs.reshape(num_dofs)
    if additional_loads is not None:
        force = jnp.column_stack((force, additional_loads.T))
    return solve_inertia(
        matrix,
        force,
        solve_additional_loads,
        symmetrize_input=not symmetrize_diagonal_blocks,
    )
