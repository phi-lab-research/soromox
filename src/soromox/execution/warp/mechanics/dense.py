"""Dense variable width solves in preallocated device storage."""

from typing import Any

import warp as wp


@wp.func
def _back_substitute(
    terms: wp.array2d[wp.float64],
    result: wp.array2d[wp.float64],
    world: int,
    num_dofs: int,
) -> None:
    """Solve with the transpose of a packed Cholesky factor in place.

    Args:
        terms: Lower triangle in the dynamics term layout.
        result: Intermediate vector from the forward substitution.
        world: Local world index.
        num_dofs: Width of the factor.

    Returns:
        None. Overwrite the selected row with the solution.
    """
    for index in range(num_dofs):
        i = num_dofs - index - 1
        rhs = result[world, i]
        for j in range(i + 1, num_dofs):
            rhs -= terms[world, j * num_dofs + i] * result[world, j]
        result[world, i] = rhs / terms[world, i * num_dofs + i]


@wp.func
def eval_forward_dynamics(
    terms: wp.array2d[wp.float64],
    packed_params: wp.array2d[wp.float64],
    world: int,
    num_dofs: int,
    effort_offset: int,
    result: wp.array2d[wp.float64],
) -> bool:
    """Factor the private inertia scratch and solve the compensated system.

    Args:
        terms: Scratch containing matrix followed by three effort vectors.
        packed_params: Physical and state inputs with applied force.
        world: Group row.
        num_dofs: Velocity width.
        effort_offset: First applied force column.
        result: Destination for forward and backward substitution.

    Returns:
        Whether the Cholesky factorization succeeded.
    """
    for i in range(num_dofs):
        coriolis_index = num_dofs * num_dofs + i
        rhs = (
            packed_params[world, effort_offset + i]
            - terms[world, coriolis_index]
            - terms[world, coriolis_index + num_dofs]
            - terms[world, coriolis_index + 2 * num_dofs]
        )
        result[world, i] = rhs
    return factor_and_solve(terms, result, world, num_dofs)


@wp.func
def factor_and_solve(
    terms: wp.array2d[wp.float64],
    result: wp.array2d[wp.float64],
    world: int,
    num_dofs: int,
    solve_load: bool = True,
) -> bool:
    """Factor a positive definite system and optionally solve one load in place.

    Args:
        terms: Square matrix in the first columns of each row.
        result: Input load overwritten by the solution.
        world: Group row.
        num_dofs: Matrix dimension.
        solve_load: Fuse substitution when a free effort is available.

    Returns:
        Whether all Cholesky pivots were finite and positive.
    """
    for i in range(num_dofs):
        rhs = wp.float64(0.0)
        if solve_load:
            rhs = result[world, i]
        for j in range(i + 1):
            entry = terms[world, i * num_dofs + j]
            for k in range(j):
                entry -= terms[world, i * num_dofs + k] * terms[world, j * num_dofs + k]
            if i == j:
                if entry <= wp.float64(0.0) or not wp.isfinite(entry):
                    return False
                terms[world, i * num_dofs + i] = wp.sqrt(entry)
            else:
                factor = entry / terms[world, j * num_dofs + j]
                terms[world, i * num_dofs + j] = factor
                if solve_load:
                    rhs -= factor * result[world, j]
        if solve_load:
            result[world, i] = rhs / terms[world, i * num_dofs + i]
    if solve_load:
        _back_substitute(terms, result, world, num_dofs)
    return True


@wp.func
def solve_dense_load(
    factor: wp.array2d[wp.float64],
    world: int,
    result: wp.array2d[wp.float64],
) -> None:
    """Apply a saved dense Cholesky factor.

    Args:
        factor: Packed lower triangles.
        world: Group row.
        result: Right hand side overwritten by its solution.

    Returns:
        None. Update the specified row.
    """
    width = result.shape[1]
    for i in range(width):
        rhs = result[world, i]
        for j in range(i):
            rhs -= factor[world, i * width + j] * result[world, j]
        result[world, i] = rhs / factor[world, i * width + i]
    _back_substitute(factor, result, world, width)


@wp.kernel(enable_backward=False)
def solve_dense_load_kernel(
    factor: wp.array2d[wp.float64],
    generalized_load: wp.array2d[Any],
    result: wp.array2d[wp.float64],
) -> None:
    """Apply the inverse inertia using the primal Cholesky factor.

    Launch one thread per world. Each thread performs both triangular
    solves in its own result row. The factor is read only and must be
    ready on this stream. Symmetry permits the same solve in both directions.

    Args:
        factor: One lower triangle per world in the original terms layout.
        generalized_load: Force direction or acceleration cotangent.
        result: Double precision work array for triangular substitution.

    Returns:
        None. Write each solution to its row of result.
    """
    world = wp.tid()
    for i in range(result.shape[1]):
        result[world, i] = wp.float64(
            generalized_load[world % generalized_load.shape[0], i]
        )
    solve_dense_load(factor, world, result)
