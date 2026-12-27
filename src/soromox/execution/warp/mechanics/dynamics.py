"""Dense variable width solves in preallocated device storage."""

import warp as wp


@wp.func
def eval_inverse_dynamics(
    terms: wp.array2d[wp.float64],
    packed_params: wp.array2d[wp.float64],
    world: int,
    num_dofs: int,
    offset: int,
    result: wp.array2d[wp.float64],
) -> None:
    """Evaluate required generalized force for one world.

    Args:
        terms: Inertia, velocity, gravity and passive contributions.
        packed_params: Input rows including prescribed accelerations.
        world: Group row.
        num_dofs: Velocity width.
        offset: First acceleration column.
        result: Output force buffer.

    Returns:
        None. Store total effort before actuator allocation.
    """
    for i in range(num_dofs):
        bias = num_dofs * num_dofs + i
        value = (
            terms[world, bias]
            + terms[world, bias + num_dofs]
            + terms[world, bias + 2 * num_dofs]
        )
        for j in range(num_dofs):
            value += terms[world, i * num_dofs + j] * packed_params[world, offset + j]
        result[world, i] = value


@wp.func
def eval_forward_dynamics(
    terms: wp.array2d[wp.float64],
    packed_params: wp.array2d[wp.float64],
    world: int,
    num_dofs: int,
    offset: int,
    result: wp.array2d[wp.float64],
) -> bool:
    """Factor the private inertia scratch and solve the compensated system.

    Args:
        terms: Scratch containing matrix followed by three effort vectors.
        packed_params: Physical and state inputs with applied force.
        world: Group row.
        num_dofs: Velocity width.
        offset: First applied force column.
        result: Destination for forward and backward substitution.

    Returns:
        Whether the Cholesky factorization succeeded.
    """
    for i in range(num_dofs):
        bias = num_dofs * num_dofs + i
        rhs = (
            packed_params[world, offset + i]
            - terms[world, bias]
            - terms[world, bias + num_dofs]
            - terms[world, bias + 2 * num_dofs]
        )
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
                rhs -= factor * result[world, j]
        result[world, i] = rhs / terms[world, i * num_dofs + i]
    for index in range(num_dofs):
        i = num_dofs - index - 1
        rhs = result[world, i]
        for j in range(i + 1, num_dofs):
            rhs -= terms[world, j * num_dofs + i] * result[world, j]
        result[world, i] = rhs / terms[world, i * num_dofs + i]
    return True
