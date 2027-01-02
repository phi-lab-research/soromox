"""Export complete dynamics rows into Warp CPU result buffers."""

from typing import Any

import warp as wp


@wp.kernel(enable_backward=False)
def export_terms_cpu_kernel(
    terms: wp.array2d[wp.float64],
    inertia_matrix: wp.array2d[Any],
    coriolis_force: wp.array2d[Any],
    gravity_force: wp.array2d[Any],
    passive_force: wp.array2d[Any],
) -> None:
    """Copy and cast a validated packed row in a single pass.

    Args:
        terms: Packed inertia, Coriolis, gravity and passive terms.
        inertia_matrix: Caller matrix flattened within each world.
        coriolis_force: Velocity dependent force destination.
        gravity_force: Gravity compensation destination.
        passive_force: Passive effort destination.

    Returns:
        None. Write all four arrays in local world order.
    """
    world = wp.tid()
    offset = inertia_matrix.shape[1]
    num_dofs = coriolis_force.shape[1]
    for i in range(offset):
        inertia_matrix[world, i] = type(inertia_matrix[world, i])(terms[world, i])
    for i in range(num_dofs):
        coriolis_force[world, i] = type(coriolis_force[world, i])(
            terms[world, offset + i]
        )
        gravity_force[world, i] = type(gravity_force[world, i])(
            terms[world, offset + num_dofs + i]
        )
        passive_force[world, i] = type(passive_force[world, i])(
            terms[world, offset + 2 * num_dofs + i]
        )
