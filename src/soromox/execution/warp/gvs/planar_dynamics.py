# ruff: noqa: UP018
"""SE(2) GVS assembly with parallel node, column and projection launches."""

import warp as wp

from ..common.magnus import (
    _bracket,
    magnus_acceleration,
    magnus_jacobian_action,
    magnus_kinematics,
)
from ..common.planar_inertia import planar_mass_action, planar_momentum_wrench
from ..common.se2 import _load_planar_vector, _planar_spin, _rotate_planar_vector
from ..rod.cells import PlanarCellGrid, make_planar_samples
from ..rod.inverse_dynamics.planar_motion import local_motion

wp.set_module_options({"enable_backward": False})


planar_samples = make_planar_samples(PlanarCellGrid, with_acceleration=False)


@wp.struct
class _Motion:
    """Body motion relative to the preceding node."""

    transform: wp.mat33d
    velocity: wp.vec3d
    acceleration: wp.vec3d


@wp.kernel
def _local(
    grid: PlanarCellGrid,
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    motion: wp.array2d[_Motion],
    columns: wp.array3d[wp.vec3d],
):
    """Prepare the Magnus step and all its local body Jacobian columns."""
    e, node = wp.tid()
    x1, x2, v1, v2, a1, a2 = planar_samples(grid, q, v, v, e, node)
    x1 += grid.reference[node, 0]
    x2 += grid.reference[node, 1]
    omega, rate, alpha, weight = magnus_kinematics(
        x1, x2, v1, v2, grid.lengths[node], 0
    )
    acc = magnus_acceleration(x1, x2, v1, v2, a1, a2, alpha, weight)
    X, T, vel, bias = local_motion(omega, rate, acc)
    motion[e, node] = _Motion(X, X * vel, X * bias)
    tangent = X * T
    for i in range(grid.columns.shape[1]):
        columns[e, node, i] = tangent * magnus_jacobian_action(
            x1, x2, grid.basis[node, 0, i], grid.basis[node, 1, i], alpha, weight
        )


@wp.kernel
def _propagate(
    grid: PlanarCellGrid,
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    motion: wp.array2d[_Motion],
    columns: wp.array3d[wp.vec3d],
    jac: wp.array3d[wp.vec3d],
    forces: wp.array3d[wp.vec3d],
):
    """Propagate each Jacobian column, the velocity bias and gravity."""
    e, col = wp.tid()
    n = v.shape[1]
    base = 0
    value, velocity = wp.vec3d(), wp.vec3d()
    if col == n + 1:
        value = -grid.gravity[0]
    if grid.floating:
        base = 3
        angle = -q[e, 0]
        if col < 3:
            value[col] = wp.float64(1.0)
        value = _rotate_planar_vector(angle, value)
        if col == n:
            velocity = _rotate_planar_vector(angle, _load_planar_vector(v, e))
            value = -_planar_spin(velocity[0], velocity)
    span = wp.vec3i()
    if col >= base and col < n:
        span = grid.ranges[col - base]
    for node in range(motion.shape[1]):
        step = motion[e, node]
        value = step.transform * value
        if node >= span[0] and node < span[0] + span[1]:
            value += columns[e, node, span[2]]
        if col == n:
            parent = step.transform * velocity
            value += step.acceleration + _bracket(parent, step.velocity)
            velocity = parent + step.velocity
        force = planar_mass_action(grid.weighted_inertias, node, value)
        if col == n:
            force += planar_momentum_wrench(
                velocity, planar_mass_action(grid.weighted_inertias, node, velocity)
            )
        if col < n:
            jac[e, col, node] = value
        forces[e, col, node] = force


@wp.kernel
def _project(
    jac: wp.array3d[wp.vec3d],
    forces: wp.array3d[wp.vec3d],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
):
    """Contract body Jacobians with mass, convective and gravity columns."""
    e, row, col = wp.tid()
    n = bias.shape[1]
    total = wp.float64(0.0)
    for node in range(jac.shape[2]):
        total += wp.dot(jac[e, row, node], forces[e, col, node])
    if col < n:
        inertia[e, row, col] = total
    elif col == n:
        bias[e, row] = total
    else:
        gravity[e, row] = total


def dynamics(grid, batch_size, device):
    """Allocate per-operation storage and bind the immutable cell grid once."""
    n = grid.ranges.shape[0] + 3 * int(grid.floating)
    nodes = grid.lengths.shape[0]
    motion = wp.empty((batch_size, nodes), dtype=_Motion, device=device)
    columns = wp.empty(
        (*motion.shape, grid.columns.shape[1]), dtype=wp.vec3d, device=device
    )
    jac = wp.empty((batch_size, n, nodes), dtype=wp.vec3d, device=device)
    forces = wp.empty((batch_size, n + 2, nodes), dtype=wp.vec3d, device=device)

    def launch(q, v, outputs):
        if n:
            wp.launch(
                _local, motion.shape, [grid, q, v, motion, columns], device=device
            )
            wp.launch(
                _propagate,
                (batch_size, n + 2),
                [grid, q, v, motion, columns, jac, forces],
                device=device,
            )
            wp.launch(
                _project, (batch_size, n, n + 2), [jac, forces, *outputs], device=device
            )

    return launch
