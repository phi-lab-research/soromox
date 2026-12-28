# ruff: noqa: UP018, SIM109
"""Evaluate system matrices, force components and energies directly on the device."""

from typing import Any

import warp as wp

from ...mechanics import layout
from ...status import OPERATION_IDS, StatusCode
from ..math.spatial import angular_part, linear_part
from .assembly import (
    Dynamics,
    accumulate_point_inertia,
    eval_site_mass_properties,
    joint_terms,
    update_cached_params,
)
from .kinematics import Path, eval_frame_motion, point_column

# Products use the recorded derivative instructions. Avoid generating a second adjoint
# of the full motion traversal for these value kernels.
wp.set_module_options({"enable_backward": False})

_INVALID_INPUT = wp.constant(int(StatusCode.INVALID_INPUT))
_STIFFNESS = wp.constant(OPERATION_IDS["stiffness_matrix"])
_DAMPING = wp.constant(OPERATION_IDS["damping_matrix"])
_CORIOLIS = wp.constant(OPERATION_IDS["coriolis_matrix"])
_ELASTIC_FORCE = wp.constant(OPERATION_IDS["elastic_force"])
_DAMPING_FORCE = wp.constant(OPERATION_IDS["damping_force"])
_KINETIC = wp.constant(OPERATION_IDS["kinetic_energy"])
_GRAVITY = wp.constant(OPERATION_IDS["gravitational_energy"])
_ELASTIC = wp.constant(OPERATION_IDS["elastic_energy"])
_POTENTIAL = wp.constant(OPERATION_IDS["potential_energy"])
_TOTAL = wp.constant(OPERATION_IDS["total_energy"])


@wp.func
def _coriolis_matrix(
    data: Dynamics,
    path: Path,
    params: wp.array2d[wp.float64],
    world: int,
    offset: int,
    num_dofs: int,
    output: wp.array2d[Any],
) -> bool:
    """Polarize the quadratic Coriolis force into its symmetric bilinear form.

    Args:
        data: Mechanical sites and scratch.
        path: Motion traversal.
        params: Private packed coefficients, configuration and velocity.
        world: World row owned by this thread.
        offset: First reduced configuration column.
        num_dofs: Velocity width.
        output: Flattened system matrix.

    Returns:
        Validity of the motion and mass computations.
    """
    compute_rigid_inertia = update_cached_params(data, params, world)
    speed = offset + num_dofs
    scale = wp.float64(0.0)
    for j in range(num_dofs):
        scale = wp.max(scale, wp.abs(params[world, speed + j]))
    if scale == wp.float64(0.0):
        scale = wp.float64(1.0)
    valid = bool(True)
    for j in range(num_dofs):
        original = params[world, speed + j]
        # b(v+s e_j) - b(v-s e_j) = 4 s C(v)[:,j] exactly for quadratic b.
        for direction in range(2):
            sign = wp.float64(1 - 2 * direction)
            params[world, speed + j] = original + sign * scale
            for k in range(num_dofs):
                data.terms[world, num_dofs * num_dofs + k] = wp.float64(0.0)
            if not eval_frame_motion(path, params, world, offset, num_dofs, True, True):
                valid = False
            for site in range(data.sites.shape[0]):
                if data.rigid_group_sizes[site] < 0:
                    continue
                body = eval_site_mass_properties(
                    data,
                    path,
                    params,
                    world,
                    offset,
                    num_dofs,
                    site,
                    compute_rigid_inertia,
                )
                if body.mass < wp.float64(0.0):
                    valid = False
                accumulate_point_inertia(
                    data,
                    path,
                    world,
                    num_dofs,
                    path.targets[site],
                    body,
                    wp.vec3d(),
                    False,
                    True,
                    False,
                )
            for k in range(num_dofs):
                scratch = offset + 2 * num_dofs + k
                coriolis_force = data.terms[world, num_dofs * num_dofs + k]
                if direction == 0:
                    params[world, scratch] = coriolis_force
                else:
                    output[world, k * num_dofs + j] = type(output[0, 0])(
                        (params[world, scratch] - coriolis_force)
                        / (wp.float64(4.0) * scale)
                    )
        params[world, speed + j] = original
    return valid


@wp.kernel
def evaluate_dynamics_term_kernel(
    params: wp.array2d[wp.float64],
    offset: int,
    num_dofs: int,
    path: Path,
    data: Dynamics,
    free_base: bool,
    operation_id: int,
    output: wp.array2d[Any],
    status_codes: wp.array[int],
) -> None:
    """Project only the requested material, joint and inertial quantities.

    Args:
        params: Packed physical inputs and state.
        offset: Start of the reduced configuration.
        num_dofs: Velocity width.
        path: Prepared motion and strain basis tables.
        data: Site properties and term scratch.
        free_base: Whether a quaternion precedes the base translation.
        operation_id: Requested matrix, force or energy.
        output: Independent result rows.
        status_codes: Invalid input or output per world.

    Returns:
        None. Writes the selected dynamics term and per-world diagnostics.
    """
    world = wp.tid()
    zero = wp.float64(0.0)
    half = wp.float64(0.5)
    passive = num_dofs * num_dofs + 2 * num_dofs
    speed = offset + num_dofs
    valid = joint_terms(data, params, world, offset, num_dofs)
    for k in range(params.shape[1]):
        if not wp.isfinite(params[world, k]):
            valid = False
    kinetic = operation_id == _KINETIC or operation_id == _TOTAL
    gravity = (
        operation_id == _GRAVITY or operation_id == _POTENTIAL or operation_id == _TOTAL
    )
    elastic = (
        operation_id == _ELASTIC or operation_id == _POTENTIAL or operation_id == _TOTAL
    )
    energy = wp.float64(0.0)
    if elastic:
        energy = data.rest_energy
    if operation_id == _CORIOLIS:
        if not _coriolis_matrix(data, path, params, world, offset, num_dofs, output):
            valid = False
    else:
        if kinetic or gravity:
            if not eval_frame_motion(
                path, params, world, offset, num_dofs, kinetic, kinetic
            ):
                valid = False
        elif free_base:
            # A free base stores four quaternion entries before translation.
            norm = wp.float64(0.0)
            for component in range(4):
                entry_value = params[world, offset - 1 + component]
                norm += entry_value * entry_value
            if norm == zero:
                valid = False
        if data.compute_stiffness or operation_id == _DAMPING:
            start = int(1)
            if operation_id == _DAMPING:
                start += num_dofs
            for j in range(num_dofs):
                for k in range(num_dofs):
                    data.terms[world, j * num_dofs + k] = data.impedance[j, start + k]
        compute_rigid_inertia = update_cached_params(data, params, world)
        for site in range(data.sites.shape[0]):
            if data.rigid_group_sizes[site] < 0:
                continue
            body = eval_site_mass_properties(
                data, path, params, world, offset, num_dofs, site, compute_rigid_inertia
            )
            if body.mass < zero:
                valid = False
            if kinetic or gravity:
                motion = path.poses[world, path.targets[site]]
                position = motion.position + motion.rotation * body.com
                if gravity:
                    acceleration = wp.vec3d(
                        params[world, 0], params[world, 1], params[world, 2]
                    )
                    energy -= body.mass * wp.dot(position, acceleration)
                if kinetic:
                    velocity = linear_part(point_column(motion.velocity, position))
                    omega = wp.transpose(motion.rotation) * angular_part(
                        motion.velocity
                    )
                    energy += half * (
                        body.mass * wp.dot(velocity, velocity)
                        + wp.dot(omega, body.inertia_com * omega)
                    )
        for joint in range(data.joints.shape[0]):
            index = data.joints[joint, 0]
            field = data.joints[joint, 2]
            stiffness = params[world, field + layout.STIFFNESS]
            damping = params[world, field + layout.DAMPING]
            rest = params[world, field + layout.REST]
            if operation_id == _STIFFNESS:
                data.terms[world, index * num_dofs + index] += stiffness
            if operation_id == _DAMPING:
                data.terms[world, index * num_dofs + index] += damping
            if kinetic:
                rate = params[world, speed + index]
                energy += half * params[world, field + layout.ARMATURE] * rate * rate
            if elastic:
                energy += (
                    half * stiffness * rest * (rest - params[world, offset + index])
                )
            data.terms[world, num_dofs * num_dofs + index] = (
                damping * params[world, speed + index]
            )
        if operation_id == _STIFFNESS or operation_id == _DAMPING:
            for entry in range(num_dofs * num_dofs):
                output[world, entry] = type(output[0, 0])(data.terms[world, entry])
        if elastic or operation_id == _ELASTIC_FORCE or operation_id == _DAMPING_FORCE:
            for j in range(num_dofs):
                loss = data.terms[world, num_dofs * num_dofs + j]
                for k in range(num_dofs):
                    loss += (
                        data.impedance[j, 1 + num_dofs + k] * params[world, speed + k]
                    )
                restoring = data.terms[world, passive + j] - loss
                if elastic:
                    energy += (
                        half
                        * params[world, offset + j]
                        * (restoring - data.impedance[j, 0])
                    )
                elif operation_id == _ELASTIC_FORCE:
                    output[world, j] = type(output[0, 0])(restoring)
                else:
                    output[world, j] = type(output[0, 0])(loss)
        if elastic or kinetic or gravity:
            output[world, 0] = type(output[0, 0])(energy)
    for j in range(output.shape[1]):
        if not wp.isfinite(output[world, j]):
            valid = False
    status_codes[world] = wp.where(valid, 0, _INVALID_INPUT)
    if not valid:
        for j in range(output.shape[1]):
            output[world, j] = type(output[0, 0])(wp.nan)
