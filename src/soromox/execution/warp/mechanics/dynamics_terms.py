# ruff: noqa: UP018, SIM109
"""Evaluate system matrices, force components and energies directly on the device."""

from typing import Any

import warp as wp

from ...mechanics import layout
from ...status import OPERATION_IDS, StatusCode
from ..math.spatial import angular_part, linear_part
from .assembly import (
    DynamicsWorkspace,
    accumulate_point_inertia,
    eval_site_mass_properties,
    initialize_armature_and_passive_terms,
)
from .kinematics import eval_frame_motion
from .mechanical_properties import update_cached_params
from .motion import MotionWorkspace, load_motion, point_column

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
    dynamics_workspace: DynamicsWorkspace,
    motion_workspace: MotionWorkspace,
    packed_params: wp.array2d[wp.float64],
    world: int,
    configuration_offset: int,
    num_dofs: int,
    output: wp.array2d[Any],
) -> bool:
    """Polarize the quadratic Coriolis force into its symmetric bilinear form.

    Args:
        dynamics_workspace: Mechanical sites and scratch.
        motion_workspace: Motion traversal.
        packed_params: Private packed coefficients, configuration and velocity.
        world: World row owned by this thread.
        configuration_offset: First reduced configuration column.
        num_dofs: Velocity width.
        output: Flattened system matrix.

    Returns:
        Validity of the motion and mass computations.
    """
    compute_rigid_inertia = update_cached_params(
        dynamics_workspace, packed_params, world
    )
    speed = configuration_offset + num_dofs
    scale = wp.float64(0.0)
    for j in range(num_dofs):
        scale = wp.max(scale, wp.abs(packed_params[world, speed + j]))
    if scale == wp.float64(0.0):
        scale = wp.float64(1.0)
    valid = bool(True)
    for j in range(num_dofs):
        original = packed_params[world, speed + j]
        # b(v+s e_j) - b(v-s e_j) = 4 s C(v)[:,j] exactly for quadratic b.
        for direction in range(2):
            sign = wp.float64(1 - 2 * direction)
            packed_params[world, speed + j] = original + sign * scale
            for k in range(num_dofs):
                dynamics_workspace.terms[world, num_dofs * num_dofs + k] = wp.float64(
                    0.0
                )
            if not eval_frame_motion(
                motion_workspace,
                packed_params,
                world,
                configuration_offset,
                num_dofs,
                True,
                True,
            ):
                valid = False
            for site in range(dynamics_workspace.mass_sites.shape[0]):
                if dynamics_workspace.rigid_group_sizes[site] < 0:
                    continue
                body = eval_site_mass_properties(
                    dynamics_workspace,
                    motion_workspace,
                    packed_params,
                    world,
                    configuration_offset,
                    num_dofs,
                    site,
                    compute_rigid_inertia,
                )
                if body.mass < wp.float64(0.0):
                    valid = False
                accumulate_point_inertia(
                    dynamics_workspace,
                    motion_workspace,
                    world,
                    num_dofs,
                    motion_workspace.targets[site],
                    body,
                    wp.vec3d(),
                    False,
                    True,
                    False,
                )
            for k in range(num_dofs):
                scratch = configuration_offset + 2 * num_dofs + k
                coriolis_force = dynamics_workspace.terms[
                    world, num_dofs * num_dofs + k
                ]
                if direction == 0:
                    packed_params[world, scratch] = coriolis_force
                else:
                    output[world, k * num_dofs + j] = type(output[0, 0])(
                        (packed_params[world, scratch] - coriolis_force)
                        / (wp.float64(4.0) * scale)
                    )
        packed_params[world, speed + j] = original
    return valid


@wp.kernel
def evaluate_dynamics_term_kernel(
    packed_params: wp.array2d[wp.float64],
    configuration_offset: int,
    num_dofs: int,
    motion_workspace: MotionWorkspace,
    dynamics_workspace: DynamicsWorkspace,
    free_base: bool,
    operation_id: int,
    output: wp.array2d[Any],
    status_codes: wp.array[int],
) -> None:
    """Project only the requested material, joint and inertial quantities.

    Args:
        packed_params: Packed physical inputs and state.
        configuration_offset: Start of the reduced configuration.
        num_dofs: Velocity width.
        motion_workspace: Prepared motion and strain basis tables.
        dynamics_workspace: Site properties and term scratch.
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
    speed = configuration_offset + num_dofs
    valid = initialize_armature_and_passive_terms(
        dynamics_workspace, packed_params, world, configuration_offset, num_dofs
    )
    for k in range(packed_params.shape[1]):
        if not wp.isfinite(packed_params[world, k]):
            valid = False
    include_kinetic_energy = operation_id == _KINETIC or operation_id == _TOTAL
    include_gravitational_energy = (
        operation_id == _GRAVITY or operation_id == _POTENTIAL or operation_id == _TOTAL
    )
    include_elastic_energy = (
        operation_id == _ELASTIC or operation_id == _POTENTIAL or operation_id == _TOTAL
    )
    energy = wp.float64(0.0)
    if include_elastic_energy:
        energy = dynamics_workspace.elastic_energy_offset
    if operation_id == _CORIOLIS:
        if not _coriolis_matrix(
            dynamics_workspace,
            motion_workspace,
            packed_params,
            world,
            configuration_offset,
            num_dofs,
            output,
        ):
            valid = False
    else:
        if include_kinetic_energy or include_gravitational_energy:
            if not eval_frame_motion(
                motion_workspace,
                packed_params,
                world,
                configuration_offset,
                num_dofs,
                include_kinetic_energy,
                include_kinetic_energy,
            ):
                valid = False
        elif free_base:
            # A free base stores four quaternion entries before translation.
            norm = wp.float64(0.0)
            for component in range(4):
                entry_value = packed_params[world, configuration_offset - 1 + component]
                norm += entry_value * entry_value
            if norm == zero:
                valid = False
        if dynamics_workspace.compute_stiffness or operation_id == _DAMPING:
            coefficient = int(0)
            if operation_id == _DAMPING:
                coefficient = 1
            # Clear the armature diagonal before assembling K or D.
            for j in range(num_dofs):
                dynamics_workspace.terms[world, j * num_dofs + j] = zero
            for entry in range(dynamics_workspace.impedance_entries.shape[0]):
                pair = dynamics_workspace.impedance_entries[entry]
                dynamics_workspace.terms[world, pair[0] * num_dofs + pair[1]] = (
                    dynamics_workspace.impedance_coefficients[entry][coefficient]
                )
        compute_rigid_inertia = update_cached_params(
            dynamics_workspace, packed_params, world
        )
        for site in range(dynamics_workspace.mass_sites.shape[0]):
            if dynamics_workspace.rigid_group_sizes[site] < 0:
                continue
            body = eval_site_mass_properties(
                dynamics_workspace,
                motion_workspace,
                packed_params,
                world,
                configuration_offset,
                num_dofs,
                site,
                compute_rigid_inertia,
            )
            if body.mass < zero:
                valid = False
            if include_kinetic_energy or include_gravitational_energy:
                motion = load_motion(
                    motion_workspace, world, motion_workspace.targets[site]
                )
                position = motion.position + motion.rotation * body.com
                if include_gravitational_energy:
                    acceleration = wp.vec3d(
                        packed_params[world, 0],
                        packed_params[world, 1],
                        packed_params[world, 2],
                    )
                    energy -= body.mass * wp.dot(position, acceleration)
                if include_kinetic_energy:
                    velocity = linear_part(point_column(motion.velocity, position))
                    omega = wp.transpose(motion.rotation) * angular_part(
                        motion.velocity
                    )
                    energy += half * (
                        body.mass * wp.dot(velocity, velocity)
                        + wp.dot(omega, body.inertia_com * omega)
                    )
        for joint in range(dynamics_workspace.scalar_joint_offsets.shape[0]):
            index = dynamics_workspace.scalar_joint_offsets[joint, 0]
            field = dynamics_workspace.scalar_joint_offsets[joint, 2]
            stiffness = packed_params[world, field + layout.STIFFNESS]
            damping = packed_params[world, field + layout.DAMPING]
            rest = packed_params[world, field + layout.REST]
            if operation_id == _STIFFNESS:
                dynamics_workspace.terms[world, index * num_dofs + index] += stiffness
            if operation_id == _DAMPING:
                dynamics_workspace.terms[world, index * num_dofs + index] += damping
            if include_kinetic_energy:
                rate = packed_params[world, speed + index]
                energy += (
                    half * packed_params[world, field + layout.ARMATURE] * rate * rate
                )
            if include_elastic_energy:
                energy += (
                    half
                    * stiffness
                    * rest
                    * (rest - packed_params[world, configuration_offset + index])
                )
            dynamics_workspace.terms[world, num_dofs * num_dofs + index] = (
                damping * packed_params[world, speed + index]
            )
        if operation_id == _STIFFNESS or operation_id == _DAMPING:
            for entry in range(num_dofs * num_dofs):
                output[world, entry] = type(output[0, 0])(
                    dynamics_workspace.terms[world, entry]
                )
        if (
            include_elastic_energy
            or operation_id == _ELASTIC_FORCE
            or operation_id == _DAMPING_FORCE
        ):
            for entry in range(dynamics_workspace.impedance_entries.shape[0]):
                pair = dynamics_workspace.impedance_entries[entry]
                dynamics_workspace.terms[world, num_dofs * num_dofs + pair[0]] += (
                    dynamics_workspace.impedance_coefficients[entry][1]
                    * packed_params[world, speed + pair[1]]
                )
            for j in range(num_dofs):
                loss = dynamics_workspace.terms[world, num_dofs * num_dofs + j]
                restoring = dynamics_workspace.terms[world, passive + j] - loss
                if include_elastic_energy:
                    preload = zero
                    if dynamics_workspace.impedance_preload.shape[0] > 0:
                        preload = dynamics_workspace.impedance_preload[j]
                    energy += (
                        half
                        * packed_params[world, configuration_offset + j]
                        * (restoring - preload)
                    )
                elif operation_id == _ELASTIC_FORCE:
                    output[world, j] = type(output[0, 0])(restoring)
                else:
                    output[world, j] = type(output[0, 0])(loss)
        if (
            include_elastic_energy
            or include_kinetic_energy
            or include_gravitational_energy
        ):
            output[world, 0] = type(output[0, 0])(energy)
    for j in range(output.shape[1]):
        if not wp.isfinite(output[world, j]):
            valid = False
    status_codes[world] = wp.where(valid, 0, _INVALID_INPUT)
    if not valid:
        for j in range(output.shape[1]):
            output[world, j] = type(output[0, 0])(wp.nan)
