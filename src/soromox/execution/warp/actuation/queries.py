# ruff: noqa: UP018
"""Project prescribed tendon and geared joint efforts in native Warp arrays."""

from collections.abc import Callable
from functools import lru_cache
from typing import Any

import warp as wp

from ....model import Model
from ...actuation import layout
from ...actuation.queries import ActuationTerms
from ...arrays import Control, Parameters, State
from ...runtime import ModelRuntime
from ...status import Status
from ..operands import gather


@wp.struct
class _ProjectionLayout:
    """Static device tables for one model, ordered by channel then node."""

    channels: wp.array2d[int]
    limits: wp.array2d[wp.float64]
    node_indices: wp.array2d[int]
    nodes: wp.array2d[wp.float64]
    basis: wp.array3d[wp.float64]
    time_constant_start: int
    length_start: int
    reference_strain_start: int


@wp.struct
class _Field32:
    """View of a single precision input with one or many world rows."""

    values: wp.array[wp.float32]


@wp.struct
class _Field64:
    """View of a double precision input with one or many world rows."""

    values: wp.array[wp.float64]


@wp.func
def _integrate_tendon(
    plan: _ProjectionLayout,
    params: wp.array[Any],
    q: wp.array2d[Any],
    local_world_id: int,
    channel_index: int,
    actuation_matrix: wp.array3d[Any],
) -> wp.float64:
    """Project the material tangent by virtual work along one tendon.

    Args:
        plan: Quadrature, channel indices and local strain modes.
        params: Physical fields in layout order.
        q: Generalized coordinates.
        local_world_id: Row within this model.
        channel_index: Effort column owned by the calling thread.
        actuation_matrix: Output projection in velocity order.

    Returns:
        Signed shortening in meters.
    """
    coordinate = wp.float64(0.0)
    first_node = plan.channels[channel_index, layout.NODE_START]
    stop_node = plan.channels[channel_index, layout.NODE_STOP]
    for node in range(first_node, stop_node):
        link_index = plan.node_indices[node, layout.LINK_INDEX]
        q_start = plan.node_indices[node, layout.Q_START]
        v_start = plan.node_indices[node, layout.V_START]
        num_modes = plan.node_indices[node, layout.NUM_MODES]
        lengths = params[plan.length_start + link_index].values
        reference_strain = params[plan.reference_strain_start + link_index].values
        length = wp.float64(lengths[local_world_id % lengths.shape[0]])
        reference_start = (local_world_id * 6) % reference_strain.shape[0]
        slope = wp.vec3d(wp.float64(0.0), plan.nodes[node, 4], plan.nodes[node, 5])
        offset = (
            wp.vec3d(wp.float64(0.0), plan.nodes[node, 2], plan.nodes[node, 3])
            + length * plan.nodes[node, 1] * slope
        )
        curvature = wp.vec3d()
        extension = wp.vec3d()
        for axis in range(3):
            curvature[axis] = wp.float64(reference_strain[reference_start + axis])
            extension[axis] = wp.float64(reference_strain[reference_start + axis + 3])
            for mode in range(num_modes):
                value = wp.float64(q[local_world_id, q_start + mode])
                curvature[axis] += plan.basis[node, mode, axis] * value
                extension[axis] += plan.basis[node, mode, axis + 3] * value
        direction = plan.nodes[node, 6]
        tangent = direction * (extension + wp.cross(curvature, offset)) + slope
        size = wp.length(tangent)
        weight = -length * plan.nodes[node, 0]
        if length <= wp.float64(0.0) or size <= wp.float64(0.0):
            weight = wp.float64(wp.nan)
        coordinate += weight * size
        force = weight * direction * wp.normalize(tangent)
        moment = wp.cross(offset, force)
        for mode in range(num_modes):
            contribution = wp.float64(0.0)
            for axis in range(3):
                contribution += (
                    moment[axis] * plan.basis[node, mode, axis]
                    + force[axis] * plan.basis[node, mode, axis + 3]
                )
            actuation_matrix[local_world_id, v_start + mode, channel_index] += type(
                q[0, 0]
            )(contribution)
    return coordinate


@wp.kernel
def evaluate_actuation_kernel(
    plan: _ProjectionLayout,
    params: wp.array[Any],
    q: wp.array2d[Any],
    actuator_state: wp.array2d[Any],
    commands: wp.array[Any],
    has_control: bool,
    compute_efforts: bool,
    actuation_matrix: wp.array3d[Any],
    transmission_coordinates: wp.array2d[Any],
    effort: wp.array2d[Any],
    actuator_state_dot: wp.array2d[Any],
) -> None:
    """Evaluate one transmission column per world and channel.

    Args:
        plan: Device layout with command and effort bounds.
        params: Gear, time constant, length and reference strain fields.
        q: Generalized coordinates.
        actuator_state: Current filter values.
        commands: Command fields in channel order.
        has_control: Read commands when supplied.
        compute_efforts: Apply command bounds, filters and effort bounds.
        actuation_matrix: Signed force projection.
        transmission_coordinates: Geared joint positions or tendon shortening.
        effort: Limited effort channels.
        actuator_state_dot: Continuous filter derivatives.
    """
    local_world_id, channel_index = wp.tid()
    gear_index = plan.channels[channel_index, layout.GEAR_INDEX]
    if gear_index >= 0:
        gears = params[gear_index].values
        gear = gears[local_world_id % gears.shape[0]]
        if gear == type(gear)(0.0):
            gear = type(gear)(wp.nan)
        q_index = plan.channels[channel_index, layout.JOINT_Q]
        v_index = plan.channels[channel_index, layout.JOINT_V]
        actuation_matrix[local_world_id, v_index, channel_index] = gear
        transmission_coordinates[local_world_id, channel_index] = (
            gear * q[local_world_id, q_index]
        )
    else:
        coordinate = _integrate_tendon(
            plan, params, q, local_world_id, channel_index, actuation_matrix
        )
        transmission_coordinates[local_world_id, channel_index] = type(q[0, 0])(
            coordinate
        )
    if compute_efforts:
        command = wp.float64(0.0)
        if has_control:
            values = commands[channel_index].values
            command = wp.float64(values[local_world_id % values.shape[0]])
        value = wp.clamp(
            command, plan.limits[channel_index, 0], plan.limits[channel_index, 1]
        )
        actuator_state_index = plan.channels[channel_index, layout.FILTER_INDEX]
        if actuator_state_index >= 0:
            time_constants = params[
                plan.time_constant_start + actuator_state_index
            ].values
            time_constant = wp.float64(
                time_constants[local_world_id % time_constants.shape[0]]
            )
            current = wp.float64(actuator_state[local_world_id, actuator_state_index])
            if time_constant <= wp.float64(0.0) or not wp.isfinite(time_constant):
                value = wp.float64(wp.nan)
            actuator_state_dot[local_world_id, actuator_state_index] = type(q[0, 0])(
                (value - current) / time_constant
            )
            value = current
        limited = wp.clamp(
            value, plan.limits[channel_index, 2], plan.limits[channel_index, 3]
        )
        if not wp.isfinite(command) or not wp.isfinite(value):
            limited = wp.float64(wp.nan)
        effort[local_world_id, channel_index] = type(q[0, 0])(limited)


@wp.kernel
def project_actuation_kernel(
    actuation_matrix: wp.array3d[Any],
    transmission_coordinates: wp.array2d[Any],
    v: wp.array2d[Any],
    effort: wp.array2d[Any],
    external_force: wp.array2d[Any],
    actuator_state_dot: wp.array2d[Any],
    world_ids: wp.array[int],
    generalized_force: wp.array2d[Any],
    transmission_rates: wp.array2d[Any],
    status_codes: wp.array[int],
) -> None:
    """Compute power conjugate rates and forces in each world.

    Args:
        actuation_matrix: Effort projection.
        transmission_coordinates: Signed transmission coordinates.
        v: Generalized velocity.
        effort: Limited effort channels.
        external_force: Additional generalized force.
        actuator_state_dot: Filter derivatives.
        world_ids: Global world order.
        generalized_force: Total load.
        transmission_rates: Transmission velocities.
        status_codes: Global status buffer.
    """
    local_world_id = wp.tid()
    valid = bool(True)
    num_dofs = v.shape[1]
    num_efforts = actuation_matrix.shape[2]
    for dof in range(num_dofs):
        value = external_force[local_world_id % external_force.shape[0], dof]
        for channel_index in range(num_efforts):
            entry = actuation_matrix[local_world_id, dof, channel_index]
            value += entry * effort[local_world_id, channel_index]
            transmission_rates[local_world_id, channel_index] += (
                entry * v[local_world_id, dof]
            )
        generalized_force[local_world_id, dof] = value
        valid = valid and wp.isfinite(value)
    for channel_index in range(num_efforts):
        valid = (
            valid
            and wp.isfinite(transmission_coordinates[local_world_id, channel_index])
            and wp.isfinite(transmission_rates[local_world_id, channel_index])
            and wp.isfinite(effort[local_world_id, channel_index])
        )
    for index in range(actuator_state_dot.shape[1]):
        valid = valid and wp.isfinite(actuator_state_dot[local_world_id, index])
    if not valid:
        status_codes[world_ids[local_world_id]] = 1
        missing = type(v[0, 0])(wp.nan)
        for dof in range(num_dofs):
            generalized_force[local_world_id, dof] = missing
            for channel_index in range(num_efforts):
                actuation_matrix[local_world_id, dof, channel_index] = missing
        for channel_index in range(num_efforts):
            transmission_coordinates[local_world_id, channel_index] = missing
            transmission_rates[local_world_id, channel_index] = missing
        for index in range(actuator_state_dot.shape[1]):
            actuator_state_dot[local_world_id, index] = missing


def _bind_fields(runtime: ModelRuntime, keys: tuple[tuple, ...]) -> Callable:
    """Cache the device view table while its source buffers remain bound.

    Args:
        runtime: Device and precision.
        keys: Fields in the order expected by the kernel.

    Returns:
        Accessor that reads in-place edits and rebinds replaced operands.
    """
    field_type = _Field64 if runtime.dtype == "float64" else _Field32

    @lru_cache(maxsize=1)
    def bind(data: Parameters | Control) -> wp.array:
        """Upload array descriptors and retain the owner through the cache.

        Args:
            data: Physical fields or commands.

        Returns:
            Device array of contiguous field views.
        """
        fields = []
        for key in keys:
            field = field_type()
            field.values = data._leaves[key].flatten()
            fields.append(field)
        return wp.array(fields, dtype=field_type, device=runtime.device)

    return bind


def _bind_group(runtime: ModelRuntime, model: Model) -> Callable:
    """Upload static channel and routing tables once for a model group.

    Args:
        runtime: Selected Warp runtime.
        model: Mechanism shared by the group.

    Returns:
        Evaluator with editable physical fields and commands.
    """
    device = runtime.device
    dtype = getattr(wp, runtime.dtype)
    ids = runtime.groups[model]
    world_ids = wp.array(ids, dtype=int, device=device)
    num_worlds, num_dofs, num_efforts = (
        len(ids),
        model.num_generalized_velocities,
        model.num_efforts,
    )
    zero_load = wp.zeros((1, num_dofs), dtype=dtype, device=device)
    if num_efforts:
        host = layout.actuation_layout(model)
        plan = _ProjectionLayout()
        plan.channels = wp.array(host.channels, dtype=int, device=device)
        plan.limits = wp.array(host.limits, dtype=wp.float64, device=device)
        plan.node_indices = wp.array(host.node_indices, dtype=int, device=device)
        plan.nodes = wp.array(host.nodes, dtype=wp.float64, device=device)
        plan.basis = wp.array(host.basis, dtype=wp.float64, device=device)
        plan.time_constant_start = len(host.gear_keys)
        plan.length_start = plan.time_constant_start + len(host.time_constant_keys)
        plan.reference_strain_start = plan.length_start + len(host.length_keys)
        bind_params = _bind_fields(
            runtime,
            host.gear_keys
            + host.time_constant_keys
            + host.length_keys
            + host.reference_strain_keys,
        )
        bind_commands = _bind_fields(runtime, host.command_keys)

    def launch_actuation(
        params: Parameters,
        state: State,
        control: Control | None,
        external_force: wp.array | dict | None,
        status_codes: wp.array,
        *,
        compute_efforts: bool,
    ) -> ActuationTerms:
        """Launch the batched projection for this group.

        Args:
            params: Physical fields.
            state: Mechanical and actuator state.
            control: Optional command channels.
            external_force: Additional generalized force.
            status_codes: Diagnostics in global world order.
            compute_efforts: Apply commands, filters and effort bounds.

        Returns:
            Outputs in local world order.
        """
        group = state[model]
        q, v, actuator_state = group.q, group.v, group.actuator_state
        matrix = wp.zeros(
            (num_worlds, num_dofs, num_efforts), dtype=dtype, device=device
        )
        coordinates = wp.empty((num_worlds, num_efforts), dtype=dtype, device=device)
        transmission_rates, effort = (
            wp.zeros_like(coordinates),
            wp.zeros_like(coordinates),
        )
        actuator_state_dot, generalized_force = (
            wp.zeros_like(actuator_state),
            wp.empty_like(v),
        )
        if num_efforts:
            fields = bind_params(params)
            has_control = compute_efforts and control is not None
            commands = bind_commands(control) if has_control else fields
            wp.launch(
                evaluate_actuation_kernel,
                dim=(num_worlds, num_efforts),
                inputs=[
                    plan,
                    fields,
                    q,
                    actuator_state,
                    commands,
                    has_control,
                    compute_efforts,
                ],
                outputs=[matrix, coordinates, effort, actuator_state_dot],
                device=device,
            )
        load = external_force
        if load is None:
            load = zero_load
        elif isinstance(load, dict):
            load = load[model]
        elif len(runtime.groups) > 1 and load.shape[0] != 1:
            load = gather(load, ids, None)
        wp.launch(
            project_actuation_kernel,
            dim=num_worlds,
            inputs=[
                matrix,
                coordinates,
                v,
                effort,
                load,
                actuator_state_dot,
                world_ids,
            ],
            outputs=[generalized_force, transmission_rates, status_codes],
            device=device,
        )
        return ActuationTerms(
            generalized_force,
            actuator_state_dot,
            matrix,
            coordinates,
            transmission_rates,
        )

    return launch_actuation


def resolve(runtime: ModelRuntime) -> Callable:
    """Bind all model groups to native Warp evaluators.

    Args:
        runtime: Selected Warp runtime.

    Returns:
        Evaluator with shared world diagnostics.
    """
    launchers = {model: _bind_group(runtime, model) for model in runtime.groups}

    def evaluate(
        params: Parameters,
        state: State,
        control: Control | None,
        external_force: wp.array | dict | None,
        *,
        compute_efforts: bool,
    ) -> tuple[dict[Model, ActuationTerms], Status]:
        """Evaluate the projection once per distinct model.

        Args:
            params: Physical fields.
            state: Mechanical and actuator state.
            control: Optional command channels.
            external_force: Additional generalized force.
            compute_efforts: Apply commands, filters and effort bounds.

        Returns:
            Per-model outputs and global diagnostics.
        """
        status = runtime.status()
        status_codes = wp.zeros(runtime.num_worlds, dtype=int, device=runtime.device)
        groups = {
            model: launch(
                params,
                state,
                control,
                external_force,
                status_codes,
                compute_efforts=compute_efforts,
            )
            for model, launch in launchers.items()
        }
        status.record(status_codes, 10)
        return groups, status

    return evaluate
