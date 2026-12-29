# ruff: noqa: UP018
"""Project prescribed tendon and geared joint efforts in native Warp arrays."""

from collections.abc import Callable
from typing import Any

import warp as wp

from ....model import Model
from ...actuation import layout
from ...actuation.queries import ActuationTerms
from ...arrays import Control, Parameters, State
from ...runtime import ModelRuntime
from ...status import OPERATION_IDS, Status
from .. import commands as submit
from .. import groups as batches
from ..fields import bind_fields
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
        scale = wp.float64(1.0)
        if plan.node_indices[node, layout.NORMALIZE] != 0:
            scale = scale / length
        reference_start = (local_world_id * 6) % reference_strain.shape[0]
        slope = wp.vec3d(wp.float64(0.0), plan.nodes[node, 4], plan.nodes[node, 5])
        offset = (
            wp.vec3d(wp.float64(0.0), plan.nodes[node, 2], plan.nodes[node, 3])
            + length * plan.nodes[node, 1] * slope
        )
        if plan.nodes[node, 7] == wp.float64(1.0):
            slope = slope / length
            offset = wp.vec3d(wp.float64(0.0), plan.nodes[node, 2], plan.nodes[node, 3])
        elif plan.nodes[node, 7] == wp.float64(2.0):
            frequency = plan.nodes[node, 4]
            angle = plan.nodes[node, 3] + length * plan.nodes[node, 1] * frequency
            y = plan.nodes[node, 2] * wp.cos(angle)
            z = plan.nodes[node, 2] * wp.sin(angle)
            offset = wp.vec3d(wp.float64(0.0), y, z)
            slope = wp.vec3d(wp.float64(0.0), -frequency * z, frequency * y)
        curvature = wp.vec3d()
        extension = wp.vec3d()
        for axis in range(3):
            curvature[axis] = wp.float64(reference_strain[reference_start + axis])
            extension[axis] = wp.float64(reference_strain[reference_start + axis + 3])
            for mode in range(num_modes):
                value = wp.float64(q[local_world_id, q_start + mode])
                curvature[axis] += scale * plan.basis[node, mode, axis] * value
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
                    moment[axis] * scale * plan.basis[node, mode, axis]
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
    world_ids: wp.array[int],
    v: wp.array2d[Any],
    actuation_matrix: wp.array3d[Any],
    transmission_coordinates: wp.array2d[Any],
    effort: wp.array2d[Any],
    actuator_state_dot: wp.array2d[Any],
    external_force: wp.array2d[Any],
    generalized_force: wp.array2d[Any],
    transmission_rates: wp.array2d[Any],
    status_codes: wp.array[int],
) -> None:
    """Compute power conjugate rates and forces in each world.

    Args:
        world_ids: Global world order.
        v: Generalized velocity.
        actuation_matrix: Effort projection.
        transmission_coordinates: Signed transmission coordinates.
        effort: Limited effort channels.
        actuator_state_dot: Filter derivatives.
        external_force: Additional generalized force.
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


@wp.kernel
def _affine_kernel(
    q: wp.array2d[Any],
    channel: int,
    position: int,
    velocity: int,
    ratio: wp.float64,
    matrix: wp.array3d[Any],
    coordinates: wp.array2d[Any],
) -> None:
    """Accumulate one affine term for every world.

    Args:
        q: Configuration.
        channel: Output index.
        position: Position index, negative for an offset.
        velocity: Tangent column.
        ratio: Signed ratio or constant offset.
        matrix: Projection columns.
        coordinates: Signed displacements.

    Returns:
        None. Accumulate in place.
    """
    w = wp.tid()
    value = ratio
    if position >= 0:
        value *= wp.float64(q[w, position])
        matrix[w, velocity, channel] = type(q[w, position])(ratio)
    coordinates[w, channel] += type(coordinates[w, channel])(value)


@wp.kernel
def _chord_kernel(
    first: wp.array3d[Any],
    last: wp.array3d[Any],
    left: wp.array3d[Any],
    right: wp.array3d[Any],
    channel: int,
    matrix: wp.array3d[Any],
    coordinates: wp.array2d[Any],
) -> None:
    """Accumulate shortening across a straight span between two frame origins.

    Args:
        first: Entrance poses.
        last: Exit poses.
        left: Entrance Jacobians.
        right: Exit Jacobians.
        channel: Effort index.
        matrix: Projection columns.
        coordinates: Signed displacements.

    Returns:
        None. Update the selected column and coordinate.
    """
    w = wp.tid()
    delta = wp.vec3d()
    for i in range(3):
        delta[i] = wp.float64(last[w, i, 3]) - wp.float64(first[w, i, 3])
    length = wp.length(delta)
    if length == wp.float64(0.0):
        length = wp.float64(wp.nan)
    coordinates[w, channel] -= type(first[w, 0, 0])(length)
    for j in range(matrix.shape[1]):
        change = wp.float64(0.0)
        for i in range(3):
            change += delta[i] * wp.float64(left[w, 3 + i, j] - right[w, 3 + i, j])
        matrix[w, j, channel] += type(first[w, 0, 0])(change / length)


@wp.kernel
def _scale_kernel(
    area: wp.array[Any],
    pressure: bool,
    scale: wp.float64,
    channel: int,
    matrix: wp.array3d[Any],
    coordinates: wp.array2d[Any],
) -> None:
    """Convert shortening into extension or displaced volume.

    Args:
        area: Shared or world specific chamber areas.
        pressure: Read the editable area.
        scale: Fixed geometric conversion.
        channel: Output index.
        matrix: Projection columns.
        coordinates: Signed displacements.

    Returns:
        None. Scale the output and its derivative together.
    """
    w = wp.tid()
    factor = scale
    if pressure:
        factor = -wp.float64(area[w % area.shape[0]])
    if factor >= wp.float64(0.0):
        factor = wp.float64(wp.nan)
    coordinates[w, channel] *= type(coordinates[w, channel])(factor)
    for j in range(matrix.shape[1]):
        matrix[w, j, channel] *= type(coordinates[w, channel])(factor)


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
        bind_params = bind_fields(
            runtime,
            host.gear_keys
            + host.time_constant_keys
            + host.length_keys
            + host.reference_strain_keys,
        )
        bind_commands = bind_fields(runtime, host.command_keys)

    def launch_actuation(
        params: Parameters,
        state: State,
        control: Control | None,
        external_force: wp.array | dict | None,
        status_codes: wp.array,
        *,
        compute_efforts: bool,
        stage: Any = None,
    ) -> ActuationTerms:
        """Launch the batched projection for this group.

        Args:
            params: Physical fields.
            state: Mechanical and actuator state.
            control: Optional command channels.
            external_force: Additional generalized force.
            status_codes: Diagnostics in global world order.
            compute_efforts: Apply commands, filters and effort bounds.
            stage: Optional stage buffers reused across steps.

        Returns:
            Outputs in local world order.
        """
        group = state[model]
        q, v, actuator_state = group.q, group.v, group.actuator_state
        if stage is not None and model in stage.projection:
            terms, effort = stage.projection[model]
            (
                generalized_force,
                actuator_state_dot,
                matrix,
                coordinates,
                transmission_rates,
                effort,
            ) = terms
        else:
            matrix = wp.empty(
                (num_worlds, num_dofs, num_efforts), dtype=dtype, device=device
            )
            coordinates = wp.empty(
                (num_worlds, num_efforts), dtype=dtype, device=device
            )
            transmission_rates, effort = (
                wp.empty_like(coordinates),
                wp.zeros_like(coordinates),
            )
            actuator_state_dot, generalized_force = (
                wp.zeros_like(actuator_state),
                wp.empty_like(v),
            )
            terms = ActuationTerms(
                generalized_force,
                actuator_state_dot,
                matrix,
                coordinates,
                transmission_rates,
                effort,
            )
            if stage is not None:
                stage.projection[model] = (terms, effort)
        if num_efforts:
            submit.zero(matrix)
            submit.zero(transmission_rates)
            fields = submit.fields(bind_params, params)
            has_control = compute_efforts and control is not None
            commands = submit.fields(bind_commands, control) if has_control else fields
            submit.launch(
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
            for channel, position, velocity, ratio in host.affine:
                submit.launch(
                    _affine_kernel,
                    num_worlds,
                    inputs=[
                        q,
                        channel,
                        position,
                        velocity,
                        wp.float64(ratio),
                        matrix,
                        coordinates,
                    ],
                    device=device,
                )
            for channel, bias in host.biases:
                submit.launch(
                    _affine_kernel,
                    num_worlds,
                    inputs=[q, channel, -1, -1, wp.float64(bias), matrix, coordinates],
                    device=device,
                )
            for channel, start, end in host.chords:
                frames = [
                    query(params, state, f, errors="return")[0]
                    for query in (runtime.forward_kinematics, runtime.jacobian)
                    for f in (start, end)
                ]
                submit.launch(
                    _chord_kernel,
                    num_worlds,
                    inputs=[*frames, channel, matrix, coordinates],
                    device=device,
                )
            for channel, key, scale in host.scales:
                area = params._leaves[key] if key else q.flatten()
                submit.launch(
                    _scale_kernel,
                    num_worlds,
                    inputs=[
                        area,
                        key is not None,
                        wp.float64(scale),
                        channel,
                        matrix,
                        coordinates,
                    ],
                    device=device,
                )
        load = external_force
        if load is None:
            load = zero_load
        elif isinstance(load, dict):
            load = load[model]
        elif len(runtime.groups) > 1 and load.shape[0] != 1:
            load = gather(load, ids, None)
        submit.launch(
            project_actuation_kernel,
            dim=num_worlds,
            inputs=[
                world_ids,
                v,
                matrix,
                coordinates,
                effort,
                actuator_state_dot,
                load,
            ],
            outputs=[generalized_force, transmission_rates, status_codes],
            device=device,
        )
        return terms

    return launch_actuation


def resolve(runtime: ModelRuntime) -> Callable:
    """Bind all model groups to native Warp evaluators.

    Args:
        runtime: Selected Warp runtime.

    Returns:
        Evaluator with shared world diagnostics.
    """
    # A packed step binds the local runtimes. Avoid uploading every original
    # model's projection tables until a query needs individual groups.
    launchers = (
        {model: _bind_group(runtime, model) for model in runtime.groups}
        if len(runtime.groups) == 1
        else None
    )

    def evaluate(
        params: Parameters,
        state: State,
        control: Control | None,
        external_force: wp.array | dict | None,
        *,
        compute_efforts: bool,
        stage: Any = None,
    ) -> tuple[dict[Model, ActuationTerms], Status]:
        """Evaluate the projection once per distinct model.

        Args:
            params: Physical fields.
            state: Mechanical and actuator state.
            control: Optional command channels.
            external_force: Additional generalized force.
            compute_efforts: Apply commands, filters and effort bounds.
            stage: Optional stage buffers reused across steps.

        Returns:
            Per-model outputs and global diagnostics.
        """
        if (
            stage is None
            and not isinstance(external_force, wp.array)
            and batches.can_group(runtime)
        ):
            return batches.execute(
                runtime,
                "actuation_matrix",
                params,
                state,
                control,
                external_force,
                compute_efforts=compute_efforts,
            )
        nonlocal launchers
        if launchers is None:
            launchers = {model: _bind_group(runtime, model) for model in runtime.groups}
        if stage is None:
            status = runtime.status()
            status_codes = wp.zeros(
                runtime.num_worlds, dtype=int, device=runtime.device
            )
        else:
            status = stage.status
            status_codes = stage.validation_codes
            submit.zero(status_codes)
        groups = {
            model: launch(
                params,
                state,
                control,
                external_force,
                status_codes,
                compute_efforts=compute_efforts,
                stage=stage,
            )
            for model, launch in launchers.items()
        }
        status.record(status_codes, OPERATION_IDS["actuation"])
        return groups, status

    return evaluate
