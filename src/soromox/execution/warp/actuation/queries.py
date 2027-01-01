# ruff: noqa: UP018
"""Project routed and geared coordinate efforts in native Warp arrays."""

from collections.abc import Callable
from typing import Any

import numpy as np
import warp as wp

from ....model import Model
from ...actuation import layout
from ...actuation.queries import ActuationTerms
from ...arrays import Control, Parameters, State
from ...runtime import ModelRuntime
from ...status import OPERATION_IDS, Status
from .. import groups as batches
from ..fields import bind_fields
from ..mechanics.frame_response import frame_response
from ..operands import gather
from ..scheduling import commands as submit


@wp.struct
class _ProjectionLayout:
    """Static device tables for one model, ordered by channel then node."""

    channels: wp.array2d[int]
    scales: wp.array2d[wp.float64]
    limits: wp.array2d[wp.float64]
    node_indices: wp.array2d[int]
    nodes: wp.array2d[wp.float64]
    basis: wp.array3d[wp.float64]
    profile_indices: wp.array2d[int]
    time_constant_start: int
    length_start: int
    reference_strain_start: int


@wp.func
def _conversion(
    projection_layout: _ProjectionLayout,
    params: wp.array[Any],
    world: int,
    channel: int,
) -> wp.float64:
    """Read a signed extension or volume conversion.

    Args:
        projection_layout: Static channel metadata.
        params: Physical fields.
        world: Model row.
        channel: Effort channel.

    Returns:
        Scale relative to shortening, including editable area.
    """
    index = int(projection_layout.scales[channel, 1])
    if index >= 0:
        area = params[index].values
        value = wp.float64(area[world % area.shape[0]])
        return wp.where(value > wp.float64(0.0), -value, wp.float64(wp.nan))
    return projection_layout.scales[channel, 0]


@wp.func
def _integrate_tendon(
    projection_layout: _ProjectionLayout,
    params: wp.array[Any],
    q: wp.array2d[Any],
    v: wp.array2d[Any],
    acceleration_bias: wp.array2d[wp.float64],
    local_world_id: int,
    channel_index: int,
    column: int,
    multiplier: wp.float64,
    actuation_matrix: wp.array3d[Any],
) -> wp.float64:
    """Project the material tangent by virtual work along one tendon.

    Args:
        projection_layout: Quadrature, channel indices and local strain modes.
        params: Physical fields in layout order.
        q: Generalized coordinates.
        v: Generalized velocities.
        acceleration_bias: Optional convective acceleration output.
        local_world_id: Row within this model.
        channel_index: Effort column owned by the calling thread.
        column: Destination effort column or zero for direct projection.
        multiplier: Effort and conversion factor for direct projection.
        actuation_matrix: Output projection in velocity order.

    Returns:
        Signed shortening in meters.
    """
    coordinate = wp.float64(0.0)
    first_node = projection_layout.channels[channel_index, layout.NODE_START]
    stop_node = projection_layout.channels[channel_index, layout.NODE_STOP]
    for node in range(first_node, stop_node):
        link_index = projection_layout.node_indices[node, layout.LINK_INDEX]
        q_start = projection_layout.node_indices[node, layout.Q_START]
        v_start = projection_layout.node_indices[node, layout.V_START]
        num_modes = projection_layout.node_indices[node, layout.NUM_MODES]
        lengths = params[projection_layout.length_start + link_index].values
        reference_strain = params[
            projection_layout.reference_strain_start + link_index
        ].values
        length = wp.float64(lengths[local_world_id % lengths.shape[0]])
        scale = wp.float64(1.0)
        if projection_layout.node_indices[node, layout.NORMALIZE] != 0:
            scale = scale / length
        reference_start = (local_world_id * 6) % reference_strain.shape[0]
        slope = wp.vec3d(
            wp.float64(0.0),
            projection_layout.nodes[node, 4],
            projection_layout.nodes[node, 5],
        )
        offset = (
            wp.vec3d(
                wp.float64(0.0),
                projection_layout.nodes[node, 2],
                projection_layout.nodes[node, 3],
            )
            + length * projection_layout.nodes[node, 1] * slope
        )
        if projection_layout.nodes[node, 7] == wp.float64(1.0):
            slope = slope / length
            offset = wp.vec3d(
                wp.float64(0.0),
                projection_layout.nodes[node, 2],
                projection_layout.nodes[node, 3],
            )
        elif projection_layout.nodes[node, 7] == wp.float64(2.0):
            frequency = projection_layout.nodes[node, 4]
            angle = (
                projection_layout.nodes[node, 3]
                + length * projection_layout.nodes[node, 1] * frequency
            )
            y = projection_layout.nodes[node, 2] * wp.cos(angle)
            z = projection_layout.nodes[node, 2] * wp.sin(angle)
            offset = wp.vec3d(wp.float64(0.0), y, z)
            slope = wp.vec3d(wp.float64(0.0), -frequency * z, frequency * y)
        if projection_layout.profile_indices.shape[0] > 0:
            field_index = projection_layout.profile_indices[node, 0]
            if field_index >= 0:
                field = params[field_index]
                base = (local_world_id * field.width) % field.values.shape[
                    0
                ] + projection_layout.profile_indices[node, 1]
                offset = wp.vec3d(
                    wp.float64(0.0),
                    wp.float64(field.values[base]),
                    wp.float64(field.values[base + 1]),
                )
                slope = (
                    wp.vec3d(
                        wp.float64(0.0),
                        wp.float64(field.values[base + 2]),
                        wp.float64(field.values[base + 3]),
                    )
                    / length
                )
        curvature = wp.vec3d()
        extension = wp.vec3d()
        for axis in range(3):
            curvature[axis] = wp.float64(reference_strain[reference_start + axis])
            extension[axis] = wp.float64(reference_strain[reference_start + axis + 3])
            for mode in range(num_modes):
                value = wp.float64(q[local_world_id, q_start + mode])
                curvature[axis] += (
                    scale * projection_layout.basis[node, mode, axis] * value
                )
                extension[axis] += projection_layout.basis[node, mode, axis + 3] * value
        direction = projection_layout.nodes[node, 6]
        tangent = direction * (extension + wp.cross(curvature, offset)) + slope
        size = wp.length(tangent)
        weight = -length * projection_layout.nodes[node, 0]
        if length <= wp.float64(0.0) or size <= wp.float64(0.0):
            weight = wp.float64(wp.nan)
        coordinate += weight * size
        if acceleration_bias.shape[0] > 0:
            # Strain is affine in the modal amplitudes. The transverse
            # component of the tangent rate supplies the norm curvature.
            angular = wp.vec3d()
            linear = wp.vec3d()
            for mode in range(num_modes):
                rate = wp.float64(v[local_world_id, v_start + mode])
                for axis in range(3):
                    angular[axis] += (
                        rate * scale * projection_layout.basis[node, mode, axis]
                    )
                    linear[axis] += rate * projection_layout.basis[node, mode, axis + 3]
            change = linear + wp.cross(angular, offset)
            unit = tangent / size
            transverse = change - unit * wp.dot(unit, change)
            acceleration_bias[local_world_id, channel_index] += (
                weight
                * wp.dot(transverse, transverse)
                / size
                * _conversion(projection_layout, params, local_world_id, channel_index)
            )
        force = weight * direction * wp.normalize(tangent)
        moment = wp.cross(offset, force)
        for mode in range(num_modes):
            contribution = wp.float64(0.0)
            for axis in range(3):
                contribution += (
                    moment[axis] * scale * projection_layout.basis[node, mode, axis]
                    + force[axis] * projection_layout.basis[node, mode, axis + 3]
                )
            actuation_matrix[local_world_id, v_start + mode, column] += type(q[0, 0])(
                multiplier * contribution
            )
    return coordinate


@wp.kernel
def evaluate_actuation_kernel(
    projection_layout: _ProjectionLayout,
    params: wp.array[Any],
    q: wp.array2d[Any],
    v: wp.array2d[Any],
    acceleration_bias: wp.array2d[wp.float64],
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
        projection_layout: Device layout with command and effort bounds.
        params: Gear, time constant, length and reference strain fields.
        q: Generalized coordinates.
        v: Generalized velocities.
        acceleration_bias: Optional convective acceleration output.
        actuator_state: Current filter values.
        commands: Command fields in channel order.
        has_control: Read commands when supplied.
        compute_efforts: Apply command bounds, filters and effort bounds.
        actuation_matrix: Signed force projection.
        transmission_coordinates: Geared coordinates or routed displacements.
        effort: Limited effort channels.
        actuator_state_dot: Continuous filter derivatives.
    """
    local_world_id, channel_index = wp.tid()
    column = channel_index
    multiplier = wp.float64(1.0)
    if compute_efforts:
        command = wp.float64(0.0)
        if has_control:
            values = commands[channel_index].values
            command = wp.float64(values[local_world_id % values.shape[0]])
        value = wp.clamp(
            command,
            projection_layout.limits[channel_index, 0],
            projection_layout.limits[channel_index, 1],
        )
        actuator_state_index = projection_layout.channels[
            channel_index, layout.FILTER_INDEX
        ]
        if actuator_state_index >= 0:
            time_constants = params[
                projection_layout.time_constant_start + actuator_state_index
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
            value,
            projection_layout.limits[channel_index, 2],
            projection_layout.limits[channel_index, 3],
        )
        if not wp.isfinite(command) or not wp.isfinite(value):
            limited = wp.float64(wp.nan)
        effort[local_world_id, channel_index] = type(q[0, 0])(limited)
        column = 0
        multiplier = limited * _conversion(
            projection_layout, params, local_world_id, channel_index
        )
        if not wp.isfinite(multiplier):
            effort[local_world_id, channel_index] = type(q[0, 0])(wp.nan)
    gear_index = projection_layout.channels[channel_index, layout.GEAR_INDEX]
    if gear_index >= 0:
        gears = params[gear_index].values
        gear = type(q[0, 0])(gears[local_world_id % gears.shape[0]])
        if gear == type(gear)(0.0):
            gear = type(gear)(wp.nan)
        q_index = projection_layout.channels[channel_index, layout.COORDINATE_Q]
        v_index = projection_layout.channels[channel_index, layout.COORDINATE_V]
        actuation_matrix[local_world_id, v_index, column] += (
            type(gear)(multiplier) * gear
        )
        transmission_coordinates[local_world_id, channel_index] = (
            gear * q[local_world_id, q_index]
        )
    else:
        coordinate = _integrate_tendon(
            projection_layout,
            params,
            q,
            v,
            acceleration_bias,
            local_world_id,
            channel_index,
            column,
            multiplier,
            actuation_matrix,
        )
        transmission_coordinates[local_world_id, channel_index] = type(q[0, 0])(
            coordinate
        )


@wp.kernel
def project_actuation_kernel(
    world_ids: wp.array[int],
    v: wp.array2d[Any],
    actuation_matrix: wp.array3d[Any],
    transmission_coordinates: wp.array2d[Any],
    effort: wp.array2d[Any],
    actuator_state_dot: wp.array2d[Any],
    external_force: wp.array2d[Any],
    accumulate_generalized_force: bool,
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
        accumulate_generalized_force: Read the accumulated force from column zero.
        generalized_force: Total load.
        transmission_rates: Transmission velocities.
        status_codes: Global status buffer.
    """
    local_world_id = wp.tid()
    valid = bool(True)
    num_dofs = v.shape[1]
    num_efforts = effort.shape[1]
    columns = actuation_matrix.shape[2]
    for dof in range(num_dofs):
        value = type(v[0, 0])(
            external_force[local_world_id % external_force.shape[0], dof]
        )
        if accumulate_generalized_force and columns > 0:
            value += actuation_matrix[local_world_id, dof, 0]
        for channel_index in range(0 if accumulate_generalized_force else num_efforts):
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
            for channel_index in range(columns):
                actuation_matrix[local_world_id, dof, channel_index] = missing
        for channel_index in range(num_efforts):
            transmission_coordinates[local_world_id, channel_index] = missing
            transmission_rates[local_world_id, channel_index] = missing
        for index in range(actuator_state_dot.shape[1]):
            actuator_state_dot[local_world_id, index] = missing


@wp.kernel
def _fixed_ratio_kernel(
    q: wp.array2d[Any],
    channel: int,
    position: int,
    velocity: int,
    ratio: wp.float64,
    accumulate_generalized_force: bool,
    effort: wp.array2d[Any],
    matrix: wp.array3d[Any],
    coordinates: wp.array2d[Any],
) -> None:
    """Accumulate one fixed ratio or offset for every world.

    Args:
        q: Configuration.
        channel: Output index.
        position: Position index, negative for an offset.
        velocity: Tangent column.
        ratio: Signed ratio or constant offset.
        accumulate_generalized_force: Accumulate generalized forces.
        effort: Channel efforts.
        matrix: Projection columns.
        coordinates: Signed displacements.

    Returns:
        None. Accumulate in place.
    """
    w = wp.tid()
    value = ratio
    if position >= 0:
        value *= wp.float64(q[w, position])
        if accumulate_generalized_force:
            matrix[w, velocity, 0] += type(q[w, position])(ratio) * effort[w, channel]
        else:
            matrix[w, velocity, channel] += type(q[w, position])(ratio)
    coordinates[w, channel] += type(coordinates[w, channel])(value)


@wp.kernel
def _chord_kernel(
    inlet_pose: wp.array3d[Any],
    outlet_pose: wp.array3d[Any],
    inlet_jacobian: wp.array3d[Any],
    outlet_jacobian: wp.array3d[Any],
    inlet_velocity: wp.array2d[wp.float64],
    outlet_velocity: wp.array2d[wp.float64],
    inlet_bias_acceleration: wp.array2d[wp.float64],
    outlet_bias_acceleration: wp.array2d[wp.float64],
    acceleration_bias: wp.array2d[wp.float64],
    projection_layout: _ProjectionLayout,
    params: wp.array[Any],
    accumulate_generalized_force: bool,
    effort: wp.array2d[Any],
    channel: int,
    matrix: wp.array3d[Any],
    coordinates: wp.array2d[Any],
) -> None:
    """Accumulate shortening across a straight span between two frame origins.

    Args:
        inlet_pose: Entrance poses.
        outlet_pose: Exit poses.
        inlet_jacobian: Entrance Jacobians.
        outlet_jacobian: Exit Jacobians.
        inlet_velocity: Entrance frame velocity.
        outlet_velocity: Exit frame velocity.
        inlet_bias_acceleration: Entrance frame convective acceleration.
        outlet_bias_acceleration: Exit frame convective acceleration.
        acceleration_bias: Optional signed transmission acceleration output.
        projection_layout: Static transmission tables.
        params: Physical fields.
        accumulate_generalized_force: Accumulate generalized forces.
        effort: Channel efforts.
        channel: Effort index.
        matrix: Projection columns.
        coordinates: Signed displacements.

    Returns:
        None. Update the selected column and coordinate.
    """
    w = wp.tid()
    delta = wp.vec3d()
    for i in range(3):
        delta[i] = wp.float64(outlet_pose[w, i, 3]) - wp.float64(inlet_pose[w, i, 3])
    length = wp.length(delta)
    if length == wp.float64(0.0):
        length = wp.float64(wp.nan)
    coordinates[w, channel] -= type(coordinates[w, channel])(length)
    if acceleration_bias.shape[0] > 0:
        relative = wp.vec3d()
        bias = wp.vec3d()
        for i in range(3):
            relative[i] = outlet_velocity[w, i + 3] - inlet_velocity[w, i + 3]
            bias[i] = (
                outlet_bias_acceleration[w, i + 3] - inlet_bias_acceleration[w, i + 3]
            )
        unit = delta / length
        transverse = relative - unit * wp.dot(unit, relative)
        acceleration_bias[w, channel] -= _conversion(
            projection_layout, params, w, channel
        ) * (wp.dot(unit, bias) + wp.dot(transverse, transverse) / length)
    multiplier = wp.float64(1.0)
    column = channel
    if accumulate_generalized_force:
        multiplier = wp.float64(effort[w, channel]) * _conversion(
            projection_layout, params, w, channel
        )
        column = 0
    for j in range(matrix.shape[1]):
        change = wp.float64(0.0)
        for i in range(3):
            change += delta[i] * wp.float64(
                inlet_jacobian[w, 3 + i, j] - outlet_jacobian[w, 3 + i, j]
            )
        matrix[w, j, column] += type(coordinates[w, channel])(
            multiplier * change / length
        )


@wp.kernel
def _scale_kernel(
    fields: wp.array[Any],
    area_index: int,
    scale: wp.float64,
    channel: int,
    matrix: wp.array3d[Any],
    coordinates: wp.array2d[Any],
) -> None:
    """Convert shortening into extension or displaced volume.

    Args:
        fields: Editable physical fields.
        area_index: Index of the chamber area, or minus one for fixed scale.
        scale: Fixed geometric conversion.
        channel: Output index.
        matrix: Projection columns.
        coordinates: Signed displacements.

    Returns:
        None. Scale the output and its derivative together.
    """
    w = wp.tid()
    factor = scale
    if area_index >= 0:
        area = fields[area_index].values
        factor = -wp.float64(area[w % area.shape[0]])
    if factor >= wp.float64(0.0):
        factor = wp.float64(wp.nan)
    coordinates[w, channel] *= type(coordinates[w, channel])(factor)
    for j in range(matrix.shape[1]):
        matrix[w, j, channel] *= type(coordinates[w, channel])(factor)


@wp.kernel(enable_backward=False)
def _validate_route_length_kernel(
    link_length: wp.array[Any],
    reference_link_length: wp.float64,
    allowed_length_increment: wp.float64,
    relative_tolerance: wp.float64,
    world_ids: wp.array[int],
    status_codes: wp.array[int],
) -> None:
    """Report a displaced prescribed outlet for each affected world.

    Args:
        link_length: Current lengths in local order.
        reference_link_length: Link length at declaration.
        allowed_length_increment: Allowed increment or zero for sloped lines.
        relative_tolerance: Relative tolerance for the runtime precision.
        world_ids: Optional local to global row map.
        status_codes: Sticky status in global order.

    Returns:
        None. Record invalid input for disconnected spans.
    """
    world = wp.tid()
    current_length = wp.float64(link_length[world % link_length.shape[0]])
    length_change = current_length - reference_link_length
    if allowed_length_increment > wp.float64(0.0):
        length_change -= (
            wp.round(length_change / allowed_length_increment)
            * allowed_length_increment
        )
    if not (
        current_length > wp.float64(0.0)
        and wp.abs(length_change)
        <= relative_tolerance * wp.max(current_length, reference_link_length)
    ):
        index = world
        if world_ids:
            index = world_ids[world]
        status_codes[index] = 1


def _validate_route_length(
    link_length: wp.array,
    reference_link_length: float,
    allowed_length_increment: float,
    status_codes: wp.array,
    world_ids: wp.array | None = None,
) -> None:
    """Check prescribed route continuity on the current_length stream.

    Args:
        link_length: Shared or per-world lengths.
        reference_link_length: Original length in metres.
        allowed_length_increment: Length per turn or zero for a fixed length.
        status_codes: Actuation status storage.
        world_ids: Optional mapping for heterogeneous batches.

    Returns:
        None. Record disconnected outlets in status_codes.
    """
    relative_tolerance = (
        1e-10 if link_length.dtype == wp.float64 else 8 * np.finfo(np.float32).eps
    )
    submit.launch(
        _validate_route_length_kernel,
        status_codes.size if world_ids is None else world_ids.size,
        inputs=[
            link_length,
            wp.float64(reference_link_length),
            wp.float64(allowed_length_increment),
            wp.float64(relative_tolerance),
            world_ids,
            status_codes,
        ],
        device=link_length.device,
    )


def span_outlet_status(
    runtime: ModelRuntime,
    link_length: wp.array,
    reference_link_length: float,
    allowed_length_increment: float,
) -> Status:
    """Report incompatible material outlets for geometry queries.

    Args:
        runtime: Query runtime.
        link_length: Shared or per-world link lengths.
        reference_link_length: Original length.
        allowed_length_increment: Allowed length increment, zero for a fixed length.

    Returns:
        Per-world actuation status.
    """
    status = runtime.status()
    status_codes = wp.zeros_like(status.code)
    _validate_route_length(
        link_length, reference_link_length, allowed_length_increment, status_codes
    )
    status.record(status_codes, OPERATION_IDS["actuation"])
    return status


def _bind_group(runtime: ModelRuntime, model: Model) -> Callable:
    """Upload static channel and routing tables once for a model group.

    Args:
        runtime: Selected Warp runtime.
        model: Mechanism shared by the group.

    Returns:
        Evaluator with editable physical fields and commands.
    """
    device = runtime.device
    ids = runtime.groups[model]
    world_ids = wp.array(ids, dtype=int, device=device)
    num_worlds, num_dofs, num_efforts = (
        len(ids),
        model.num_generalized_velocities,
        model.num_efforts,
    )
    zero_load = wp.zeros((1, num_dofs), dtype=wp.float64, device=device)
    if num_efforts:
        host = layout.actuation_layout(model)
        checks = layout.span_outlet_checks(model)
        projection_layout = _ProjectionLayout()
        projection_layout.channels = wp.array(host.channels, dtype=int, device=device)
        projection_layout.limits = wp.array(
            host.limits, dtype=wp.float64, device=device
        )
        projection_layout.node_indices = wp.array(
            host.node_indices, dtype=int, device=device
        )
        projection_layout.nodes = wp.array(host.nodes, dtype=wp.float64, device=device)
        projection_layout.basis = wp.array(host.basis, dtype=wp.float64, device=device)
        projection_layout.time_constant_start = len(host.gear_keys)
        projection_layout.length_start = projection_layout.time_constant_start + len(
            host.time_constant_keys
        )
        projection_layout.reference_strain_start = projection_layout.length_start + len(
            host.length_keys
        )
        areas = tuple(key for _, key, _ in host.scales if key is not None)
        area_indices = {
            key: projection_layout.reference_strain_start
            + len(host.reference_strain_keys)
            + i
            for i, key in enumerate(areas)
        }
        scales = [(1.0, -1.0)] * num_efforts
        for channel, key, scale in host.scales:
            scales[channel] = (scale, float(area_indices.get(key, -1)))
        projection_layout.scales = wp.array(scales, dtype=wp.float64, device=device)
        keys = (
            host.gear_keys
            + host.time_constant_keys
            + host.length_keys
            + host.reference_strain_keys
            + areas
        )
        if host.custom_profiles:
            indices = np.full((len(host.nodes), 2), -1, dtype=np.int32)
            for rows, key in host.custom_profiles:
                indices[rows, 0] = len(keys)
                indices[rows, 1] = 4 * np.arange(rows.stop - rows.start)
                keys += (key,)
            projection_layout.profile_indices = wp.array(
                indices, dtype=int, device=device
            )
        bind_params = bind_fields(runtime, keys)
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
        acceleration_bias: wp.array | None = None,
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
            acceleration_bias: Optional per-channel convective acceleration output for a homogeneous group.

        Returns:
            Outputs in local world order.
        """
        group = state[model]
        q, v, actuator_state = group.q, group.v, group.actuator_state
        if stage is not None and model in stage.projection:
            terms = stage.projection[model]
            (
                generalized_force,
                actuator_state_dot,
                matrix,
                coordinates,
                transmission_rates,
                effort,
            ) = terms
        else:
            coordinates = wp.empty(
                (num_worlds, num_efforts), dtype=v.dtype, device=device
            )
            transmission_rates, effort = (
                wp.empty_like(coordinates),
                wp.zeros_like(coordinates),
            )
            actuator_state_dot, generalized_force = (
                wp.zeros_like(actuator_state),
                wp.empty_like(v),
            )
            matrix = (
                generalized_force.reshape((num_worlds, num_dofs, 1))
                if compute_efforts and num_efforts and num_dofs
                else wp.empty(
                    (num_worlds, num_dofs, num_efforts), dtype=v.dtype, device=device
                )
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
                stage.projection[model] = terms
        if num_efforts:
            for link, period in checks:
                _validate_route_length(
                    params._leaves[model, link, "length"],
                    link.length,
                    period,
                    status_codes,
                    world_ids,
                )
            submit.zero(matrix)
            submit.zero(transmission_rates)
            fields = submit.fields(bind_params, params)
            has_control = compute_efforts and control is not None
            commands = submit.fields(bind_commands, control) if has_control else fields
            submit.launch(
                evaluate_actuation_kernel,
                dim=(num_worlds, num_efforts),
                inputs=[
                    projection_layout,
                    fields,
                    q,
                    v,
                    acceleration_bias,
                    actuator_state,
                    commands,
                    has_control,
                    compute_efforts,
                ],
                outputs=[matrix, coordinates, effort, actuator_state_dot],
                device=device,
            )
            for channel, position, velocity, ratio in host.fixed_ratios:
                submit.launch(
                    _fixed_ratio_kernel,
                    num_worlds,
                    inputs=[
                        q,
                        channel,
                        position,
                        velocity,
                        wp.float64(ratio),
                        compute_efforts,
                        effort,
                        matrix,
                        coordinates,
                    ],
                    device=device,
                )
            for channel, offset in host.coordinate_offsets:
                submit.launch(
                    _fixed_ratio_kernel,
                    num_worlds,
                    inputs=[
                        q,
                        channel,
                        -1,
                        -1,
                        wp.float64(offset),
                        compute_efforts,
                        effort,
                        matrix,
                        coordinates,
                    ],
                    device=device,
                )
            poses = {}
            for channel, start, end in host.chords:
                for frame in (start, end):
                    if frame not in poses:
                        poses[frame] = frame_response(params, state, frame, model)
                first, left, va, ba = poses[start]
                last, right, vb, bb = poses[end]
                submit.launch(
                    _chord_kernel,
                    num_worlds,
                    inputs=[
                        first,
                        last,
                        left,
                        right,
                        va,
                        vb,
                        ba,
                        bb,
                        acceleration_bias,
                        projection_layout,
                        fields,
                        compute_efforts,
                        effort,
                        channel,
                        matrix,
                        coordinates,
                    ],
                    device=device,
                )
            for channel, key, scale in () if compute_efforts else host.scales:
                submit.launch(
                    _scale_kernel,
                    num_worlds,
                    inputs=[
                        fields,
                        area_indices.get(key, -1),
                        wp.float64(scale),
                        channel,
                        matrix,
                        coordinates,
                    ],
                    device=device,
                )
        if stage is not None and not num_efforts and external_force is None:
            # A private stage can broadcast a single zero row to the solve.
            return terms._replace(generalized_force=zero_load)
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
                compute_efforts,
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

    has_efforts = any(model.num_efforts for model in runtime.groups)

    def evaluate(
        params: Parameters,
        state: State,
        control: Control | None,
        external_force: wp.array | dict | None,
        *,
        compute_efforts: bool,
        stage: Any = None,
        acceleration_bias: wp.array | None = None,
    ) -> tuple[dict[Model, ActuationTerms], Status]:
        """Evaluate the projection once per distinct model.

        Args:
            params: Physical fields.
            state: Mechanical and actuator state.
            control: Optional command channels.
            external_force: Additional generalized force.
            compute_efforts: Apply commands, filters and effort bounds.
            stage: Optional stage buffers reused across steps.
            acceleration_bias: Optional per-channel convective acceleration output for a homogeneous group.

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
            if has_efforts or external_force is not None:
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
                acceleration_bias=acceleration_bias,
            )
            for model, launch in launchers.items()
        }
        if stage is None or has_efforts or external_force is not None:
            status.record(status_codes, OPERATION_IDS["actuation"])
        return groups, status

    return evaluate


@wp.kernel
def _route_points_kernel(
    poses: wp.array4d[Any],
    length: wp.array[Any],
    nodes: wp.array2d[Any],
    samples: wp.array3d[Any],
    points: wp.array3d[Any],
) -> None:
    """Transform one sample per thread.

    Args:
        poses: Material frames.
        length: Reference length per world or shared.
        nodes: Prescribed node data.
        samples: Optional editable offsets at the end of the sample table.
        points: World coordinates.

    Returns:
        None. Write one position per thread.
    """
    w, i = wp.tid()
    distance = length[w % length.shape[0]] * nodes[i, 1]
    y = nodes[i, 2]
    z = nodes[i, 3]
    if samples.shape[0] > 0:
        index = samples.shape[1] - nodes.shape[0] + i
        y = samples[w % samples.shape[0], index, 0]
        z = samples[w % samples.shape[0], index, 1]
    elif nodes[i, 7] == type(y)(0.0):
        y += distance * nodes[i, 4]
        z += distance * nodes[i, 5]
    elif nodes[i, 7] == type(y)(2.0):
        angle = z + distance * nodes[i, 4]
        z = y * wp.sin(angle)
        y = y * wp.cos(angle)
    for j in range(3):
        points[w, i, j] = (
            poses[w, i, j, 3] + y * poses[w, i, j, 1] + z * poses[w, i, j, 2]
        )


def route_points(
    first: wp.array,
    second: wp.array,
    nodes: np.ndarray | None,
    samples: wp.array | None = None,
) -> wp.array:
    """Map transmission samples to world points.

    Args:
        first: Material poses or first chord pose.
        second: Reference lengths or last chord pose.
        nodes: Prescribed samples, or None for a chord.
        samples: Optional custom offsets and slopes per world.

    Returns:
        Batched world positions.
    """
    count = 2 if nodes is None else len(nodes)
    points = wp.empty(
        (first.shape[0], count, 3), device=first.device, dtype=first.dtype
    )
    if nodes is None:
        wp.copy(points[:, 0, :], first[:, :3, 3])
        wp.copy(points[:, 1, :], second[:, :3, 3])
    else:
        table = wp.array(nodes, dtype=first.dtype, device=first.device)
        if samples is None:
            samples = wp.empty((0, 0, 4), dtype=first.dtype, device=first.device)
        wp.launch(
            _route_points_kernel,
            points.shape[:2],
            inputs=[first, second, table, samples, points],
            device=first.device,
        )
    return points
