# ruff: noqa: UP018
"""Physical equation assembly and tangent products."""

from typing import Any

import warp as wp

from ....model import (
    Closure,
    Model,
    TransmissionCoordinateConstraint,
)
from ...arrays import Parameters, State
from ...constraints import (
    ConstraintRows,
    EquationBlock,
    width,
)
from .. import commands as submit
from .. import groups
from ..math.lie_algebra import so3
from ..mechanics.frame_response import (
    frame_jacobian_column,
    frame_response,
    frame_velocity_and_bias,
)
from ..mechanics.kinematics import MotionWorkspace, reference_origin
from ..mechanics.workspace import _MechanicsBuffers


@wp.kernel(enable_backward=False)
def assemble_coordinate_constraint_kernel(
    first_world: int,
    q: wp.array2d[Any],
    position: int,
    velocity: int,
    sign: int,
    target: wp.float64,
    row: int,
    gap: wp.array2d[wp.float64],
    jacobian: wp.array3d[wp.float64],
) -> None:
    """Write one scalar row for each world.

    Args:
        first_world: First row assigned to this launch.
        q: Configuration.
        position: Configuration column.
        velocity: Tangent column.
        sign: Orientation of the admissible half space.
        target: Prescribed position.
        row: Equation offset.
        gap: Position errors.
        jacobian: Tangent columns.

    Returns:
        None. Write device outputs in place.
    """
    w = first_world + wp.tid()
    gap[w, row] = wp.float64(sign) * (wp.float64(q[w, position]) - target)
    jacobian[w, row, velocity] = wp.float64(sign)


@wp.kernel(enable_backward=False)
def assemble_point_rows_kernel(
    first_world: int,
    motion: MotionWorkspace,
    first_node: int,
    first_sources: wp.array2d[int],
    second_node: int,
    second_sources: wp.array2d[int],
    world_offset: wp.vec3d,
    status_codes: wp.array[int],
    row: int,
    compute_bias: bool,
    gap: wp.array2d[wp.float64],
    jacobian: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
) -> None:
    """Write relative translation rows straight from the mechanical traversal.

    Args:
        first_world: First local row assigned to the worker.
        motion: Current Newton or dynamics traversal.
        first_node: First endpoint node, zero for a world anchor.
        first_sources: Recursive column map for the first endpoint.
        second_node: Second endpoint node, zero for a world anchor.
        second_sources: Recursive column map for the second endpoint.
        world_offset: Signed translation of fixed world anchors.
        status_codes: Traversal diagnostics in local world order.
        row: First constraint row.
        compute_bias: Include convective acceleration for dynamics.
        gap: Relative translations.
        jacobian: Tangent columns in model order.
        bias: Relative bias accelerations.

    Returns:
        None. Write three rows without allocating intermediate frame outputs.
    """
    world = first_world + wp.tid()
    first = motion.poses[world, first_node]
    second = motion.poses[world, second_node]
    # Two moving frames share an origin. Only a world anchor needs to be
    # shifted, and subtracting it first preserves small link displacements.
    offset = world_offset
    if first_node == 0 and second_node != 0:
        offset += reference_origin(motion, world)
    elif first_node != 0 and second_node == 0:
        offset -= reference_origin(motion, world)
    displacement = second.position - first.position + offset
    valid = status_codes[world] == 0
    acceleration = wp.vec3d()
    if compute_bias:
        _, first_bias = frame_velocity_and_bias(first)
        _, second_bias = frame_velocity_and_bias(second)
        for i in range(3):
            acceleration[i] = second_bias[i + 3] - first_bias[i + 3]
    for i in range(3):
        gap[world, row + i] = wp.where(valid, displacement[i], wp.float64(wp.nan))
        bias[world, row + i] = wp.where(valid, acceleration[i], wp.float64(wp.nan))
    for j in range(jacobian.shape[2]):
        left = frame_jacobian_column(motion, world, first_node, first_sources, j)
        right = frame_jacobian_column(motion, world, second_node, second_sources, j)
        for i in range(3):
            jacobian[world, row + i, j] = right[i + 3] - left[i + 3]


@wp.kernel(enable_backward=False)
def assemble_closure_rows_kernel(
    first_world: int,
    first: wp.array3d[Any],
    second: wp.array3d[Any],
    left: wp.array3d[Any],
    right: wp.array3d[Any],
    va: wp.array2d[wp.float64],
    vb: wp.array2d[wp.float64],
    ba: wp.array2d[wp.float64],
    bb: wp.array2d[wp.float64],
    bias: wp.array2d[wp.float64],
    weld: bool,
    row: int,
    gap: wp.array2d[wp.float64],
    jacobian: wp.array3d[wp.float64],
) -> None:
    """Assemble world translation and first frame rotation equations.

    Args:
        first_world: First row assigned to this launch.
        first: First frame poses.
        second: Second frame poses.
        left: First frame Jacobians.
        right: Second frame Jacobians.
        va: First frame velocity.
        vb: Second frame velocity.
        ba: First convective acceleration.
        bb: Second convective acceleration.
        bias: Acceleration bias of the closure.
        weld: Include rotation rows.
        row: Equation offset.
        gap: Position errors.
        jacobian: Tangent columns.

    Returns:
        None. Write device outputs in place.
    """
    w = first_world + wp.tid()
    a = wp.mat33d()
    b = wp.mat33d()
    for i in range(3):
        bias[w, row + i] = bb[w, i + 3] - ba[w, i + 3]
        gap[w, row + i] = wp.float64(second[w, i, 3]) - wp.float64(first[w, i, 3])
        for k in range(jacobian.shape[2]):
            jacobian[w, row + i, k] = wp.float64(right[w, 3 + i, k]) - wp.float64(
                left[w, 3 + i, k]
            )
        for j in range(3):
            a[i, j] = wp.float64(first[w, i, j])
            b[i, j] = wp.float64(second[w, i, j])
    if weld:
        vector = so3.log(wp.transpose(a) * b)
        angle = wp.length(vector)
        # Inverse left Jacobian of log(A.T B) and its directional derivative.
        squared = angle * angle
        coefficient = wp.float64(1.0 / 12.0) + squared * (
            wp.float64(1.0 / 720.0) + squared / wp.float64(30240.0)
        )
        derivative = wp.float64(1.0 / 360.0) + squared / wp.float64(7560.0)
        if angle > wp.float64(0.01):
            cot = wp.float64(1.0) / wp.tan(wp.float64(0.5) * angle)
            coefficient = (wp.float64(1.0) - wp.float64(0.5) * angle * cot) / squared
            derivative = (
                (
                    wp.float64(0.25) * (wp.float64(1.0) + cot * cot)
                    - wp.float64(0.5) * cot / angle
                )
                - wp.float64(2.0) * coefficient
            ) / squared
        base = wp.vec3d()
        relative = wp.vec3d()
        acceleration = wp.vec3d()
        for i in range(3):
            base[i] = va[w, i]
            relative[i] = vb[w, i] - base[i]
            acceleration[i] = bb[w, i] - ba[w, i]
        speed = wp.transpose(a) * relative
        rate = wp.transpose(a) * (acceleration - wp.cross(base, relative))
        bracket = wp.cross(vector, speed)
        rotation_rate = (
            speed - wp.float64(0.5) * bracket + coefficient * wp.cross(vector, bracket)
        )
        bracket_rate = wp.cross(rotation_rate, speed) + wp.cross(vector, rate)
        rotation_bias = (
            rate
            - wp.float64(0.5) * bracket_rate
            + coefficient
            * (wp.cross(rotation_rate, bracket) + wp.cross(vector, bracket_rate))
            + derivative * wp.dot(vector, rotation_rate) * wp.cross(vector, bracket)
        )
        for i in range(3):
            gap[w, row + 3 + i] = vector[i]
            bias[w, row + 3 + i] = rotation_bias[i]
        for k in range(jacobian.shape[2]):
            omega = wp.vec3d()
            for i in range(3):
                omega[i] = wp.float64(right[w, i, k]) - wp.float64(left[w, i, k])
            omega = wp.transpose(a) * omega
            cross = wp.cross(vector, omega)
            column = (
                omega - wp.float64(0.5) * cross + coefficient * wp.cross(vector, cross)
            )
            for i in range(3):
                jacobian[w, row + 3 + i, k] = column[i]


@wp.func
def constraint_rate(
    world: int, row: int, jacobian: wp.array3d[wp.float64], v: wp.array2d[Any]
) -> wp.float64:
    """Compute the mechanical contribution to one rate.

    Args:
        world: World index.
        row: Constraint index.
        jacobian: Tangent rows.
        v: Generalized velocities.

    Returns:
        Relative speed along the constraint.
    """
    speed = wp.float64(0.0)
    for j in range(v.shape[1]):
        speed += jacobian[world, row, j] * wp.float64(v[world, j])
    return speed


@wp.kernel(enable_backward=False)
def evaluate_world_rates_cpu_kernel(
    first_world: int,
    jacobian: wp.array3d[wp.float64],
    v: wp.array2d[Any],
    rate: wp.array2d[wp.float64],
) -> None:
    """Apply all rows in one CPU worker range.

    Args:
        first_world: First world assigned to the worker.
        jacobian: Tangent rows.
        v: Generalized velocities.
        rate: Output gap rates.

    Returns:
        None. Add mechanical motion to each rate.
    """
    world = first_world + wp.tid()
    for i in range(jacobian.shape[1]):
        rate[world, i] = constraint_rate(world, i, jacobian, v)


@wp.kernel(enable_backward=False)
def evaluate_constraint_rates_kernel(
    jacobian: wp.array3d[wp.float64],
    v: wp.array2d[Any],
    rate: wp.array2d[wp.float64],
) -> None:
    """Apply tangent rows to the velocity.

    Args:
        jacobian: Tangent rows.
        v: Velocity.
        rate: Output gap rates.

    Returns:
        None. Write device outputs in place.
    """
    w, i = wp.tid()
    rate[w, i] = constraint_rate(w, i, jacobian, v)


@wp.kernel(enable_backward=False)
def assemble_transmission_constraint_kernel(
    first_world: int,
    values: wp.array2d[Any],
    matrix: wp.array3d[Any],
    acceleration_bias: wp.array2d[wp.float64],
    bias: wp.array2d[wp.float64],
    index: int,
    target: wp.float64,
    sign: int,
    row: int,
    gap: wp.array2d[wp.float64],
    jacobian: wp.array3d[wp.float64],
) -> None:
    """Insert one transmission coordinate in signed gap convention.

    Args:
        first_world: First row assigned to this launch.
        values: Transmission coordinates.
        matrix: Generalized effort projection.
        acceleration_bias: Optional signed convective acceleration per channel.
        bias: Physical row acceleration errors.
        index: Effort column.
        target: Prescribed coordinate.
        sign: Orientation of the bound.
        row: Equation index.
        gap: Position errors.
        jacobian: Tangent columns.

    Returns:
        None. Write the selected row.
    """
    w = first_world + wp.tid()
    if acceleration_bias.shape[0] > 0:
        bias[w, row] = wp.float64(sign) * acceleration_bias[w, index]
    gap[w, row] = wp.float64(sign) * (wp.float64(values[w, index]) - target)
    for j in range(matrix.shape[1]):
        jacobian[w, row, j] = wp.float64(sign) * wp.float64(matrix[w, j, index])


@wp.kernel
def apply_constraint_jacobian_kernel(
    matrix: wp.array3d[wp.float64],
    vector: wp.array2d[Any],
    result: wp.array2d[wp.float64],
) -> None:
    """Apply independent Jacobian rows on device.

    Args:
        matrix: Original or transposed row view.
        vector: World specific or shared vector.
        result: Native row products.

    Returns:
        None. Write one component per thread.
    """
    w, i = wp.tid()
    dot = wp.float64(0.0)
    for j in range(matrix.shape[2]):
        dot += matrix[w, i, j] * wp.float64(vector[w % vector.shape[0], j])
    result[w, i] = dot


def _constraint_kinematics(
    params: Parameters,
    state: State,
    owners: tuple,
    *,
    with_bias: bool = False,
    world_batch: submit.WorldBatch | None = None,
    dynamics_group: _MechanicsBuffers | None = None,
) -> tuple[wp.array, wp.array, wp.array]:
    """Stack frame and scalar coordinate rows on the runtime device.

    Args:
        params: Physical fields.
        state: Trial configuration and velocity.
        owners: Ordered declarations.
        with_bias: Request transmission acceleration for dynamics or row extraction.
        world_batch: Optional ordered kernel launches for the same worlds.
        dynamics_group: Motion from the free solve at this state, if available.

    Returns:
        Position residuals, tangent columns and convective acceleration.
    """
    runtime = state.runtime
    model = next(iter(runtime.groups))
    count = sum(map(width, owners))
    gap = wp.empty((runtime.num_worlds, count), dtype=wp.float64, device=runtime.device)
    jacobian = wp.empty(
        (*gap.shape, model.num_generalized_velocities),
        dtype=wp.float64,
        device=runtime.device,
    )
    bias = wp.empty_like(gap)
    submit.zero(bias)
    submit.zero(jacobian)
    transmissions = None
    row = 0
    frames = {}
    finish = world_batch is None
    if finish:
        world_batch = submit.WorldBatch(runtime)
    nodes = dynamics_group.closure_frames if dynamics_group is not None else {}
    for entry in owners:
        if (
            dynamics_group is not None
            and isinstance(entry, Closure)
            and entry.kind == "point"
            and all(
                frame.owner is None or frame in nodes
                for frame in (entry.first, entry.second)
            )
        ):
            # Moving targets already include their rigid offsets. The fixed
            # world uses node zero with the anchor translation supplied here.
            offset = wp.vec3d()
            if entry.second.owner is None:
                offset = wp.vec3d(*entry.second.local_transform.xyz)
            if entry.first.owner is None:
                offset = offset - wp.vec3d(*entry.first.local_transform.xyz)
            world_batch.launch(
                assemble_point_rows_kernel,
                inputs=[
                    dynamics_group.motion_workspace,
                    *nodes.get(entry.first, (0, None)),
                    *nodes.get(entry.second, (0, None)),
                    offset,
                    dynamics_group.status_codes,
                    row,
                    with_bias,
                ],
                outputs=[gap, jacobian, bias],
                block_dim=32,
            )
            row += width(entry)
            continue
        for frame in (entry.first, entry.second) if isinstance(entry, Closure) else ():
            if frame not in frames:
                frames[frame] = frame_response(
                    params,
                    state,
                    frame,
                    compute_bias=with_bias,
                    world_batch=world_batch,
                    dynamics_group=dynamics_group,
                )
        if isinstance(entry, Closure):
            first, left, va, ba = frames[entry.first]
            second, right, vb, bb = frames[entry.second]
            world_batch.launch(
                assemble_closure_rows_kernel,
                inputs=[
                    first,
                    second,
                    left,
                    right,
                    va,
                    vb,
                    ba,
                    bb,
                    bias,
                    entry.kind == "weld",
                    row,
                    gap,
                    jacobian,
                ],
            )
        elif isinstance(entry, TransmissionCoordinateConstraint):
            if transmissions is None:
                acceleration_bias = None
                if with_bias:
                    acceleration_bias = wp.empty(
                        (runtime.num_worlds, model.num_efforts),
                        dtype=wp.float64,
                        device=runtime.device,
                    )
                    submit.zero(acceleration_bias)
                transmissions = runtime.query("actuation_matrix").evaluate(
                    params,
                    state,
                    None,
                    None,
                    compute_efforts=False,
                    acceleration_bias=acceleration_bias,
                )[0][model]
            index = model[entry.actuator].effort.start + entry.channel
            world_batch.launch(
                assemble_transmission_constraint_kernel,
                inputs=[
                    transmissions.transmission_coordinates,
                    transmissions.actuation_matrix,
                    acceleration_bias,
                    bias,
                    index,
                    wp.float64(entry.target),
                    -1 if entry.relation == "upper" else 1,
                    row,
                    gap,
                    jacobian,
                ],
            )
        else:
            column = model[entry.coordinate]
            world_batch.launch(
                assemble_coordinate_constraint_kernel,
                inputs=[
                    state.q,
                    column.q.start,
                    column.v.start,
                    -1 if entry.relation == "upper" else 1,
                    wp.float64(entry.target),
                    row,
                    gap,
                    jacobian,
                ],
            )
        row += width(entry)
    if finish:
        world_batch.finish()
    return gap, jacobian, bias


def evaluate_equations(
    params: Parameters,
    state: State,
    owners: tuple,
    *,
    world_batch: submit.WorldBatch | None = None,
    dynamics_group: _MechanicsBuffers | None = None,
) -> EquationBlock:
    """Evaluate the equations using the spatial acceleration of each frame.

    Args:
        params: Physical fields.
        state: Current state.
        owners: Ordered declarations.
        world_batch: Optional ordered kernel launches for the same worlds.
        dynamics_group: Motion from the free solve at this state, if available.

    Returns:
        All physical equations in declaration order.
    """
    gap, jacobian, bias = _constraint_kinematics(
        params,
        state,
        owners,
        with_bias=True,
        world_batch=world_batch,
        dynamics_group=dynamics_group,
    )
    rate = wp.empty_like(gap)
    if gap.size and world_batch is not None:
        world_batch.launch(
            evaluate_world_rates_cpu_kernel, inputs=[jacobian, state.v, rate]
        )
    elif gap.size:
        submit.launch(
            evaluate_constraint_rates_kernel,
            gap.shape,
            inputs=[jacobian, state.v, rate],
            device=state.runtime.device,
        )
    return EquationBlock(gap, rate, jacobian, bias)


def _local_groups(state: State) -> list[groups.LayoutGroup]:
    """Keep model identity for public row lookup.

    Args:
        state: Input state.

    Returns:
        Cached groups with one owner per local layout.
    """
    runtime = state.runtime
    if not hasattr(runtime, "_constraint_groups"):
        runtime._constraint_groups = groups.partition(runtime, separate=True)
    return runtime._constraint_groups


def group_equations(params: Parameters, state: State) -> dict[Model, ConstraintRows]:
    """Extract each mechanism's native equation blocks.

    Args:
        params: Physical fields.
        state: Mixed state.

    Returns:
        Per-model rows with local world order.
    """
    return {
        group.runtime.models[0]: group.runtime.constraint_equations(
            group.pack(params), group.pack(state)
        )
        for group in _local_groups(state)
    }


def product(jacobian: wp.array, vector: wp.array, transpose: bool) -> wp.array:
    """Apply the Jacobian or a transposed view in packed world order.

    Args:
        jacobian: Physical rows.
        vector: Generalized velocities or multipliers.
        transpose: Map multipliers to forces.

    Returns:
        Product in double precision.
    """
    matrix = jacobian.transpose((0, 2, 1)) if transpose else jacobian
    if (
        vector.device != matrix.device
        or vector.ndim != 2
        or vector.shape[0] not in (1, matrix.shape[0])
        or vector.shape[1] != matrix.shape[2]
    ):
        raise ValueError("Incompatible constraint product")
    result = wp.empty(matrix.shape[:2], dtype=wp.float64, device=matrix.device)
    if result.size:
        submit.launch(
            apply_constraint_jacobian_kernel,
            result.shape,
            inputs=[matrix, vector, result],
            device=matrix.device,
        )
    return result
