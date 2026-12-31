# ruff: noqa: UP018
"""Forward and transpose replay of local partials on Warp."""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import warp as wp

from ...actuation.queries import StateDerivative
from ...arrays import Data, State
from ...derivatives import DifferentiableQuery, InputCotangents, Linearization, inputs
from ...mechanics import OPERATIONS, DynamicsTerms
from ...queries import UnsupportedQueryError
from ...status import OPERATION_IDS
from ..constraints import force_response, observe_activation_counts
from ..fields import describe_fields
from ..math.expressions import graph as ops
from ..math.expressions.evaluation import eval_operation
from ..mechanics.inertia_solve import EffectiveInertiaFactors, ForwardDynamicsStage
from ..mechanics.workspace import allocate_workspace, observe_solve
from ..scheduling import commands as submit
from ..scheduling.cuda.streams import current_stream
from . import groups
from .autodiff import local_partials
from .forward_dynamics import (
    solve_with_dynamics_factors,
)

zeros_like = wp.zeros_like
_Result = State | DynamicsTerms[wp.array] | StateDerivative | wp.array


@wp.kernel(enable_backward=False)
def _add_offset_kernel(
    value: wp.array[Any],
    direction: wp.array[Any],
    scale: wp.float64,
    out: wp.array[Any],
) -> None:
    """Displace one input leaf on its device.

    Args:
        value: Primal storage.
        direction: Selected direction.
        scale: Signed magnitude.
        out: Independent perturbed storage.

    Returns:
        None. Write the displaced values.
    """
    i = wp.tid()
    out[i] = value[i] + type(value[i])(scale) * direction[i]


def add_offset(value: wp.array, direction: wp.array, scale: float) -> wp.array:
    """Select a neighboring evaluation point.

    Args:
        value: Primal storage.
        direction: Input direction.
        scale: Signed magnitude.

    Returns:
        An independent array at the displaced point.
    """
    out = wp.empty_like(value)
    if value.size:
        submit.launch(
            _add_offset_kernel,
            value.size,
            inputs=[
                value.flatten(),
                direction.flatten(),
                wp.float64(scale),
                out.flatten(),
            ],
            device=value.device,
        )
    return out


@wp.kernel(enable_backward=False)
def _interval_slope_kernel(
    lower: wp.array[Any],
    upper: wp.array[Any],
    inverse_width: wp.float64,
    result: wp.array[Any],
) -> None:
    """Scale the difference between endpoint values on the device.

    Args:
        lower: Flattened output at the lower endpoint.
        upper: Flattened output at the upper endpoint.
        inverse_width: Reciprocal interval width.
        result: Flattened derivative buffer.

    Returns:
        None. Write the slope for each entry.
    """
    i = wp.tid()
    result[i] = type(lower[i])(
        (wp.float64(upper[i]) - wp.float64(lower[i])) * inverse_width
    )


def interval_slope(lower: wp.array, upper: wp.array, radius: float) -> wp.array:
    """Compute the derivative of a uniform interval average.

    Args:
        lower: Output at the lower endpoint.
        upper: Output at the upper endpoint.
        radius: Half the interval width.

    Returns:
        Derivative with respect to the interval center.
    """
    result = wp.empty_like(lower)
    if result.size:
        submit.launch(
            _interval_slope_kernel,
            result.size,
            inputs=[lower.flatten(), upper.flatten(), wp.float64(0.5 / radius)],
            outputs=[result.flatten()],
            device=result.device,
        )
    return result


def check(binding: DifferentiableQuery) -> None:
    """Reject missing rules before execution.

    Args:
        binding: Requested operation and derivative policy.

    Returns:
        None. Check operation coverage before compiling the recording.

    Raises:
        UnsupportedQueryError: If the requested rules are unavailable.
    """
    if (
        binding.name == "forward_dynamics"
        and binding.wrt == ("external_force",)
        and binding.derivative_mode == "analytic"
    ):
        return
    if binding.derivative_mode == "analytic" or binding.name not in (
        *OPERATIONS,
        "step",
        "state_derivative",
    ):
        raise UnsupportedQueryError(
            f"{binding.name}: no complete {binding.derivative_mode} rule for {binding.modes}"
        )


@wp.kernel
def _check_switch_kernel(
    values: wp.array2d[wp.float64], slot: int, codes: wp.array[int]
) -> None:
    """Flag worlds without a unique active set derivative.

    Args:
        values: Primal values for recorded expressions.
        slot: Discontinuity indicator.
        codes: Per-world derivative diagnostics.

    Returns:
        None. Write a numerical status per world.
    """
    w = wp.tid()
    codes[w] = wp.where(values[w, slot] == wp.float64(0.0), 0, 5)


@wp.kernel
def _record_kernel(
    rows: wp.array2d[wp.float64],
    x: wp.array2d[wp.float64],
    values: wp.array2d[wp.float64],
    partials: wp.array2d[wp.vec2d],
) -> None:
    """Record the two local partials at each scalar operation.

    Launch one thread per world. Each thread evaluates the instructions in
    order, reading earlier entries in its own row. Enqueue replay on the
    same stream after recording. Both products use these first derivatives.

    Args:
        rows: (N, 4) instructions with opcode, two source slots and literal.
        x: Packed primal inputs with one row per world.
        values: Zeroed scratch storage with N entries per world.
        partials: One pair of slopes per world and instruction.

    Returns:
        None. Fill values and partials for each world and instruction.
    """
    w = wp.tid()
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    for i in range(rows.shape[0]):
        op = int(rows[i, 0])
        a = values[w, int(rows[i, 1])]
        b = values[w, int(rows[i, 2])]
        y = rows[i, 3]
        da = zero
        db = zero
        if op == ops.INPUT:
            y = x[w, int(y)]
        elif op != ops.CONSTANT:
            y = eval_operation(op, a, b)
            if op == ops.ADD:
                da = one
                db = one
            elif op == ops.MUL:
                da = b
                db = a
            elif op == ops.INV:
                da = -y * y
            elif op == ops.ROOT:
                da = wp.float64(0.5) / y
            elif op == ops.SIN:
                da = wp.cos(a)
            elif op == ops.COS:
                da = -wp.sin(a)
            elif op == ops.POSITIVE:
                da = wp.where(a > zero, one, zero)
        values[w, i] = y
        partials[w, i] = wp.vec2d(da, db)


@wp.kernel
def _replay_kernel(
    rows: wp.array2d[wp.float64],
    partials: wp.array2d[wp.vec2d],
    is_reverse: bool,
    start: int,
    stop: int,
    derivative_values: wp.array2d[wp.float64],
) -> None:
    """Replay a tangent or its transpose without modifying the recording.

    Launch one thread per world after seeding d on the same stream. Each
    thread updates its own row in dependency order for a forward product
    and in reverse order for a transpose product.

    Args:
        rows: Static instruction rows.
        partials: Recorded slopes.
        is_reverse: Traverse children before parents.
        start: First scalar instruction in the range.
        stop: Exclusive end of this range.
        derivative_values: Freshly seeded scratch array.

    Returns:
        None. Update derivative_values in place while preserving rows and partials.
    """
    w = wp.tid()
    for k in range(start, stop):
        i = wp.where(is_reverse, stop - 1 - (k - start), k)
        if int(rows[i, 0]) >= ops.ADD:
            a = int(rows[i, 1])
            b = int(rows[i, 2])
            slope = partials[w, i]
            if is_reverse:
                derivative_values[w, a] += derivative_values[w, i] * slope[0]
                derivative_values[w, b] += derivative_values[w, i] * slope[1]
            else:
                derivative_values[w, i] = (
                    derivative_values[w, a] * slope[0]
                    + derivative_values[w, b] * slope[1]
                )


@wp.kernel
def _pack_inputs_kernel(fields: wp.array[Any], packed: wp.array2d[wp.float64]) -> None:
    """Read all primal fields in recording order in one launch.

    Launch (worlds, fields) threads. Each thread copies the source row for
    one field into its disjoint column range. Keep source storage alive
    until the copy completes on the recording stream.

    Args:
        fields: Native views retaining singleton or local world rows.
        packed: Dynamic input values for the derivative instructions.

    Returns:
        None. Write each field to its assigned columns in packed.
    """
    local_world_id, index = wp.tid()
    field = fields[index]
    if field.width > 0:
        values = field.values
        first = (local_world_id * field.width) % values.shape[0]
        for column in range(field.width):
            packed[local_world_id, field.start + column] = wp.float64(
                values[first + column]
            )


@wp.kernel
def _seed_kernel(
    fields: wp.array[Any], indices: wp.array[int], scratch: wp.array2d[wp.float64]
) -> None:
    """Accumulate shared or distinct seeds including repeated output indices.

    Launch one thread per world after clearing scratch on the same stream.
    A thread owns its row and adds all contributions to repeated slots in
    field order, including contributions from broadcast inputs.

    Args:
        fields: Tangent or adjoint fields.
        indices: One slot per scalar in packed order.
        scratch: Zeroed derivative workspace.

    Returns:
        None. Add the seed values to scratch in place.
    """
    local_world_id = wp.tid()
    for index in range(fields.shape[0]):
        field = fields[index]
        if field.width > 0:
            values = field.values
            first = (local_world_id * field.width) % values.shape[0]
            for column in range(field.width):
                scratch[local_world_id, indices[field.start + column]] += wp.float64(
                    values[first + column]
                )


@wp.kernel
def _read_kernel(
    scratch: wp.array2d[wp.float64],
    indices: wp.array[int],
    shared: bool,
    out: wp.array[Any],
) -> None:
    """Read final products and reduce broadcast cotangents.

    Launch (output rows, scalar columns) threads after replay on the same
    stream. Each thread owns one output element. For a broadcast input,
    launch a single row so that its cotangent sums all world contributions.

    Args:
        scratch: Tangent or cotangent results.
        indices: Recording slots.
        shared: Sum the cotangents for a shared leaf.
        out: Independent caller storage.

    Returns:
        None. Fill out in its original precision and row layout.
    """
    w, j = wp.tid()
    result = scratch[w, indices[j]]
    if shared:
        for i in range(1, scratch.shape[0]):
            result += scratch[i, indices[j]]
    out[w * indices.shape[0] + j] = type(out[0])(result)


def _parts(x: _Result) -> list[wp.array]:
    """Flatten a query result into the field order used by the recording.

    Args:
        x: Primal output or its matching cotangent.

    Returns:
        Native array references in expression order, without copying buffers.
    """
    if isinstance(x, State):
        return [x.time, x.q, x.v, x.actuator_state]
    if isinstance(x, DynamicsTerms):
        return [x.inertia_matrix, x.coriolis_force, x.gravity_force, x.passive_force]
    if isinstance(x, StateDerivative):
        return list(x)
    return [x]


def _force_products(
    binding: DifferentiableQuery,
    values: dict[str, Any],
    pack: Callable[[dict[str, wp.array]], tuple[wp.array, ...]],
) -> tuple[wp.array, Linearization]:
    """Retain a private factor for both directions of the external force map.

    Args:
        binding: Homogeneous forward dynamics query.
        values: Physical inputs, state and applied force.
        pack: Validate and extract the force tangent.

    Returns:
        Acceleration and a reusable linearization of the symmetric solve.
    """
    runtime = binding.runtime
    cache = binding._cache
    stream = current_stream(runtime.device)
    if not hasattr(cache, "workspace") or cache.stream != stream:
        cache.workspace = allocate_workspace(runtime, binding.name)
        cache.indices = wp.array(
            np.arange(runtime.models[0].num_generalized_velocities),
            dtype=int,
            device=runtime.device,
        )
        cache.stream = stream
    force = values["external_force"]
    project = None
    if runtime.has_constraints:
        params, state = values["params"], values["state"]
        load = runtime.query(binding.name)._generalized_force(
            params, state, values.get("control"), force
        )
        value, project = force_response(params, state, load, cache.workspace)
    else:
        value = binding.operation(**values, workspace=cache.workspace)
    group = cache.workspace.groups[runtime.models[0]]
    factors = EffectiveInertiaFactors.from_workspace(group, copy=True)
    indices = cache.indices

    def solve(seed: wp.array, target: wp.array) -> wp.array:
        """Solve all worlds, summing cotangents for shared external loads.

        Args:
            seed: Validated input direction.
            target: Array defining the result shape and precision.

        Returns:
            New product in the target storage layout.
        """
        result = wp.empty_like(target)
        if result.size:
            scratch = wp.empty(value.shape, dtype=wp.float64, device=runtime.device)
            factors.solve_generalized_load(seed, scratch)
            if project is not None:
                scratch = project(scratch)
            submit.launch(
                _read_kernel,
                result.shape,
                inputs=[scratch, indices, result.shape[0] == 1, result.flatten()],
                device=runtime.device,
            )
        return result

    def pull(seed: wp.array) -> InputCotangents:
        """Apply the transpose solve to the acceleration cotangent.

        Args:
            seed: One row per world.

        Returns:
            Input cotangents with the external force gradient in its original
            storage layout.

        Raises:
            ValueError: If the seed shape differs from the acceleration shape.
        """
        runtime._ops.validate(runtime, seed, "cotangent")
        if seed.shape != value.shape:
            raise ValueError("Cotangent shape mismatch")
        return InputCotangents(external_force=solve(seed, force))

    return value, Linearization(
        binding.modes,
        lambda derivative_values: solve(pack(derivative_values)[0], value),
        pull,
    )


def linearize(
    binding: DifferentiableQuery, values: dict[str, Any], active: dict[str, Any]
) -> tuple[_Result, Linearization]:
    """Reuse the derivative instructions and evaluate fresh partials at the current point.

    Compilation and allocation precede replay. Keep the primal buffers alive
    on the recording stream. This host operation does not support capture.

    Args:
        binding: Resolved homogeneous operation.
        values: Full primal inputs.
        active: Requested operands for products.

    Returns:
        Original query result and an independent reusable recording.
    """
    runtime = binding.runtime
    device = runtime.device
    if len(runtime.groups) > 1:
        return groups.linearize(binding, values, active)
    num_worlds = runtime.num_worlds
    selected, pack, unpack = inputs(binding, active)
    if (
        binding.derivative_mode != "autodiff"
        and binding.name == "forward_dynamics"
        and tuple(active) == ("external_force",)
    ):
        return _force_products(binding, values, pack)
    arrays = tuple(selected.values())
    stages: list[ForwardDynamicsStage] = []
    num_activation_times = 0
    if (
        not runtime.has_constraints
        and binding.derivative_mode == "mixed"
        and binding.name
        in (
            "forward_dynamics",
            "state_derivative",
            "step",
        )
    ):
        token = observe_solve.set(
            lambda group: stages.append(ForwardDynamicsStage.capture(group))
        )
        try:
            value = binding.operation(**values)
        finally:
            observe_solve.reset(token)
        if runtime.models[0].num_generalized_velocities and not stages:
            raise RuntimeError("Missing forward dynamics factors for mixed products")
    elif runtime.has_constraints and binding.name == "step":
        counts = []
        token = observe_activation_counts.set(counts.append)
        try:
            value = binding.operation(**values)
        finally:
            observe_activation_counts.reset(token)
        if counts:
            num_activation_times = int(counts[0].numpy().max())
    else:
        value = binding.operation(**values)
    leaves = []
    signature = []
    for name, x in values.items():
        if isinstance(x, Data):
            signature.append((name, tuple(x._leaves)))
            leaves.extend(x._leaves.values())
        elif isinstance(x, wp.array):
            signature.append((name, None))
            leaves.append(x)
        else:
            signature.append((name, x))
    key = (
        signature,
        tuple(x.shape[1:] for x in leaves),
        tuple(selected),
        num_activation_times,
        current_stream(device),
    )
    cache = binding._cache
    if getattr(cache, "key", None) != key:
        cache.instructions = runtime._derivative_cache.get_or_build(
            binding, values, key, stages
        )
        cache.key = key
        cache.leaves = ()
    leaves.extend(cache.instructions.samples)
    if len(cache.leaves) != len(leaves) or any(
        a is not b for a, b in zip(cache.leaves, leaves, strict=True)
    ):
        cache.fields = describe_fields(runtime, tuple(leaves))
        cache.leaves = tuple(leaves)
    instructions = cache.instructions
    rows, sources, targets = (
        instructions.rows,
        instructions.sources,
        instructions.targets,
    )
    size = (num_worlds, rows.shape[0])
    packed = wp.empty(
        (num_worlds, instructions.input_width), dtype=wp.float64, device=device
    )
    wp.launch(
        _pack_inputs_kernel,
        dim=(num_worlds, len(leaves)),
        inputs=[cache.fields],
        outputs=[packed],
        device=device,
    )
    if stages:
        # Pack the same primal twice. The first slot holds acceleration fixed
        # inside the residual. Only the second receives the implicit tangent.
        offset = instructions.input_width - 2 * sum(
            stage.acceleration.shape[1] for stage in stages
        )
        for stage in stages:
            width = stage.acceleration.shape[1]
            for _ in range(2):
                wp.copy(packed[:, offset : offset + width], stage.acceleration)
                offset += width
    recorded_values = wp.zeros(size, dtype=wp.float64, device=device)
    if binding.derivative_mode == "autodiff":
        forward, transpose = local_partials(
            rows, packed, modes=binding.modes, values=recorded_values
        )
    else:
        forward = transpose = wp.empty(size, dtype=wp.vec2d, device=device)
        wp.launch(
            _record_kernel,
            num_worlds,
            inputs=[
                rows,
                packed,
                recorded_values,
                forward,
            ],
            device=device,
        )

    if instructions.invalid_slot is not None:
        status = runtime.status()
        codes = wp.empty_like(status.code)
        wp.launch(
            _check_switch_kernel,
            num_worlds,
            inputs=[recorded_values, instructions.invalid_slot, codes],
            device=device,
        )
        status.record(codes, OPERATION_IDS["constraint_dynamics"])
        status.raise_if_failed()

    def replay(data: Sequence[wp.array], is_reverse: bool) -> list[wp.array]:
        """Propagate a seed using the saved local derivatives.

        Args:
            data: Validated input tangents or output cotangents in field order.
            is_reverse: Apply the transpose map and reduce broadcast inputs.

        Returns:
            Fresh device arrays in output order for a forward product or
            active input order for a reverse product.
        """
        slopes = transpose if is_reverse else forward
        derivative_values = wp.empty(size, dtype=wp.float64, device=device)
        submit.zero(derivative_values)
        submit.retain(data)
        submit.launch(
            _seed_kernel,
            num_worlds,
            inputs=[
                describe_fields(runtime, tuple(data)),
                targets if is_reverse else sources,
                derivative_values,
            ],
            device=device,
        )
        cursor = rows.shape[0] if is_reverse else 0
        for i in reversed(range(len(stages))) if is_reverse else range(len(stages)):
            boundary = instructions.boundaries[i]
            start, stop = sorted((cursor, boundary.output))
            submit.launch(
                _replay_kernel,
                num_worlds,
                inputs=[rows, slopes, is_reverse, start, stop, derivative_values],
                device=device,
            )
            solve_with_dynamics_factors(
                stages[i], boundary, derivative_values, is_reverse
            )
            cursor = boundary.output
        start, stop = (0, cursor) if is_reverse else (cursor, rows.shape[0])
        submit.launch(
            _replay_kernel,
            num_worlds,
            inputs=[rows, slopes, is_reverse, start, stop, derivative_values],
            device=device,
        )
        outputs = []
        start = 0
        slots = sources if is_reverse else targets
        for x in arrays if is_reverse else _parts(value):
            width = x.size // x.shape[0]
            idx = slots[start : start + width] if width else None
            start += width
            out = wp.empty_like(x)
            if x.size:
                submit.launch(
                    _read_kernel,
                    (x.shape[0], idx.size),
                    inputs=[derivative_values, idx, x.shape[0] == 1, out.flatten()],
                    device=device,
                )
            outputs.append(out)
        return outputs

    def push(directions: dict[str, Any]) -> _Result:
        """Apply a forward product and restore the primal output structure.

        Args:
            directions: Tangents keyed by active operand name.

        Returns:
            Output direction with the primal layout and native precision.
        """
        outputs = replay(pack(directions), False)
        if isinstance(value, State):
            return State(
                runtime,
                {
                    (runtime.models[0], None, k): y
                    for k, y in zip(
                        ("time", "q", "v", "actuator_state"), outputs, strict=True
                    )
                },
            )
        return type(value)(*outputs) if len(outputs) > 1 else outputs[0]

    def pull(seed: _Result) -> InputCotangents:
        """Validate the output seed and apply the transpose product.

        Args:
            seed: Cotangent with the type and leaf shapes of the primal output.

        Returns:
            Gradients of the selected inputs with shared rows summed.

        Raises:
            ValueError: If the cotangent type or a leaf shape differs.
        """
        if type(seed) is not type(value):
            raise ValueError("Cotangent structure mismatch")
        for x, y in zip(_parts(value), _parts(seed), strict=True):
            runtime._ops.validate(runtime, y, "cotangent")
            if x.shape != y.shape:
                raise ValueError("Cotangent shape mismatch")
        return InputCotangents(**unpack(replay(_parts(seed), True), gradients=True))

    return value, Linearization(binding.modes, push, pull)
