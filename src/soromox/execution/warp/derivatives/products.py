# ruff: noqa: UP018
"""Forward and transpose replay of local partials on Warp."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from ...actuation.queries import StateDerivative
from ...arrays import Data, State
from ...derivatives import DifferentiableQuery, InputCotangents, Linearization, inputs
from ...mechanics import OPERATIONS, DynamicsTerms
from ...queries import UnsupportedQueryError
from ..fields import describe_fields
from ..math.expressions import ExpressionGraph
from ..math.expressions import graph as ops
from ..mechanics.workspace import allocate_workspace
from .autodiff import local_partials
from .mechanics import record

zeros_like = wp.zeros_like


def check(binding):
    """Reject missing rules before execution.

    Args:
        binding: Requested operation and derivative policy.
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
def _record_kernel(
    rows: wp.array2d[wp.float64],
    x: wp.array2d[wp.float64],
    values: wp.array2d[wp.float64],
    partials: wp.array2d[wp.vec2d],
):
    """Record the two local partials at each scalar operation.

    Args:
        rows: Operation and input slots.
        x: Primal input columns.
        values: Saved intermediates.
        partials: Coefficients for both replay directions.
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
        elif op == ops.ADD:
            y = a + b
            da = one
            db = one
        elif op == ops.MUL:
            y = a * b
            da = b
            db = a
        elif op == ops.INV:
            y = one / a
            da = -y * y
        elif op == ops.ROOT:
            y = wp.sqrt(a)
            da = wp.float64(0.5) / y
        elif op == ops.SIN:
            y = wp.sin(a)
            da = wp.cos(a)
        elif op == ops.COS:
            y = wp.cos(a)
            da = -wp.sin(a)
        elif op == ops.POSITIVE:
            y = wp.max(a, zero)
            da = wp.where(a > zero, one, zero)
        elif op == ops.STEP:
            y = wp.where(a > zero, one, zero)
        values[w, i] = y
        partials[w, i] = wp.vec2d(da, db)


@wp.kernel
def _replay_kernel(
    rows: wp.array2d[wp.float64],
    partials: wp.array2d[wp.vec2d],
    reverse: bool,
    d: wp.array2d[wp.float64],
):
    """Replay a tangent or its transpose without modifying the recording.

    Args:
        rows: Static instruction rows.
        partials: Recorded slopes.
        reverse: Traverse children before parents.
        d: Freshly seeded scratch array.
    """
    w = wp.tid()
    for k in range(rows.shape[0]):
        i = wp.where(reverse, rows.shape[0] - k - 1, k)
        if int(rows[i, 0]) >= ops.ADD:
            a = int(rows[i, 1])
            b = int(rows[i, 2])
            slope = partials[w, i]
            if reverse:
                d[w, a] += d[w, i] * slope[0]
                d[w, b] += d[w, i] * slope[1]
            else:
                d[w, i] = d[w, a] * slope[0] + d[w, b] * slope[1]


@wp.kernel
def _pack_inputs_kernel(fields: wp.array[Any], packed: wp.array2d[wp.float64]) -> None:
    """Read all primal fields in recording order in one launch.

    Args:
        fields: Native views retaining singleton or local world rows.
        packed: Dynamic input values for the scalar program.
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

    Args:
        fields: Tangent or adjoint fields.
        indices: One slot per scalar in packed order.
        scratch: Zeroed derivative workspace.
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
):
    """Read final products and reduce broadcast cotangents.

    Args:
        scratch: Tangent or cotangent results.
        indices: Recording slots.
        shared: Sum the cotangents for a shared leaf.
        out: Independent caller storage.
    """
    w, j = wp.tid()
    result = scratch[w, indices[j]]
    if shared:
        for i in range(1, scratch.shape[0]):
            result += scratch[i, indices[j]]
    out[w * indices.shape[0] + j] = type(out[0])(result)


def _parts(x):
    if isinstance(x, State):
        return [x.time, x.q, x.v, x.actuator_state]
    if isinstance(x, DynamicsTerms):
        return [x.inertia_matrix, x.coriolis_force, x.gravity_force, x.passive_force]
    if isinstance(x, StateDerivative):
        return list(x)
    return [x]


@dataclass(frozen=True)
class _Program:
    """Immutable instructions and source and target maps for a single signature."""

    rows: wp.array
    sources: wp.array
    targets: wp.array
    input_width: int


def _compile(binding: DifferentiableQuery, values: dict, selected: tuple) -> _Program:
    """Resolve scalar dependencies once for the requested input and output layout.

    Args:
        binding: Fixed query or step.
        values: Primal containers supplying shapes and static choices.
        selected: Active field keys in tangent order.

    Returns:
        Device program independent of numerical values and buffer addresses.
    """
    graph = ExpressionGraph()
    symbols = {}
    args = {}
    for name, x in values.items():
        if isinstance(x, Data):
            args[name] = {}
            for key, leaf in x._leaves.items():
                args[name][key] = symbols[name, key] = graph.input(leaf)
        elif isinstance(x, wp.array):
            args[name] = symbols[name, None] = graph.input(x)
        else:
            args[name] = x
    result = record(graph, binding, args)
    sources = [
        graph.scalar(a).index for key in selected for a in np.ravel(symbols[key])
    ]
    targets = [graph.scalar(a).index for x in result for a in np.ravel(x)]
    rows, slots = graph.compact(sources + targets)
    device = binding.runtime.device
    return _Program(
        wp.array(rows, dtype=wp.float64, device=device),
        wp.array([slots[i] for i in sources], dtype=int, device=device),
        wp.array([slots[i] for i in targets], dtype=int, device=device),
        graph.input_width,
    )


@wp.kernel(enable_backward=False)
def _solve_force_kernel(
    factor: wp.array2d[wp.float64],
    seed: wp.array2d[Any],
    result: wp.array2d[wp.float64],
) -> None:
    """Apply the inverse inertia using the primal Cholesky factor.

    Args:
        factor: One lower triangle per world in the original terms layout.
        seed: Force direction or acceleration cotangent.
        result: Double precision work array for triangular substitution.

    Returns:
        None. Writes the solved rows.
    """
    world = wp.tid()
    width = result.shape[1]
    for i in range(width):
        rhs = wp.float64(seed[world % seed.shape[0], i])
        for j in range(i):
            rhs -= factor[world, i * width + j] * result[world, j]
        result[world, i] = rhs / factor[world, i * width + i]
    for k in range(width):
        i = width - 1 - k
        rhs = result[world, i]
        for j in range(i + 1, width):
            rhs -= factor[world, j * width + i] * result[world, j]
        result[world, i] = rhs / factor[world, i * width + i]


def _force_products(binding, values, pack):
    """Retain a private factor for both directions of the external force map.

    Args:
        binding: Homogeneous forward dynamics query.
        values: Physical inputs, state and applied force.
        pack: Validate and extract the force tangent.

    Returns:
        Acceleration and a reusable linearization of the symmetric solve.
    """
    run = binding.runtime
    cache = binding._cache
    stream = wp.get_stream(run.device) if run.device.is_cuda else None
    if not hasattr(cache, "workspace") or cache.stream != stream:
        cache.workspace = allocate_workspace(run, binding.name)
        cache.indices = wp.array(
            np.arange(run.models[0].num_generalized_velocities),
            dtype=int,
            device=run.device,
        )
        cache.stream = stream
    value = binding.operation(**values, workspace=cache.workspace)
    force = values["external_force"]
    factor = wp.clone(cache.workspace.groups[run.models[0]].dynamics.terms)
    indices = cache.indices

    def solve(seed, target):
        """Solve all worlds, summing cotangents for shared commands.

        Args:
            seed: Validated input direction.
            target: Array defining the result shape and precision.

        Returns:
            New product in the target storage layout.
        """
        result = wp.empty_like(target)
        if result.size:
            scratch = wp.empty(value.shape, dtype=wp.float64, device=run.device)
            wp.launch(
                _solve_force_kernel,
                run.num_worlds,
                inputs=[factor, seed],
                outputs=[scratch],
                device=run.device,
            )
            wp.launch(
                _read_kernel,
                result.shape,
                inputs=[scratch, indices, result.shape[0] == 1, result.flatten()],
                device=run.device,
            )
        return result

    def pull(seed):
        """Apply the transpose solve to the acceleration cotangent.

        Args:
            seed: One row per world.

        Returns:
            Force cotangent in the original storage layout.
        """
        run._ops.validate(run, seed, "cotangent")
        if seed.shape != value.shape:
            raise ValueError("Cotangent shape mismatch")
        return InputCotangents(external_force=solve(seed, force))

    return value, Linearization(binding.modes, lambda d: solve(pack(d)[0], value), pull)


def linearize(binding, values, active):
    """Reuse the static program and evaluate fresh partials at the current point.

    Args:
        binding: Resolved homogeneous operation.
        values: Full primal inputs.
        active: Requested operands for products.

    Returns:
        Original query result and an independent reusable recording.
    """
    run = binding.runtime
    device = run.device
    n = run.num_worlds
    selected, pack, unpack = inputs(binding, active)
    if (
        binding.derivative_mode != "autodiff"
        and binding.name == "forward_dynamics"
        and tuple(active) == ("external_force",)
    ):
        return _force_products(binding, values, pack)
    arrays = tuple(selected.values())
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
        wp.get_stream(device) if device.is_cuda else None,
    )
    cache = binding._cache
    if getattr(cache, "key", None) != key:
        cache.program = _compile(binding, values, tuple(selected))
        cache.key = key
        cache.leaves = ()
    if len(cache.leaves) != len(leaves) or any(
        a is not b for a, b in zip(cache.leaves, leaves, strict=True)
    ):
        cache.fields = describe_fields(run, tuple(leaves))
        cache.leaves = tuple(leaves)
    program = cache.program
    rows, sources, targets = program.rows, program.sources, program.targets
    size = (n, rows.shape[0])
    packed = wp.empty((n, program.input_width), dtype=wp.float64, device=device)
    wp.launch(
        _pack_inputs_kernel,
        dim=(n, len(leaves)),
        inputs=[cache.fields],
        outputs=[packed],
        device=device,
    )
    if binding.derivative_mode == "autodiff":
        forward, transpose = local_partials(rows, packed, modes=binding.modes)
    else:
        forward = transpose = wp.empty(size, dtype=wp.vec2d, device=device)
        wp.launch(
            _record_kernel,
            n,
            inputs=[
                rows,
                packed,
                wp.zeros(size, dtype=wp.float64, device=device),
                forward,
            ],
            device=device,
        )

    def replay(data, reverse):
        slopes = transpose if reverse else forward
        d = wp.zeros(size, dtype=wp.float64, device=device)
        wp.launch(
            _seed_kernel,
            n,
            inputs=[
                describe_fields(run, tuple(data)),
                targets if reverse else sources,
                d,
            ],
            device=device,
        )
        wp.launch(_replay_kernel, n, inputs=[rows, slopes, reverse, d], device=device)
        outputs = []
        start = 0
        slots = sources if reverse else targets
        for x in arrays if reverse else _parts(value):
            width = x.size // x.shape[0]
            idx = slots[start : start + width] if width else None
            start += width
            out = wp.empty_like(x)
            if x.size:
                wp.launch(
                    _read_kernel,
                    (x.shape[0], idx.size),
                    inputs=[d, idx, x.shape[0] == 1, out.flatten()],
                    device=device,
                )
            outputs.append(out)
        return outputs

    def push(directions):
        outputs = replay(pack(directions), False)
        if isinstance(value, State):
            return State(
                run,
                {
                    (run.models[0], None, k): y
                    for k, y in zip(
                        ("time", "q", "v", "actuator_state"), outputs, strict=True
                    )
                },
            )
        return type(value)(*outputs) if len(outputs) > 1 else outputs[0]

    def pull(seed):
        if type(seed) is not type(value):
            raise ValueError("Cotangent structure mismatch")
        for x, y in zip(_parts(value), _parts(seed), strict=True):
            run._ops.validate(run, y, "cotangent")
            if x.shape != y.shape:
                raise ValueError("Cotangent shape mismatch")
        return InputCotangents(**unpack(replay(_parts(seed), True), gradients=True))

    return value, Linearization(binding.modes, push, pull)
