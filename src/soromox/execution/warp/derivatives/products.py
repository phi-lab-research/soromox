# ruff: noqa: UP018
"""Forward and transpose replay of local partials on Warp."""

from math import prod
from typing import Any

import numpy as np
import warp as wp

from ...actuation.queries import StateDerivative
from ...arrays import Data, State
from ...derivatives import Gradients, Linearization, inputs
from ...mechanics import OPERATIONS, DynamicsTerms
from ...queries import UnsupportedQueryError
from . import recording as rec
from .serial import record

zeros_like = wp.zeros_like


def check(binding):
    """Reject missing rules before execution.

    Args:
        binding: Requested operation and derivative policy.
    """
    if binding.derivatives != "mixed" or binding.name not in (
        *OPERATIONS,
        "step",
        "state_derivative",
    ):
        raise UnsupportedQueryError(
            f"{binding.name}: no complete {binding.derivatives} rule for {binding.modes}"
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
        if op == rec.INPUT:
            y = x[w, int(y)]
        elif op == rec.ADD:
            y = a + b
            da = one
            db = one
        elif op == rec.MUL:
            y = a * b
            da = b
            db = a
        elif op == rec.INV:
            y = one / a
            da = -y * y
        elif op == rec.ROOT:
            y = wp.sqrt(a)
            da = wp.float64(0.5) / y
        elif op == rec.SIN:
            y = wp.sin(a)
            da = wp.cos(a)
        elif op == rec.COS:
            y = wp.cos(a)
            da = -wp.sin(a)
        elif op == rec.POSITIVE:
            y = wp.max(a, zero)
            da = wp.where(a > zero, one, zero)
        elif op == rec.STEP:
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
        if int(rows[i, 0]) >= rec.ADD:
            a = int(rows[i, 1])
            b = int(rows[i, 2])
            slope = partials[w, i]
            if reverse:
                d[w, a] += d[w, i] * slope[0]
                d[w, b] += d[w, i] * slope[1]
            else:
                d[w, i] = d[w, a] * slope[0] + d[w, b] * slope[1]


@wp.kernel
def _seed_kernel(
    data: wp.array[Any],
    width: int,
    shared: bool,
    indices: wp.array[int],
    scratch: wp.array2d[wp.float64],
):
    """Scatter seeds, expanding shared input rows.

    Args:
        data: Input array.
        width: Per-world column count.
        shared: Expand one row across all worlds.
        indices: Slots in the recording.
        scratch: Tangent or cotangent buffer.
    """
    w = wp.tid()
    for j in range(width):
        scratch[w, indices[j]] += wp.float64(data[wp.where(shared, 0, w) * width + j])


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


def linearize(binding, values, active):
    """Bind native recording slots and issue a single primal replay.

    Args:
        binding: Resolved homogeneous operation.
        values: Full primal inputs.
        active: Requested operands for products.

    Returns:
        Original query result and a reusable recording.
    """
    run = binding.runtime
    device = run.device
    n = run.num_worlds
    selected, pack, unpack = inputs(binding, active)
    arrays = tuple(selected.values())
    value = binding.operation(**values)
    graph = rec.Graph()
    symbols = {}

    def enter(name, key, x):
        result = graph.input(x)
        symbols[name, key] = result
        return result

    args = {}
    for key, x in values.items():
        if isinstance(x, Data):
            args[key] = {k: enter(key, k, v) for k, v in x._leaves.items()}
        elif isinstance(x, wp.array):
            args[key] = enter(key, None, x)
        else:
            args[key] = x
    result = record(graph, binding, args)

    def slots(x):
        return wp.array(
            [graph.scalar(a).i for a in np.ravel(x)], dtype=int, device=device
        )

    sources = [slots(symbols[k]) for k in selected]
    targets = [slots(x) for x in result]
    rows = wp.array(np.array(graph.rows), dtype=wp.float64, device=device)
    size = (n, len(graph.rows))
    slopes = wp.empty(size, dtype=wp.vec2d, device=device)

    def seed(data, indices, shape):
        scratch = wp.zeros(shape, dtype=wp.float64, device=device)
        for x, idx in zip(data, indices, strict=True):
            if x.size:
                wp.launch(
                    _seed_kernel,
                    n,
                    inputs=[x.flatten(), idx.size, x.shape[0] == 1, idx, scratch],
                    device=device,
                )
        return scratch

    offset = 0
    columns = []
    for x in graph.inputs:
        width = prod(x.shape[1:])
        columns.append(
            wp.array(np.arange(offset, offset + width), dtype=int, device=device)
        )
        offset += width
    packed = seed(graph.inputs, columns, (n, offset))
    wp.launch(
        _record_kernel,
        n,
        inputs=[rows, packed, wp.zeros(size, dtype=wp.float64, device=device), slopes],
        device=device,
    )

    def replay(data, reverse):
        d = seed(data, targets if reverse else sources, size)
        wp.launch(_replay_kernel, n, inputs=[rows, slopes, reverse, d], device=device)
        outputs = []
        for x, idx in zip(
            arrays if reverse else _parts(value),
            sources if reverse else targets,
            strict=True,
        ):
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
        return Gradients(**unpack(replay(_parts(seed), True), gradients=True))

    return value, Linearization(binding.modes, push, pull)
