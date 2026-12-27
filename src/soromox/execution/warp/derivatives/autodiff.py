# ruff: noqa: UP018
"""Differentiate independent scalar operations before replaying the chain rule."""

from typing import Any

import warp as wp

from ..math.expressions import graph as ops

# Each instruction has at most two inputs, regardless of the mechanism size.
_Jet = wp.JetSpace(2, dtype=wp.float64)


@wp.func
def _evaluate(op: int, left: Any, right: Any) -> Any:
    """Evaluate one instruction on native scalars or Warp Jets.

    Args:
        op: Arithmetic operation from the expression graph.
        left: First input.
        right: Second input for a binary operation.

    Returns:
        Scalar or Jet with zero slope at a positive part switch.
    """
    if op == ops.ADD:
        return left + right
    if op == ops.MUL:
        return left * right
    if op == ops.INV:
        return wp.float64(1.0) / left
    if op == ops.ROOT:
        return wp.sqrt(left)
    if op == ops.SIN:
        return wp.sin(left)
    if op == ops.COS:
        return wp.cos(left)
    zero = left * wp.float64(0.0)
    if wp.value(left) > wp.float64(0.0):
        if op == ops.POSITIVE:
            return left
        if op == ops.STEP:
            return zero + wp.float64(1.0)
    return zero


@wp.kernel(enable_backward=False)
def _evaluate_kernel(
    rows: wp.array2d[wp.float64],
    inputs: wp.array2d[wp.float64],
    use_jets: bool,
    save_operands: bool,
    values: wp.array2d[wp.float64],
    partials: wp.array2d[wp.vec2d],
    operands: wp.array2d[wp.vec2d],
) -> None:
    """Evaluate the graph in dependency order once per world.

    Launch W threads for W worlds. Each thread owns one row of each output
    and reads earlier values in that row. Keep all buffers on the same stream.
    This kernel has no backward pass. The reverse pass uses saved operand pairs.

    Args:
        rows: Instructions with source indices and literal values.
        inputs: Packed physical inputs for this point.
        use_jets: Compute the two local partials with Warp Jets.
        save_operands: Keep independent input pairs for a reverse pass.
        values: Per world temporary scalar values.
        partials: Jet gradients if requested.
        operands: Input pairs if requested.

    Returns:
        None. Fill values and, when enabled, partials and operands.
    """
    world = wp.tid()
    for i in range(rows.shape[0]):
        op = int(rows[i, 0])
        value = rows[i, 3]
        left = wp.float64(0.0)
        right = wp.float64(0.0)
        gradient = wp.vec2d()
        if op == ops.INPUT:
            value = inputs[world, int(value)]
        elif op != ops.CONSTANT:
            left = values[world, int(rows[i, 1])]
            right = values[world, int(rows[i, 2])]
            if use_jets:
                result = _evaluate(op, _Jet.variable(left, 0), _Jet.variable(right, 1))
                value = result.value
                gradient = result.grad
            else:
                value = _evaluate(op, left, right)
        values[world, i] = value
        if use_jets:
            partials[world, i] = gradient
        if save_operands:
            operands[world, i] = wp.vec2d(left, right)


@wp.kernel
def _independent_operations_kernel(
    rows: wp.array2d[wp.float64],
    operands: wp.array2d[wp.vec2d],
    results: wp.array2d[wp.float64],
) -> None:
    """Evaluate each operation independently for Warp reverse mode.

    Launch (W, N) threads for W worlds and N instructions. Each thread reads
    one saved pair and writes one result. Record this launch on the Warp tape
    before seeding the results on the same stream.

    Args:
        rows: Instructions in the original graph order.
        operands: Private pair of operands per world and operation.
        results: One scalar per pair, with no shared or overwritten output.

    Returns:
        None. Fill results with one scalar per world and instruction.
    """
    world, i = wp.tid()
    pair = operands[world, i]
    results[world, i] = _evaluate(int(rows[i, 0]), pair[0], pair[1])


def local_partials(
    rows: wp.array, inputs: wp.array, *, modes: tuple[str, ...]
) -> tuple[wp.array | None, wp.array | None]:
    """Prepare reusable local Jacobians for the requested products.

    The tape sees disjoint pairs, so a unit seed on every result recovers
    both partials of each operation. Replay propagates the caller's actual
    seeds through shared dependencies and repeated uses of the same input.

    Args:
        rows: Compacted instruction array.
        inputs: Current numerical inputs in world order.
        modes: Requested forward and reverse products.

    Returns:
        Jet and tape partials respectively. Each requested array has shape
        (worlds, instructions) with two slopes per entry. An unrequested
        direction returns None.
    """
    device = inputs.device
    shape = (inputs.shape[0], rows.shape[0])
    forward = "jvp" in modes
    reverse = "vjp" in modes
    values = wp.zeros(shape, dtype=wp.float64, device=device)
    partials = wp.empty(shape, dtype=wp.vec2d, device=device) if forward else None
    operands = (
        wp.empty(shape, dtype=wp.vec2d, device=device, requires_grad=True)
        if reverse
        else None
    )
    wp.launch(
        _evaluate_kernel,
        shape[0],
        inputs=[rows, inputs, forward, reverse],
        outputs=[values, partials, operands],
        device=device,
    )
    if operands is None:
        return partials, None
    results = wp.empty(shape, dtype=wp.float64, device=device, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(
            _independent_operations_kernel,
            shape,
            inputs=[rows, operands],
            outputs=[results],
            device=device,
        )
    tape.backward(grads={results: wp.ones(shape, dtype=wp.float64, device=device)})
    return partials, operands.grad
