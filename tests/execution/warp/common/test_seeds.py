"""Batched VJP seeds match native Warp assignment and alias semantics."""

import os

import numpy as np
import pytest
import warp as wp

from soromox.execution.warp.common.recorded import RecordedGraph, RecordedSeeds


@wp.kernel
def _scaled_square(
    x: wp.array[wp.float64], scale: wp.array[wp.float64], y: wp.array[wp.float64]
):
    """Write squares with a shared differentiable scale.

    Args:
        x: Input vector for one heterogeneous instance.
        scale: Shared scalar parameter.
        y: Output vector for this instance.

    Returns:
        result (None): Writes scaled squares for native-adjoint checks.
    """
    i = wp.tid()
    y[i] = scale[0] * x[i] * x[i]


def test_seeds_rebind_fresh_heterogeneous_outputs_and_replay():
    """Compare packed seeds, ordinary backward and graph replay on fresh storage.

    Returns:
        result (None): Checks differing shapes, an input/output alias, shared parameter
            gradients, changed seed values, owner reset and independent recordings.
    """
    device = wp.get_device(os.environ.get("GVS_AUTODIFF_DEVICE", "cpu"))
    variables = [
        wp.array(
            np.arange(n) + 1.0, dtype=wp.float64, device=device, requires_grad=True
        )
        for n in (2, 5, 3, 7, 4, 1, 8, 9)
    ]
    scale = wp.array([3.0], dtype=wp.float64, device=device, requires_grad=True)
    cotangents = [
        wp.ones(shape, dtype=wp.float64, device=device)
        for shape in ((2,), (1, 5), (3,), (7,), (4,), (1,), (8,), (9,), (2,), (0, 2))
    ]
    plan = RecordedSeeds(cotangents)
    retained = []
    for iteration in range(2):
        cotangents[1].fill_(2.0 + iteration)
        outputs = [wp.empty_like(x, requires_grad=True) for x in variables]
        with wp.Tape() as tape:
            for x, y in zip(variables, outputs, strict=True):
                wp.launch(
                    _scaled_square,
                    x.size,
                    inputs=[x, scale],
                    outputs=[y],
                    device=device,
                )
        outputs[1] = outputs[1].reshape((1, 5))
        outputs.extend(
            (
                variables[0],
                wp.empty((0, 2), dtype=wp.float64, device=device, requires_grad=True),
            )
        )
        grads = dict(zip(outputs, cotangents, strict=True))
        tape.backward(grads=grads)
        expected = [x.grad.numpy().copy() for x in (*variables, scale)]
        tape.zero()
        assert plan._bind(tuple(outputs)) is not None
        launch_count = len(tape.launches)
        plan.backward(tape, outputs)
        assert len(tape.launches) == launch_count
        for x, gradient in zip((*variables, scale), expected, strict=True):
            np.testing.assert_allclose(x.grad.numpy(), gradient)
        retained.append((tape, outputs))
        if device.is_cuda:
            graph = RecordedGraph(tape, grads=grads)
            assert graph.seed_descriptors is not None
            tape.reset()
            cotangents[0].fill_(4.0)
            graph.launch()
            first = variables[0].numpy()
            np.testing.assert_allclose(variables[0].grad.numpy(), 24.0 * first + 1.0)
            np.testing.assert_allclose(
                scale.grad.numpy(),
                [
                    4.0 * np.sum(first**2)
                    + (2.0 + iteration) * np.sum(variables[1].numpy() ** 2)
                    + sum(np.sum(x.numpy() ** 2) for x in variables[2:])
                ],
            )
            cotangents[0].fill_(1.0)
        tape.reset()
    assert retained[0][1][0].ptr != retained[1][1][0].ptr
    with pytest.raises(ValueError, match="one cotangent"):
        plan.backward(wp.Tape(), [])
    with wp.Tape(), pytest.raises(ValueError, match="outside an active Tape"):
        plan.backward(wp.Tape(), retained[-1][1])


@pytest.mark.parametrize(
    "case",
    ["destinations", "source_dependency", "missing", "strided", "float32", "duplicate"],
)
def test_seed_fallback_preserves_warp_assignment_order(case):
    """Preserve native assignment semantics when parallel copying is unsafe.

    Args:
        case: Overlap, missing buffer, unsupported storage, or duplicate-output case.

    Returns:
        result (None): Checks gradients and source dependencies against ordinary backward.
    """
    device = os.environ.get("GVS_AUTODIFF_DEVICE", "cpu")
    dtype = wp.float32 if case == "float32" else wp.float64
    owner = wp.zeros(6, dtype=dtype, device=device, requires_grad=True)
    outputs = [owner[:3], owner[3:]]
    seeds = [wp.full(3, value, dtype=dtype, device=device) for value in (2.0, 5.0)]
    if case == "destinations":
        outputs[1] = owner[2:5]
    elif case == "source_dependency":
        seeds[1] = outputs[0].grad
    elif case == "missing":
        outputs[0] = wp.zeros(3, dtype=dtype, device=device)
    elif case == "strided":
        outputs = [owner[::2], owner[1::2]]
    elif case == "duplicate":
        outputs[1] = outputs[0]
    for _ in range(6):
        outputs.append(wp.zeros(1, dtype=dtype, device=device, requires_grad=True))
        seeds.append(wp.ones(1, dtype=dtype, device=device))
    plan = RecordedSeeds(seeds)
    assert plan._bind(tuple(outputs)) is None
    tape = wp.Tape()
    tape.backward(grads=dict(zip(outputs, seeds, strict=True)))
    expected = [output.grad.numpy().copy() for output in outputs]
    owner.grad.zero_()
    if case == "missing":
        outputs[0].grad = None
    plan.backward(tape, outputs)
    for output, gradient in zip(outputs, expected, strict=True):
        np.testing.assert_array_equal(output.grad.numpy(), gradient)
    if case == "missing":
        assert outputs[0].grad is seeds[0]
