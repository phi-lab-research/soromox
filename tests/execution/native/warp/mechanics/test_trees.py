"""Warp open tree mechanics, mixed model batches and CUDA replay."""

import numpy as np
import pytest
import warp as wp

from soromox import ModelRuntime, SemiImplicitEuler
from tests.cases.mechanisms import compliant_arm, hinged_tree, mixed_tree
from tests.execution.derivative_cases import check_forward_dynamics_derivatives
from tests.execution.mechanical_cases import (
    check_hinged_tree,
    check_mixed_tree,
    check_nested_tree,
)


def test_tree_derivatives(device: str) -> None:
    """Check both directions through a shared GVS trunk and its child loads.

    Args:
        device: Warp CPU or CUDA device.
    """
    run = mixed_tree().prepare(
        backend="warp",
        device=device,
        dtype="float64",
        num_worlds=2,
        forward_dynamics_solver="recursive",
    )
    check_forward_dynamics_derivatives(run, lambda x: x.numpy())


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_hinged_tree(device: str, solver: str) -> None:
    """Check the Y mechanism against independent rigid body mechanics.

    Args:
        device: Warp device.
        solver: Solver used to recover coupled accelerations.
    """
    run = hinged_tree(reverse=solver == "recursive").prepare(
        backend="warp",
        device=device,
        dtype="float64",
        num_worlds=2,
        forward_dynamics_solver=solver,
    )
    check_hinged_tree(run, lambda x: x.numpy())


def test_interior_fork(device: str) -> None:
    """Check two branches mounted on a variable strain trunk.

    Args:
        device: Warp device.
    """
    check_mixed_tree(
        lambda model: model.prepare(
            backend="warp", device=device, dtype="float64", num_worlds=2
        ),
        lambda x: x.numpy(),
    )


def test_replace_and_advance_trees(device: str) -> None:
    """Compare a packed rollout after replacement with individual model steps.

    Args:
        device: Warp CPU or CUDA device.
    """
    rigid = hinged_tree()
    rod = mixed_tree()
    other = hinged_tree()
    chain = compliant_arm().build()
    original = ModelRuntime.from_models(
        [rigid, chain, rigid, rod, chain],
        backend="warp",
        device=device,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    params, state, control = (
        original.parameters(),
        original.allocate_state(),
        original.control(),
    )
    state[rigid].v.fill_(0.3)
    state[rod].v.fill_(-0.2)
    result = original.replace_models({1: other}, params, state, control)
    run, params, state, control = (
        result.runtime,
        result.params,
        result.state,
        result.control,
    )
    assert state[rigid].world_ids == (0, 2)
    assert state[other].world_ids == (1,)
    solver = run.integrator(SemiImplicitEuler(), dt=1e-5)
    rollout = solver.rollout(params, state, control, duration=2e-5)
    for model, rows in run.groups.items():
        local = model.prepare(
            backend="warp", device=device, dtype="float64", num_worlds=len(rows)
        )
        fields = local.parameters()
        reference = local.state(fields, v=state[model].v)
        direct = local.integrator(SemiImplicitEuler(), dt=1e-5)
        for _ in range(2):
            reference = direct.step(fields, reference)
        np.testing.assert_allclose(
            rollout.continuation.state[model].v.numpy(), reference.v.numpy(), atol=1e-10
        )
    if wp.get_device(device).is_cuda:
        status = run.status()
        graph = solver.capture(params, state, control, steps=2, status=status)
        graph.launch()
        status.raise_if_failed()
        for model in run.groups:
            np.testing.assert_allclose(
                state[model].v.numpy(),
                rollout.continuation.state[model].v.numpy(),
                atol=1e-10,
            )


def test_nested_rollout(device: str) -> None:
    """Advance a nested tree with one internal drive.

    Args:
        device: Warp CPU or CUDA device.
    """
    check_nested_tree(
        lambda model: model.prepare(
            backend="warp",
            device=device,
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver="recursive",
        ),
        lambda x: x.numpy(),
    )
