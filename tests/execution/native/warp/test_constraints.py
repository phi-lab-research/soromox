"""Constraint equations in Warp."""

from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

import soromox as smx
from soromox import model as sm
from soromox.execution.constraints import EquationBlock
from soromox.execution.warp.mechanics.frame_response import frame_response
from tests.cases.mechanisms import compliant_arm
from tests.execution.constraint_cases import (
    check_constraints,
    check_floating_pin,
    check_projection_budget,
    check_projection_momentum,
)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_constraints(device: str, solver: str) -> None:
    """Check both retained mechanical responses.

    Args:
        device: CPU or CUDA device.
        solver: Inertia algorithm.
    """
    for check in (
        check_constraints,
        check_floating_pin,
        check_projection_momentum,
        check_projection_budget,
    ):
        check(
            lambda m: m.prepare(
                backend="warp",
                device=device,
                num_worlds=2,
                dtype="float64",
                forward_dynamics_solver=solver,
            ),
            lambda value: value.numpy(),
        )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_bilateral_products(device: str, solver: str) -> None:
    """Check shared force gradients with a locked downstream hinge.

    Args:
        device: Warp device.
        solver: Mechanical factorization.
    """
    tree = compliant_arm()
    lock = sm.CoordinateConstraint(
        "lock", tree.joints[1].coordinate(), 0.0, relation="equal"
    )
    runtime = (
        tree.with_constraints(lock)
        .build()
        .prepare(
            backend="warp",
            device=device,
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver=solver,
        )
    )
    params = runtime.parameters()
    state = runtime.state(params)
    load = runtime.import_arrays(np.array([[0.2, -0.8]]))
    seed = runtime.import_arrays(np.array([[0.4, 0.1], [0.7, 0.2]]))
    inertia = runtime.inertia_matrix(params, state).numpy()
    for policy in ("analytic", "autodiff", "mixed"):
        query = runtime.query(
            "forward_dynamics", wrt=("external_force",), derivative_mode=policy
        )
        with query.linearize(params, state, external_force=load)[1] as linear:
            tangent = linear.jvp(external_force=load).numpy()
            adjoint = linear.vjp(seed).external_force.numpy()
        np.testing.assert_allclose(tangent[:, 0], 0.2 / inertia[:, 0, 0])
        np.testing.assert_allclose(tangent[:, 1], 0.0, atol=1e-12)
        np.testing.assert_allclose(adjoint, [[1.1 / inertia[0, 0, 0], 0]], atol=1e-12)


def test_shared_constraint_frames(device: str) -> None:
    """Evaluate shared endpoints once per configuration.

    Args:
        device: Warp device alias.
    """
    tree = compliant_arm()
    anchor = sm.world_frame.offset(sm.Transform(xyz=(0.9, 0.0, 0.0)))
    for index in range(4):
        tree = tree.constrain(f"pin{index}", anchor, tree.links[1].tip, kind="point")
    runtime = tree.build().prepare(backend="warp", device=device, dtype="float64")
    params = runtime.parameters()
    state = runtime.state(params)
    with patch(
        "soromox.execution.warp.constraints.frame_response", wraps=frame_response
    ) as evaluate:
        rows = runtime.constraint_equations(params, state).values
        assert evaluate.call_count == 2
        updated = runtime.state(params, q=runtime.import_arrays(np.array([[0.2, 0.0]])))
        moved = runtime.constraint_equations(params, updated).values
        assert evaluate.call_count == 4
    assert not np.array_equal(rows.position_error.numpy(), moved.position_error.numpy())
    for start in (3, 6, 9):
        np.testing.assert_array_equal(
            moved.jacobian.numpy()[:, start : start + 3], moved.jacobian.numpy()[:, :3]
        )


def test_weld_acceleration(device: str) -> None:
    """Check a moving weld against a directional difference of its twist.

    Args:
        device: Warp device.
    """
    tree = compliant_arm()
    spec = tree.constrain("weld", sm.world_frame, tree.links[1].tip, kind="weld")
    runtime = spec.build().prepare(
        backend="warp", device=device, num_worlds=2, dtype="float64"
    )
    params = runtime.parameters()
    q = np.array([[0.0, 0.0], [0.4, -0.3]])
    v = np.array([[0.3, -0.2], [-0.6, 0.4]])

    def equations(dt: float) -> EquationBlock:
        """Displace both joints along a fixed velocity."""
        state = runtime.state(
            params, q=runtime.import_arrays(q + dt * v), v=runtime.import_arrays(v)
        )
        return runtime.constraint_equations(params, state).values

    expected = (
        equations(1e-5).velocity_error.numpy() - equations(-1e-5).velocity_error.numpy()
    ) / 2e-5
    np.testing.assert_allclose(
        equations(0.0).acceleration_bias.numpy(), expected, atol=2e-10
    )
    state = runtime.state(params)
    load = runtime.import_arrays(v)
    query = runtime.query(
        "forward_dynamics", wrt=("external_force",), derivative_mode="autodiff"
    )
    with query.linearize(params, state, external_force=load)[1] as linear:
        np.testing.assert_allclose(
            linear.jvp(external_force=load).numpy(), 0.0, atol=1e-10
        )


def test_recursive_implicit_constraint_derivative(device: str) -> None:
    """Compare the constrained step tangent with a centered difference.

    Args:
        device: Warp device alias.
    """
    tree = compliant_arm()
    lock = sm.CoordinateConstraint(
        "lock", tree.joints[1].coordinate(), 0.0, relation="equal"
    )
    runtime = (
        tree.with_constraints(lock)
        .build()
        .prepare(
            backend="warp",
            device=device,
            dtype="float64",
            forward_dynamics_solver="recursive",
        )
    )
    params = runtime.parameters()
    solver = runtime.integrator(smx.LinearlyImplicitEuler(), dt=0.05)
    direction = runtime.import_arrays(np.array([[1.0, 0.0]]))
    state = runtime.state(params, q=runtime.import_arrays(np.array([[0.3, 0.0]])))
    with solver.query("step", wrt=("state",)).linearize(params, state)[1] as linear:
        tangent = linear.jvp(state=state.tangent(q=direction)).v.numpy()
    h = 1.0e-5
    plus, minus = [
        solver.step(
            params,
            runtime.state(
                params, q=runtime.import_arrays(np.array([[0.3 + offset, 0.0]]))
            ),
        ).v.numpy()
        for offset in (h, -h)
    ]
    np.testing.assert_allclose(tangent, (plus - minus) / (2 * h), atol=1.0e-8)


def test_projection_replay(device: str) -> None:
    """Reuse one graph or CPU pool with different convergence masks.

    Args:
        device: Warp device alias.
    """
    tree = compliant_arm()
    anchor = sm.world_frame.offset(sm.Transform(xyz=(0.9, 0.0, 0.0)))
    model = tree.constrain("pin", anchor, tree.links[1].tip, kind="point").build()
    options = {"num_threads": 3} if device == "cpu" else {}
    runtime = model.prepare(
        backend="warp", device=device, num_worlds=7, dtype="float64", **options
    )
    params = runtime.parameters()
    guess = runtime.state(params)
    runtime.project_state(params, guess)
    if device != "cpu":
        with wp.ScopedCapture(device=device) as capture:
            projected, status = runtime.project_state(params, guess, errors="return")
    for count in (0, 5, 7, 0):
        data = np.zeros((7, 2))
        data[:count, 0] = 0.25
        guess.q.assign(data)
        if device == "cpu":
            projected, status = runtime.project_state(params, guess, errors="return")
        else:
            wp.capture_launch(capture.graph)
        status.raise_if_failed()
        np.testing.assert_allclose(projected.q.numpy(), 0.0, atol=2.0e-11)
