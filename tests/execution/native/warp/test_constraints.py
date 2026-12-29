"""Constraint equations in Warp."""

import numpy as np
import pytest

import soromox as smx
from soromox import model as sm
from soromox.execution.constraints import EquationBlock
from tests.cases.mechanisms import compliant_arm
from tests.execution.constraint_cases import (
    check_constraints,
    check_floating_pin,
    check_projection_momentum,
)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_constraints(device: str, solver: str) -> None:
    """Check both retained mechanical responses.

    Args:
        device: CPU or CUDA device.
        solver: Inertia algorithm.
    """
    for check in (check_constraints, check_floating_pin, check_projection_momentum):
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
