"""Independent checks of the original physical rows and generalized forces."""

from collections.abc import Callable

import numpy as np
import pytest

from soromox import NumericalError
from soromox import model as sm
from tests.cases.mechanisms import compliant_arm, rotary_stage, uniform_rod


def check_constraints(prepare: Callable, host: Callable) -> None:
    """Compare bilateral equations against the known two hinge geometry.

    Args:
        prepare: Backend binding for two double precision worlds.
        host: Native array conversion for assertions.
    """
    tree = compliant_arm()
    fixed = sm.world_frame.offset(sm.Transform(xyz=(0.9, 0, 0)))
    lock = sm.CoordinateConstraint(
        "elbow", tree.joints[1].coordinate(), 0.0, relation="equal"
    )
    for kind in ("point", "weld"):
        spec = tree.constrain(
            "bridge", fixed, tree.links[1].tip, kind=kind
        ).with_constraints(lock)
        runtime = prepare(spec.build())
        params = runtime.parameters()
        state = runtime.state(params)
        rows = runtime.constraint_equations(params, state)
        block = rows[spec.closures[0]]
        assert block.position_error.shape == (2, 3 if kind == "point" else 6)
        np.testing.assert_allclose(
            host(block.jacobian)[0, :3], [[0, 0], [0.9, 0], [0, -0.4]], atol=1e-12
        )
        result = runtime.constraint_dynamics(params, state)
        np.testing.assert_array_equal(host(result.rank), [2, 2])
        np.testing.assert_array_equal(
            host(result.num_dependent_rows), [2 if kind == "point" else 5] * 2
        )
        np.testing.assert_allclose(host(result.acceleration), 0, atol=1e-10)
        np.testing.assert_allclose(
            host(result.generalized_force), [[0, -0.8 * 9.81 * 0.2]] * 2, atol=1e-10
        )
        np.testing.assert_allclose(
            host(runtime.forward_dynamics(params, state)), 0, atol=1e-10
        )
        assert result.reactions[lock].shape == (2, 1)

    other = sm.CoordinateConstraint(
        "other", tree.joints[1].coordinate(), 0.2, relation="equal"
    )
    runtime = prepare(tree.with_constraints(other).build())
    params = runtime.parameters()
    state = runtime.state(params)
    projected = runtime.project_state(params, state, max_iterations=2)
    np.testing.assert_allclose(host(projected.q)[:, 1], 0.2)
    np.testing.assert_allclose(host(state.q), 0)
    runtime = prepare(tree.with_constraints(lock, other).build())
    params = runtime.parameters()
    with pytest.raises(NumericalError):
        runtime.project_state(params, runtime.state(params), max_iterations=2)
    # Diagonal compliance makes the solve invertible while the two
    # physical rows still prescribe the same tangent direction.
    regularized = runtime.constraint_dynamics(
        params, runtime.state(params), regularization=0.01
    )
    np.testing.assert_array_equal(host(regularized.rank), [1, 1])
    np.testing.assert_array_equal(host(regularized.num_dependent_rows), [1, 1])
    np.testing.assert_allclose(
        host(regularized.reactions[lock]),
        host(regularized.reactions[other]),
        rtol=1.0e-10,
    )
    np.testing.assert_allclose(
        host(regularized.acceleration)[:, 1:]
        + 0.01 * host(regularized.reactions[lock]),
        0.0,
        atol=1.0e-11,
    )


def floating_pin() -> sm.Model:
    """Build a floating deformable rod with a pinned tip.

    Returns:
        Spatial model with four strain coordinates and a free root.
    """
    beam = uniform_rod("beam", 0.2)
    anchor = sm.world_frame.offset(sm.Transform(xyz=(0.2, 0.0, 0.0)))
    spec = sm.ModelSpec(beam, root_joint=sm.JointSpec.free()).constrain(
        "pin", anchor, beam.tip, kind="point"
    )
    return spec.build(
        spatial_discretization=sm.GVS.legendre(
            order=1, strain_components=("kappa_y", "kappa_z")
        )
    )


def check_floating_pin(prepare: Callable, host: Callable) -> None:
    """Compare a pin on a floating GVS rod to the full saddle point system.

    Args:
        prepare: Backend binding for two worlds.
        host: Array conversion for assertions.
    """
    model = floating_pin()
    runtime = prepare(model)
    params = runtime.parameters()
    velocity = np.linspace(-0.2, 0.3, 2 * model.num_generalized_velocities).reshape(
        2, -1
    )
    state = runtime.state(params, v=runtime.import_arrays(velocity))
    rows = runtime.constraint_equations(params, state).values
    jac = host(rows.jacobian)
    displaced = []
    for interval in (1e-5, -1e-5):
        q = runtime.retract_configuration(
            state.q, runtime.import_arrays(interval * velocity)
        )
        trial = runtime.state(params, q=q, v=state.v)
        displaced.append(
            host(runtime.constraint_equations(params, trial).values.velocity_error)
        )
    bias = (displaced[0] - displaced[1]) / 2e-5
    np.testing.assert_allclose(host(rows.acceleration_bias), bias, atol=2e-9)
    result = runtime.constraint_dynamics(params, state)
    mass = host(runtime.inertia_matrix(params, state))
    force = -sum(
        host(getattr(runtime, name)(params, state))
        for name in ("coriolis_force", "gravity_force", "passive_force")
    )
    for w in range(2):
        matrix = np.block([[mass[w], -jac[w].T], [jac[w], np.zeros((3, 3))]])
        reference = np.linalg.solve(matrix, np.r_[force[w], -bias[w]])
        np.testing.assert_allclose(
            host(result.acceleration)[w], reference[:-3], rtol=1e-7, atol=3e-7
        )


def check_projection_momentum(prepare: Callable, host: Callable) -> None:
    """Check momentum balance and physical regularization at a small row.

    Args:
        prepare: Bind a two-world model in double precision.
        host: Copy native arrays for independent reference computations.
    """
    tree = rotary_stage()
    lock = sm.CoordinateConstraint(
        "lock", tree.joints[1].coordinate(), 0.0, relation="equal"
    )
    runtime = prepare(tree.with_constraints(lock).build())
    params = runtime.parameters()
    state = runtime.state(
        params, v=runtime.import_arrays(np.array([[0.0, 1.0], [0.0, -1.0]]))
    )
    projected = runtime.project_state(params, state)
    inertia = host(runtime.inertia_matrix(params, state))
    impulse = np.einsum("wij,wj->wi", inertia, host(projected.v) - host(state.v))
    np.testing.assert_allclose(impulse[:, 0], 0.0, atol=1.0e-12)
    np.testing.assert_allclose(host(projected.v)[:, 1], 0.0, atol=1.0e-12)

    tree = compliant_arm()
    runtime = prepare(
        tree.constrain("pin", sm.world_frame, tree.links[1].tip, kind="point").build()
    )
    params = runtime.parameters()
    state = runtime.state(
        params, q=runtime.import_arrays(np.array([[1.0e-9, 0.0], [0.0, 0.0]]))
    )
    rows = runtime.constraint_equations(params, state).values
    result = runtime.constraint_dynamics(params, state, regularization=0.01)
    residual = np.einsum("wij,wj->wi", host(rows.jacobian), host(result.acceleration))
    np.testing.assert_allclose(
        residual + 0.01 * host(result.reactions.values), 0.0, atol=1.0e-11
    )


def check_projection_budget(prepare: Callable, host: Callable) -> None:
    """Exercise independent convergence, input validation and velocity correction.

    Args:
        prepare: Bind a double precision model in two worlds.
        host: Copy native arrays for assertions.
    """
    tree = compliant_arm()
    anchor = sm.world_frame.offset(sm.Transform(xyz=(0.9, 0.0, 0.0)))
    runtime = prepare(
        tree.constrain("pin", anchor, tree.links[1].tip, kind="point").build()
    )
    params = runtime.parameters()
    guess = runtime.state(
        params,
        q=runtime.import_arrays(np.array([[0.0, 0.0], [0.2, 0.0]])),
        v=runtime.import_arrays(np.ones((2, 2))),
    )
    for limit in (False, 0, 2.5):
        with pytest.raises(ValueError, match="max_iterations"):
            runtime.project_state(params, guess, max_iterations=limit)
    for tolerance in (-1.0, 0.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="tolerance"):
            runtime.project_state(params, guess, tolerance=tolerance)
    _, status = runtime.project_state(params, guess, max_iterations=1, errors="return")
    np.testing.assert_array_equal(host(status.code), [0, 3])
    loose = runtime.project_state(params, guess, max_iterations=1, tolerance=0.01)
    assert abs(host(loose.q)[1, 0]) > 1.0e-6
    result = runtime.project_state(params, guess)
    np.testing.assert_allclose(host(result.q), 0.0, atol=2.0e-11)
    np.testing.assert_allclose(host(result.v), 0.0, atol=2.0e-11)
    np.testing.assert_allclose(host(guess.q)[1, 0], 0.2)
