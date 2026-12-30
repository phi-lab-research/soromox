"""Constraint equations in JAX."""

import jax
import numpy as np
import pytest

from soromox import model as sm
from tests.cases.mechanisms import compliant_arm, rotary_stage
from tests.execution.constraint_cases import (
    check_constraints,
    check_floating_pin,
    check_projection_budget,
    check_projection_momentum,
    floating_pin,
)


def test_floating_pin_precision() -> None:
    """Check GPU matrix precision against a double precision saddle point solve."""
    if jax.default_backend() != "gpu":
        pytest.skip("Reduced precision GPU matrix products require CUDA")
    model = floating_pin()
    velocity = np.linspace(-0.3, 0.3, 8 * model.num_generalized_velocities).reshape(
        8, -1
    )
    with jax.enable_x64(True), jax.default_device(jax.devices("gpu")[0]):
        runtime = model.prepare(
            backend="jax", device="cuda:0", num_worlds=8, dtype="float64"
        )
        params = runtime.parameters()
        state = runtime.state(params, v=runtime.import_arrays(velocity))
        rows = runtime.constraint_equations(params, state).values
        jac = np.asarray(rows.jacobian)
        terms = runtime.dynamics_terms(params, state)
        matrix = np.block(
            [
                [np.asarray(terms.inertia_matrix), -jac.swapaxes(1, 2)],
                [jac, np.zeros((8, 3, 3))],
            ]
        )
        load = -np.asarray(
            terms.coriolis_force + terms.gravity_force + terms.passive_force
        )
        rhs = np.c_[load, -np.asarray(rows.acceleration_bias)]
        reference = np.linalg.solve(matrix, rhs[..., None])[:, :-3, 0]
        for solver in ("recursive", "dense"):
            single = model.prepare(
                backend="jax",
                device="cuda:0",
                num_worlds=8,
                dtype="float32",
                forward_dynamics_solver=solver,
            )
            physical = single.parameters()
            trial = single.state(
                physical, v=single.import_arrays(velocity.astype(np.float32))
            )
            evaluate = jax.jit(single.constraint_dynamics, static_argnames=("errors",))
            result, status = evaluate(physical, trial, errors="return")
            status.raise_if_failed()
            error = np.linalg.norm(np.asarray(result.acceleration) - reference)
            assert error < 1e-4 * np.linalg.norm(reference)


def test_constraints() -> None:
    """Check simultaneous rank deficient closure equations."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        for check in (
            check_constraints,
            check_floating_pin,
            check_projection_momentum,
            check_projection_budget,
        ):
            check(
                lambda m: m.prepare(
                    backend="jax", device="cpu", num_worlds=2, dtype="float64"
                ),
                np.asarray,
            )


def test_closed_projection_derivative() -> None:
    """Remove normal perturbations even if the initial position is consistent."""
    with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
        tree = compliant_arm()
        lock = sm.CoordinateConstraint(
            "lock", tree.joints[1].coordinate(), 0.0, relation="equal"
        )
        runtime = (
            tree.with_constraints(lock)
            .build()
            .prepare(backend="jax", device="cpu", dtype="float64")
        )
        params = runtime.parameters()

        def project(q: jax.Array) -> jax.Array:
            """Project stored coordinates.

            Args:
                q: Initial coordinates in one world.

            Returns:
                Projected coordinates.
            """
            return runtime.project_state(
                params, runtime.state(params, q=q), errors="return"
            )[0].q

        jac = jax.jacrev(project)(runtime.state(params).q)
        np.testing.assert_allclose(
            np.asarray(jac).reshape(2, 2), np.diag([1.0, 0.0]), atol=1.0e-12
        )


def test_mixed_scale_projection() -> None:
    """Keep a millimetre pin independent of a unit angular constraint in FP32."""
    tree = rotary_stage()
    offset = sm.Transform(xyz=(0.001, 0, 0))
    lock = sm.CoordinateConstraint(
        "hold", tree.joints[1].coordinate(), 0.0, relation="equal"
    )
    model = (
        tree.constrain(
            "pin",
            sm.world_frame.offset(offset),
            tree.root.base.offset(offset),
            kind="point",
        )
        .with_constraints(lock)
        .build()
    )
    run = model.prepare(backend="jax", device="cpu", dtype="float32")
    params = run.parameters()
    guess = run.state(params, q=run.import_arrays(np.array([[0.2, 0.1]], np.float32)))
    projected = run.project_state(params, guess)
    np.testing.assert_allclose(projected.q, 0.0, atol=0.002)
