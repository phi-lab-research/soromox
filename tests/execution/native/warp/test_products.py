"""Derivative products in Warp."""

from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

from soromox import model as sm
from soromox.execution.warp.derivatives import instructions, products
from soromox.execution.warp.mechanics.expressions import assembly
from soromox.execution.warp.mechanics.inertia_solve import EffectiveInertiaFactors
from soromox.execution.warp.mechanics.workspace import runtime_workspace
from tests.cases.mechanisms import (
    compliant_arm,
    filtered_flexor,
    floating_rod_with_payload,
    serial_model,
)
from tests.execution.derivative_cases import (
    check_forward_dynamics_derivatives,
    check_products,
    check_straight_rod_jacobian,
)
from tests.execution.integration_cases import compound_joint


@pytest.mark.parametrize("solver", ["recursive", "dense"])
def test_products(solver: str, device: str) -> None:
    """Check articulated dynamics and filtered actuator products on Warp.

    Args:
        solver: Forward dynamics method.
        device: CPU or CUDA device.
    """
    check_products(
        lambda m: m.prepare(
            forward_dynamics_solver=solver,
            backend="warp",
            device=device,
            num_worlds=2,
            dtype="float64",
        ),
        lambda x: wp.array(x, dtype=wp.float64, device=device),
        lambda x: x.numpy(),
    )


@pytest.mark.parametrize("solver", ["recursive", "dense"])
def test_independent_recordings(device: str, solver: str) -> None:
    """Reuse static instructions while keeping live partials independent.

    Args:
        device: CPU or CUDA device.
        solver: Method used for the primal acceleration.
    """
    model = compliant_arm().build()
    runtime = model.prepare(
        forward_dynamics_solver=solver,
        backend="warp",
        device=device,
        dtype="float64",
        num_worlds=2,
    )
    params = runtime.parameters()
    state = runtime.state(params)
    link = model.spec.links[-1]
    changed = params.at[link].set(
        mass=wp.array([0.7, 0.9], dtype=wp.float64, device=device)
    )
    load = wp.array([[0.0, 1.0], [0.0, 1.0]], dtype=wp.float64, device=device)
    op = runtime.query("forward_dynamics", wrt=("external_force", "state"))
    with patch.object(instructions, "record", wraps=instructions.record) as record:
        with op.linearize(params, state, external_force=load)[1] as first:
            before = first.jvp(external_force=load).numpy()
            with op.linearize(changed, state, external_force=load)[1] as second:
                after = second.jvp(external_force=load).numpy()
            np.testing.assert_allclose(first.jvp(external_force=load).numpy(), before)
        assert record.call_count == 1
    np.testing.assert_allclose(after[:, 1], 1 / (0.02 + np.array([0.7, 0.9]) * 0.04))
    assert not np.allclose(before, after)


@pytest.mark.parametrize("solver", ["dense", "recursive"])
@pytest.mark.parametrize("compound", [False, True])
def test_force_solve(device: str, solver: str, compound: bool) -> None:
    """Apply saved factors to shared force seeds in both directions.

    Args:
        device: CPU or CUDA device.
        solver: Forward dynamics method.
        compound: Use the offset compound joint with a lead screw.
    """
    model = compound_joint() if compound else compliant_arm().build()
    run = model.prepare(
        backend="warp",
        device=device,
        dtype="float64",
        num_worlds=2,
        forward_dynamics_solver=solver,
    )
    params = run.parameters()
    state = run.state(params, q=run._ops.array(run, [[0.1, 0.3], [0.0, 0.2]]))
    force = run._ops.array(run, [[1.0, 2.0]])
    seed = run._ops.array(run, [[0.25, 0.1], [0.1, -0.5]])
    inertia = run.inertia_matrix(params, state).numpy()
    for mode in ("mixed", "analytic"):
        op = run.query(
            "forward_dynamics", wrt=("external_force",), derivative_mode=mode
        )
        with (
            patch.object(instructions, "record", side_effect=AssertionError),
            op.linearize(params, state, external_force=force)[1] as linear,
        ):
            changed = params.at[model.spec.links[-1]].set(
                mass=run._ops.array(run, [1.3])
            )
            op.linearize(changed, state, external_force=force)[1].close()
            direction = linear.jvp(external_force=force).numpy()
            gradient = linear.vjp(seed).external_force.numpy()
        np.testing.assert_allclose(
            (inertia @ direction[..., None])[..., 0],
            np.repeat(force.numpy(), 2, axis=0),
        )
        expected = np.linalg.solve(inertia, seed.numpy()[..., None])[..., 0]
        np.testing.assert_allclose(gradient, expected.sum(axis=0, keepdims=True))


def test_autodiff_directions(device: str) -> None:
    """Check separate Jet and tape products without the analytical solve.

    Args:
        device: CPU or CUDA device.
    """
    model = compliant_arm().build()
    run = model.prepare(backend="warp", device=device, dtype="float64", num_worlds=2)
    params = run.parameters()
    state = run.state(params, q=run._ops.array(run, [[0.1, 0.3], [0.0, 0.2]]))
    force = run._ops.array(run, [[1.0, 2.0]])
    seed = run._ops.array(run, [[0.25, 0.1], [0.1, -0.5]])
    inertia = run.inertia_matrix(params, state).numpy()
    for mode in ("jvp", "vjp"):
        query = run.query(
            "forward_dynamics",
            wrt=("external_force",),
            derivative_mode="autodiff",
            modes=(mode,),
        )
        with (
            patch.object(products, "_force_products", side_effect=AssertionError),
            patch.object(
                products, "local_partials", wraps=products.local_partials
            ) as record,
            query.linearize(params, state, external_force=force)[1] as linear,
        ):
            for _ in range(2):
                if mode == "jvp":
                    out = linear.jvp(external_force=force)
                    np.testing.assert_allclose(
                        (inertia @ out.numpy()[..., None])[..., 0],
                        np.repeat(force.numpy(), 2, axis=0),
                    )
                else:
                    gradient = linear.vjp(seed).external_force.numpy()
                    expected = np.linalg.solve(inertia, seed.numpy()[..., None])[..., 0]
                    np.testing.assert_allclose(
                        gradient, expected.sum(axis=0, keepdims=True)
                    )
            assert record.call_count == 1
            assert record.call_args.kwargs["modes"] == (mode,)


@pytest.mark.parametrize("solver", ["recursive", "dense"])
def test_variable_strain_autodiff(device: str, solver: str) -> None:
    """Compare Warp Jets to finite differences and the tape to the transpose.

    Args:
        device: CPU or CUDA device.
        solver: Method used for the primal acceleration.
    """
    model = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    run = model.prepare(
        forward_dynamics_solver=solver,
        backend="warp",
        device=device,
        num_worlds=2,
        dtype="float64",
    )
    params = run.parameters()
    q = np.array([[0.7, 0.8], [9.0, -0.7]])
    direction = np.array([[0.2, -0.15], [0.1, 0.35]])
    velocity = wp.array([[0.1, -0.08], [0.02, 0.01]], dtype=wp.float64, device=device)
    seed = wp.array([[1.0, 2.0], [-0.3, 0.6]], dtype=wp.float64, device=device)
    state = run.state(params, q=wp.array(q, device=device), v=velocity)
    query = run.query("forward_dynamics", derivative_mode="autodiff", wrt=("state",))
    with query.linearize(params, state)[1] as linear:
        tangent = state.tangent(q=wp.array(direction, device=device))
        product = linear.jvp(state=tangent).numpy()
        cotangent = linear.vjp(seed).state.q.numpy()

    h = 1e-5
    plus = run.state(params, q=wp.array(q + h * direction, device=device), v=velocity)
    minus = run.state(params, q=wp.array(q - h * direction, device=device), v=velocity)
    difference = (
        run.forward_dynamics(params, plus).numpy()
        - run.forward_dynamics(params, minus).numpy()
    )
    np.testing.assert_allclose(product, difference / (2 * h), rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(
        (product * seed.numpy()).sum(axis=1),
        (direction * cotangent).sum(axis=1),
        rtol=1e-9,
    )


@pytest.mark.parametrize("mode", ["mixed", "autodiff"])
def test_rod_motion_derivatives(device: str, mode: str) -> None:
    """Check shared SE(3) weights for coupled twist, bending and shear.

    Args:
        device: Warp execution device.
        mode: Implicit differentiation or explicit elimination.
    """
    model = (
        filtered_flexor()
        .with_actuators()
        .build(
            spatial_discretization=sm.GVS.legendre(
                order=1, cells=2, strain_components=("kappa_x", "kappa_z", "sigma_y")
            )
        )
    )
    check_forward_dynamics_derivatives(
        model.prepare(
            backend="warp",
            device=device,
            num_worlds=2,
            dtype="float64",
            forward_dynamics_solver="recursive",
        ),
        lambda x: x.numpy(),
        derivative_mode=mode,
    )


@pytest.mark.parametrize("name", ["inertia_product", "inverse_dynamics"])
def test_effort_actions(name: str, device: str) -> None:
    """Check both acceleration products without recording a dense matrix.

    Args:
        name: Required or inertial effort query.
        device: Execution device.
    """
    model = serial_model()
    run = model.prepare(backend="warp", num_worlds=2, dtype="float64", device=device)
    p = run.parameters()
    x = run.state(p)
    rng = np.random.default_rng(9)
    seed = run.import_arrays(rng.normal(size=(2, model.num_generalized_velocities)))
    expected = run.inertia_product(p, x, seed).numpy()
    op = run.query(name, wrt=("acceleration",))
    with (
        patch.object(assembly, "assemble", side_effect=AssertionError),
        op.linearize(p, x, seed)[1] as record,
    ):
        np.testing.assert_allclose(
            record.jvp(acceleration=seed).numpy(), expected, atol=1e-10
        )
        np.testing.assert_allclose(
            record.vjp(seed).acceleration.numpy(), expected, atol=1e-10
        )


@pytest.mark.parametrize("mode", ["mixed", "autodiff"])
def test_root_translation(mode: str) -> None:
    """Keep the free root translation out of the mechanical residual.

    Args:
        mode: Implicit or explicit differentiation of the block solve.
    """
    model = floating_rod_with_payload()
    run = model.prepare(
        backend="warp",
        device="cpu",
        num_worlds=1,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    p = run.parameters()
    rng = np.random.default_rng(7)
    delta = run.import_arrays(
        rng.normal(0, 0.02, (1, model.num_generalized_velocities))
    )
    x = run.state(p, q=run.retract_configuration(run.state(p).q, delta), v=delta)
    op = run.query("forward_dynamics", wrt=("state",), derivative_mode=mode)
    with op.linearize(p, x, external_force=delta)[1] as record:
        gradient = record.vjp(delta).state
        np.testing.assert_array_equal(gradient.q.numpy()[:, 4:7], 0.0)
        np.testing.assert_array_equal(gradient.v.numpy()[:, 3:6], 0.0)


def test_straight_rod_jacobian(device: str) -> None:
    """Check the pose derivative of a straight planar rod.

    Args:
        device: Warp device alias.
    """
    check_straight_rod_jacobian(
        lambda m: m.prepare(backend="warp", device=device, dtype="float64"),
        lambda x: x.numpy(),
    )


@pytest.mark.parametrize("solver", ["dense", "recursive"])
@pytest.mark.parametrize("copy", [False, True])
def test_generalized_loads(device: str, solver: str, copy: bool) -> None:
    """Compare accelerations for multiple loads with the dense inertia reference.

    Args:
        device: CPU or CUDA device.
        solver: Factorization retained after the primal.
        copy: Keep independent factors across reuse of the workspace.
    """
    model = compound_joint()
    run = model.prepare(
        backend="warp",
        device=device,
        num_worlds=2,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    params = run.parameters()
    state = run.state(params, q=run.import_arrays(np.array([[0.1, 0.3], [0.0, 0.2]])))
    workspace = runtime_workspace(run, "forward_dynamics")
    run.forward_dynamics(params, state, workspace=workspace)
    factors = EffectiveInertiaFactors.from_workspace(workspace.groups[model], copy=copy)
    if copy:
        run.forward_dynamics(params, run.state(params), workspace=workspace)
    loads = np.array([[[1.0, 0.0], [0.0, 1.0], [1.0, -2.0]]])
    result = wp.empty((2, 3, 2), dtype=wp.float64, device=device)
    factors.solve_generalized_loads(run.import_arrays(loads), result)
    inertia = run.inertia_matrix(params, state).numpy()
    np.testing.assert_allclose(
        result.numpy() @ inertia, np.repeat(loads, 2, axis=0), atol=1e-12
    )

    inputs = run.import_arrays(loads)
    for size in (1, 2, 4):
        result.zero_()
        factors.solve_generalized_loads(inputs, result, max_concurrent_loads=size)
        np.testing.assert_allclose(
            result.numpy() @ inertia, np.repeat(loads, 2, axis=0), atol=1e-12
        )
    with pytest.raises(ValueError, match="positive"):
        factors.solve_generalized_loads(inputs, result, max_concurrent_loads=0)
    single = wp.empty((2, 1, 2), dtype=wp.float64, device=device)
    factors.solve_generalized_loads(run.import_arrays(loads[:, :1].copy()), single)
    np.testing.assert_allclose(single.numpy(), result.numpy()[:, :1], atol=1.0e-12)
    with pytest.raises(ValueError, match="independent"):
        factors.solve_generalized_loads(single, single)
    destination = single.reshape((2, 2))
    for shape in ((3, 2), (2, 1), (2, 1, 2), (0, 2)):
        with pytest.raises(ValueError, match="matching"):
            factors.solve_generalized_load(
                wp.empty(shape, dtype=wp.float64, device=device), destination
            )
    with pytest.raises(ValueError, match="independent"):
        factors.solve_generalized_load(destination, destination)
    with pytest.raises(ValueError, match="matching"):
        factors.solve_generalized_load(destination, destination[:1])
    factors.solve_generalized_load(
        wp.ones((1, 2), dtype=wp.float32, device=device), destination
    )
    np.testing.assert_allclose(
        np.einsum("wij,wj->wi", inertia, destination.numpy()), 1.0, atol=1.0e-12
    )
    if device != "cpu":
        inputs = run.import_arrays(loads)
        with wp.ScopedCapture(device=device) as capture:
            factors.solve_generalized_loads(inputs, result, max_concurrent_loads=2)
        inputs.fill_(2.0)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(result.numpy() @ inertia, 2.0, atol=1.0e-12)
