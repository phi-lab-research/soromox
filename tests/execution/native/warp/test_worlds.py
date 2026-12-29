"""Heterogeneous products and model identity checks on Warp."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

import soromox as smx
from soromox import model as sm
from soromox.execution.warp import commands
from soromox.execution.warp.derivatives import instructions
from tests.cases.mechanisms import CosineBasis, filtered_flexor, hinged_rod
from tests.execution.integration_cases import rotor


@pytest.mark.parametrize("mode", ["mixed", "autodiff"])
def test_layout_products(device: str, mode: str) -> None:
    """Compare five permuted worlds to independent steps and products.

    Args:
        device: CPU or CUDA device.
        mode: Warp derivative policy.
    """
    spec = filtered_flexor()
    a, b = spec.root, hinged_rod().links[1]
    bend = sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    short = spec.build(spatial_discretization=bend)
    long = (
        spec.attach(b, parent=a.tip)
        .with_actuators(
            spec.actuators[0],
            sm.ActuatorSpec(
                "distal",
                transmission=sm.Tendon(
                    sm.Span(
                        b.base,
                        b.tip,
                        routing=sm.routing.PrescribedPath.linear(
                            intercept_yz=(0.0, 0.0)
                        ),
                    )
                ),
                model=sm.DirectEffort(),
            ),
        )
        .build(spatial_discretization=bend)
    )
    fields = (short.parameters[a,].density, long.parameters[a, b].density)

    def rows(x: list) -> wp.array:
        """Upload the specified material or state rows.

        Args:
            x: Nested values in local occurrence order.

        Returns:
            Runtime precision inputs.
        """
        return wp.array(x, dtype=wp.float64, device=device)

    for models in (
        [short, long, short, long, short],
        [long, short, short, short, long],
    ):
        run = smx.ModelRuntime.from_models(
            models, backend="warp", device=device, dtype="float64"
        )
        density = (rows([[950], [1000], [1050]]), rows([[1000, 1100]]))
        params = (
            run.parameters()
            .at[short]
            .set(link_density=density[0])
            .at[long]
            .set(link_density=density[1])
        )
        state = (
            run.state(params)
            .at[short]
            .set(q=rows([[0.1]]))
            .at[long]
            .set(q=rows([[0.1, -0.1], [0.3, -0.2]]))
        )
        control = (
            run.control()
            .at[short]
            .set(u=rows([[2.0]]))
            .at[long]
            .set(u=rows([[3.0, 1.0], [4.0, 1.0]]))
        )
        step = run.integrator(smx.SemiImplicitEuler(), dt=1e-4)
        query = step.query("step", wrt=fields, derivative_mode=mode)
        result, record = query.linearize(params, state, control)
        direction = params.tangent(dict(zip(fields, density, strict=True)))
        dx = record.jvp(params=direction)
        seed = (
            result.tangent()
            .at[short]
            .set(v=rows([[1.0]]))
            .at[long]
            .set(v=rows([[1.0, 1.0]]))
        )
        grad = record.vjp(seed).params
        record.close()
        for m, ref, rho in zip((short, long), fields, density, strict=True):
            one = m.prepare(
                backend="warp",
                device=device,
                dtype="float64",
                num_worlds=len(run.groups[m]),
            )
            p = one.parameters().at[m].set(link_density=rho)
            x = one.state(p, q=state[m].q)
            u = one.control().at[m].set(u=control[m].u)
            local = one.integrator(smx.SemiImplicitEuler(), dt=1e-4).query(
                "step", wrt=(ref,), derivative_mode=mode
            )
            y, linear = local.linearize(p, x, u)
            dy = linear.jvp(params=p.tangent({ref: rho}))
            g = linear.vjp(y.tangent(v=seed[m].v)).params
            np.testing.assert_allclose(result[m].v.numpy(), y.v.numpy())
            np.testing.assert_allclose(dx[m].v.numpy(), dy.v.numpy())
            np.testing.assert_allclose(
                grad[m].link_density.numpy(), g.link_density.numpy()
            )
            assert grad[m].link_density.shape == rho.shape
            np.testing.assert_allclose(
                dx[m].v.numpy().sum(),
                (grad[m].link_density.numpy() * rho.numpy()).sum(),
                atol=1e-10,
            )
            linear.close()


def test_shared_program(device: str) -> None:
    """Pack distinct builds while preserving their independent gradients.

    Args:
        device: Warp device.
    """
    spec = filtered_flexor()
    choice = sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    a, b = (spec.build(spatial_discretization=choice) for _ in range(2))
    run = smx.ModelRuntime.from_models(
        [a, b, a], backend="warp", device=device, dtype="float64"
    )
    params = run.parameters()
    state = run.state(params)
    control = run.control()
    op = run.integrator(smx.SemiImplicitEuler(), dt=1e-4).query(
        "step", wrt=("state", "params")
    )
    with patch.object(
        instructions, "record", wraps=instructions.record
    ) as build_instructions:
        for _ in range(2):
            value, linear = op.linearize(params, state, control)
            seed = value.tangent()
            seed[a].q.fill_(1.0)
            dy = linear.jvp(state=seed)
            dx = linear.vjp(seed)
            np.testing.assert_allclose(
                dy[a].q.numpy().sum(), dx.state[a].q.numpy().sum()
            )
            np.testing.assert_array_equal(dx.state[b].q.numpy(), 0.0)
            linear.close()
        assert build_instructions.call_count == 1
    state[b].v.fill_(1.0)
    energy, linear = run.query("kinetic_energy", wrt=("state",)).linearize(
        params, state
    )
    with linear:
        weights = {m: wp.ones_like(y) for m, y in energy.items()}
        weights[a].zero_()
        grad = linear.vjp(weights).state
        np.testing.assert_array_equal(grad[a].v.numpy(), 0.0)
        np.testing.assert_allclose(grad[b].v.numpy().sum(), 2 * energy[b].numpy().sum())
        assert energy[b].numpy().item() > 0
        with pytest.raises(ValueError, match="cotangent per model"):
            linear.vjp({a: weights[a]})
    targets = {a: spec.root.frame(fraction=(0.25, 0.75)), b: spec.root.tip}
    _, linear = run.query("strain", wrt=("state",)).linearize(params, state, targets)
    np.testing.assert_allclose(linear.jvp(state=seed)[a].numpy()[:, 2], 1.0)
    linear.close()


def test_mixed_analytic_loads(device: str) -> None:
    """Check transpose reductions and the global identity of a failed row.

    Args:
        device: Warp execution device.
    """
    spec = filtered_flexor()
    a, b = [
        spec.build(
            spatial_discretization=sm.GVS.legendre(
                order=i, strain_components=("kappa_z",)
            )
        )
        for i in (0, 1)
    ]
    run = smx.ModelRuntime.from_models(
        [b, a, b], backend="warp", device=device, dtype="float64"
    )
    params = run.parameters()
    state = run.state(params)
    loads = {
        m: wp.ones((1, m.num_generalized_velocities), device=device, dtype=wp.float64)
        for m in run.groups
    }
    op = run.query(
        "forward_dynamics", wrt=("external_force",), derivative_mode="analytic"
    )
    value, linear = op.linearize(params, state, external_force=loads)
    with linear:
        seed = {m: wp.ones_like(x) for m, x in value.items()}
        delta = linear.jvp(external_force=loads)
        grad = linear.vjp(seed).external_force
        for model in run.groups:
            np.testing.assert_allclose(
                grad[model].numpy(), delta[model].numpy().sum(0, keepdims=True)
            )
    state.world(2).assign(q=wp.array([[np.nan, 0.0]], device=device, dtype=wp.float64))
    with pytest.raises(smx.NumericalError, match="world 2:"):
        op.linearize(params, state, external_force=loads)


def test_floating_tangent_transfer(device: str) -> None:
    """Transpose a packed free base into six tangent components.

    Args:
        device: Warp device.
    """
    spec = sm.ModelSpec(rotor().spec.root, root_joint=sm.JointSpec.free())
    a, b = spec.build(), spec.build()
    run = smx.ModelRuntime.from_models(
        [a, b, a], backend="warp", device=device, dtype="float64"
    )
    params, state = run.parameters(), run.allocate_state()
    state[a].v.fill_(0.5)
    op = run.integrator(smx.SemiImplicitEuler(), dt=1e-4).query(
        "step", wrt=("state",), coordinates="tangent"
    )
    value, linear = op.linearize(params, state, run.control())
    with linear:
        seed = value.tangent(coordinates="tangent")
        seed[a].q.fill_(1.0)
        grad = linear.vjp(seed).state
        assert grad[a].q.shape == (2, 6)
        assert grad[a][spec.root_joint].q_indices == tuple(range(6))
        np.testing.assert_array_equal(
            grad[a][spec.root_joint].q.numpy(), grad[a].q.numpy()
        )
        assert grad[b].q.shape == (1, 6)
        np.testing.assert_array_equal(grad[b].q.numpy(), 0.0)
        np.testing.assert_allclose(
            grad[a].q.numpy().sum(), linear.jvp(state=seed)[a].q.numpy().sum()
        )
        with pytest.raises(ValueError, match="shape"):
            linear.vjp(value.tangent())


def test_dispatch_per_layout(device: str) -> None:
    """Hold world count fixed while adding compatible model identities.

    Args:
        device: Warp device.
    """
    spec = rotor().spec
    counts = []
    for count in (2, 4, 8):
        models = [spec.build() for _ in range(count)]
        run = smx.ModelRuntime.from_models(
            models * (8 // count), backend="warp", device=device, dtype="float64"
        )
        params, state, control = run.parameters(), run.allocate_state(), run.control()
        solver = run.integrator(smx.SemiImplicitEuler(), dt=1e-3)
        state[models[1]].v.fill_(1.0)
        with patch.object(commands, "launch", wraps=commands.launch) as launches:
            value = solver.step(params, state, control)
            energy = run.kinetic_energy(params, state)
            run.actuation_matrix(params, state)
            counts.append(launches.call_count)
        assert (energy[models[1]].numpy() > 0).all()
        np.testing.assert_array_equal(energy[models[0]].numpy(), 0.0)
        np.testing.assert_allclose(value[models[1]].q.numpy(), 0.001)
        state[models[1]].v.fill_(float("nan"))
        _, status = solver.step(params, state, control, errors="return")
        np.testing.assert_array_equal(
            np.flatnonzero(status.code.numpy()), np.arange(1, 8, count)
        )
    assert len(set(counts)) == 1


def test_sampled_frame_products(device: str) -> None:
    """Keep distinct custom mode samples for each world in the recording.

    Args:
        device: CPU or CUDA.
    """
    rod = filtered_flexor().with_actuators()
    choice = sm.GVS(
        basis=CosineBasis(strain_components=("sigma_x",)),
        quadrature=sm.GaussLegendre(points=6, intervals=2),
    )
    model = rod.build(spatial_discretization=choice)
    run = model.prepare(backend="warp", device=device, num_worlds=2, dtype="float64")
    params, state = run.parameters(), run.allocate_state()
    target = rod.root.frame(fraction=(0.25, 0.75))
    direction = state.tangent()
    direction.q.fill_(1.0)
    _, linear = run.query("forward_kinematics", wrt=("state",)).linearize(
        params, state, target
    )
    expected = rod.root.length * 0.5 * (np.sin([-0.5, 0.5]) + np.sin(1.0))
    with linear:
        delta = linear.jvp(state=direction)
        np.testing.assert_allclose(delta.numpy()[:, 0, 3], expected, rtol=1e-6)
        seed = np.zeros((2, 4, 4))
        seed[:, 0, 3] = 1.0
        gradient = linear.vjp(wp.array(seed, dtype=wp.float64, device=device))
        np.testing.assert_allclose(gradient.state.q.numpy()[:, 0], expected, rtol=1e-6)


def test_cpu_worker_limit(device: str) -> None:
    """Validate explicit limits and the affinity based CPU default.

    Args:
        device: CPU or CUDA device.
    """
    model = rotor()
    if device != "cpu":
        runtime = model.prepare(backend="warp", device=device, num_worlds=7)
        assert runtime.num_threads is None
        assert runtime._cpu_pool is None
        with pytest.raises(ValueError, match="num_threads"):
            model.prepare(backend="warp", device=device, num_threads=2)
        return
    for invalid in (True, 0, -2, 1.5):
        with pytest.raises(ValueError, match="num_threads"):
            model.prepare(backend="warp", device=device, num_threads=invalid)
    with patch.object(
        commands.os, "sched_getaffinity", return_value={2, 4}, create=True
    ):
        runtime = model.prepare(backend="warp", device=device, num_worlds=7)
        assert runtime.num_threads == 2
    single = model.prepare(backend="warp", device=device, num_threads=8)
    assert single.num_threads == 1
    assert single._cpu_pool is None


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_cpu_world_ranges(solver: str) -> None:
    """Compare uneven disjoint launches and repeated steps with serial execution.

    Args:
        solver: Forward dynamics algorithm under test.
    """
    model = filtered_flexor().build(spatial_discretization=sm.GVS.legendre(order=1))
    options = {
        "backend": "warp",
        "device": "cpu",
        "dtype": "float64",
        "forward_dynamics_solver": solver,
        "num_worlds": 7,
    }
    serial = model.prepare(**options, num_threads=1)
    parallel = model.prepare(**options, num_threads=3)
    assert parallel.num_threads == 3
    rng = np.random.default_rng(528)
    q = rng.normal(0, 0.01, (7, model.num_generalized_coordinates))
    v = rng.normal(0, 0.01, (7, model.num_generalized_velocities))
    # CPU ranges must stay on the selected device even when CUDA is the default.
    with (
        wp.ScopedDevice("cuda:0" if wp.is_cuda_available() else "cpu"),
        patch.object(
            commands, "cpu_world_commands", wraps=commands.cpu_world_commands
        ) as bind,
    ):
        for runtime in (serial, parallel):
            params = runtime.parameters()
            state = runtime.state(
                params, q=runtime.import_arrays(q), v=runtime.import_arrays(v)
            )
            integrator = runtime.integrator(smx.SemiImplicitEuler(), dt=1e-6)
            outputs = []
            for length in (0.12, 0.16):
                params = params.at[model.spec.root].set(
                    length=runtime.import_arrays(np.linspace(length, length + 0.01, 7))
                )
                outputs.append(runtime.forward_dynamics(params, state).numpy().copy())
                result = integrator.rollout(params, state, duration=4e-6)
                outputs.append(result.continuation.state.v.numpy().copy())
            if runtime is serial:
                assert not bind.called
                expected = outputs
            else:
                assert bind.call_count == 1
                np.testing.assert_array_equal(outputs, expected)
                assert not np.array_equal(outputs[0], outputs[2])


def test_shared_cpu_workers() -> None:
    """Reuse a bounded pool across layout grouping and model replacement."""
    first, second = rotor(), rotor()
    runtime = smx.ModelRuntime.from_models(
        [first, second, first, second, first],
        backend="warp",
        device="cpu",
        num_threads=2,
    )
    pool = runtime._cpu_pool
    params = runtime.parameters()
    state = runtime.allocate_state()
    runtime.forward_dynamics(params, state)
    assert all(group.runtime._cpu_pool is pool for group in runtime._layout_groups)
    changed = runtime.replace_models({2: second}, params, state, runtime.control())
    assert changed.runtime._cpu_pool is pool
    assert changed.runtime.num_threads == 2
    changed.runtime.forward_dynamics(changed.params, changed.state)


def test_concurrent_cpu_queries() -> None:
    """Keep native ranges and input buffers isolated between host callers."""
    run = rotor().prepare(backend="warp", device="cpu", num_worlds=7, num_threads=3)
    params = run.parameters()
    state = run.state(params)
    inputs = [
        run.import_arrays(np.full((7, 1), value, dtype=np.float32))
        for value in (1.0, -2.0)
    ]

    def solve(load: wp.array) -> np.ndarray:
        """Evaluate dynamics from one caller.

        Args:
            load: Generalized effort for this batch.

        Returns:
            Independent acceleration rows.
        """
        return run.forward_dynamics(params, state, external_force=load).numpy().copy()

    expected = [solve(load) for load in inputs]
    with ThreadPoolExecutor(max_workers=2) as callers:
        actual = list(callers.map(solve, inputs * 4))
    np.testing.assert_array_equal(actual, expected * 4)
