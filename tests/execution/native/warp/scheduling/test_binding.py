"""Prepared commands and CUDA graph replay on native Warp devices."""

from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

import soromox as smx
from soromox import model as sm
from soromox.execution.warp.scheduling import commands as submit
from tests.cases.mechanisms import (
    filtered_flexor,
    floating_rod_with_payload,
    serial_model,
)
from tests.execution.integration_cases import (
    braced_rod,
    compound_joint,
    coupled_joints,
    coupled_modes,
    rotor,
)


@pytest.mark.parametrize("count", [1, 2, 3])
def test_bound_steps(device: str, count: int) -> None:
    """Compare direct launches with prepared and captured alternating steps.

    Args:
        device: CPU or CUDA.
        count: Number of steps per submission.
    """
    model = rotor()
    run = model.prepare(backend="warp", device=device, num_worlds=2, dtype="float64")
    p, x, y, u, status = (
        run.parameters(),
        run.allocate_state(),
        run.allocate_state(),
        run.control(),
        run.status(),
    )
    solver = run.integrator(smx.RK4(), dt=0.001)
    step = solver.query("step")
    a, b = [
        step.bind(p, start, u, out=end, status=status)
        for start, end in ((x, y), (y, x))
    ]
    assert not a.is_graphable()
    a.warmup()
    b.warmup()
    with pytest.raises(ValueError, match="preceding output"):
        a.capture(a)
    seq = (a, b, a)[:count]
    if device == "cpu":
        with pytest.raises(RuntimeError, match="CUDA"):
            a.capture()
    else:
        assert a.is_graphable()
        with patch.object(wp, "empty", side_effect=AssertionError):
            graph = a.capture(*seq[1:])
    for value in (0.5, 1.5):
        x.world(1).assign(q=run._ops.array(run, [[value]]))
        u.motor.fill_(value)
        p[model.spec.actuators[0]].gear.fill_(value)
        reference = x
        for _ in range(count):
            reference = solver.step(p, reference, u)
        if device == "cpu":
            status.clear()
            for op in seq:
                result = op.launch()
        else:
            result = graph.launch()
        status.raise_if_failed()
        for key, x_ref in reference._leaves.items():
            np.testing.assert_allclose(
                result._leaves[key].numpy(), x_ref.numpy(), atol=1e-13
            )
    with (
        patch.dict(u._leaves, {k: wp.clone(v) for k, v in u._leaves.items()}),
        pytest.raises(RuntimeError, match="storage"),
    ):
        a.launch()


def test_bound_products(device: str) -> None:
    """Replay both derivative directions with changing seeds.

    Args:
        device: CPU or CUDA.
    """
    run = rotor().prepare(backend="warp", device=device, num_worlds=2, dtype="float64")
    p, x, u = run.parameters(), run.allocate_state(), run.control()
    op = run.integrator(smx.SemiImplicitEuler(), dt=0.001).query("step", wrt=("state",))
    result, linear = op.linearize(p, x, u)
    seed = result.tangent()
    seed.v.fill_(2.0)
    forward = linear.bind_jvp(state=seed)
    reverse = linear.bind_vjp(seed=seed)
    for bound in (forward, reverse):
        bound.warmup()
    for bound, is_forward in ((forward, True), (reverse, False)):
        operation = bound.capture() if device != "cpu" else bound
        for factor in (1.0, 3.0):
            seed.v.fill_(factor)
            value = operation.launch()
            expected = linear.jvp(state=seed) if is_forward else linear.vjp(seed).state
            actual = value if is_forward else value.state
            for key, ref in expected._leaves.items():
                np.testing.assert_allclose(
                    actual._leaves[key].numpy(), ref.numpy(), atol=1e-13
                )
    linear.close()
    with pytest.raises(RuntimeError, match="closed"):
        reverse.launch()


@pytest.mark.parametrize("failed_step", [0, 1])
def test_sticky_replay(device: str, failed_step: int) -> None:
    """Locate an invalid command in either half and recover on the next replay.

    Args:
        device: CPU or CUDA.
        failed_step: Zero based index of the invalid command.
    """
    run = rotor().prepare(backend="warp", device=device, num_worlds=2, dtype="float64")
    p, x, y, status = (
        run.parameters(),
        run.allocate_state(),
        run.allocate_state(),
        run.status(),
    )
    commands = [run.control(), run.control()]
    step = run.integrator(smx.SemiImplicitEuler(), dt=0.001).query("step")
    a, b = [
        step.bind(p, start, command, out=end, status=status)
        for (start, end), command in zip(((x, y), (y, x)), commands, strict=True)
    ]
    a.warmup()
    b.warmup()
    x.time.zero_()
    replay = a.capture(b) if device != "cpu" else None
    for invalid in (True, False):
        commands[failed_step].world(1).assign(
            motor=run._ops.array(run, [[np.nan if invalid else 0.3]])
        )
        if replay:
            replay.launch()
        else:
            status.clear()
            a.launch()
            b.launch()
        if invalid:
            np.testing.assert_array_equal(status.step.numpy(), [-1, failed_step])
            np.testing.assert_allclose(status.time.numpy()[1], failed_step * 0.001)
            np.testing.assert_allclose(
                x.time.numpy().ravel(), [0.002, failed_step * 0.001]
            )
        else:
            status.raise_if_failed()
            np.testing.assert_allclose(
                x.time.numpy().ravel(), [0.004, (failed_step + 2) * 0.001]
            )


def test_stream_ownership() -> None:
    """Reject a graph launched on another CUDA stream."""
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    run = rotor().prepare(backend="warp", device="cuda:0")
    step = run.integrator(smx.RK4(), dt=0.001).query("step")
    op = step.bind(
        run.parameters(),
        run.allocate_state(),
        run.control(),
        out=run.allocate_state(),
        status=run.status(),
    )
    op.warmup()
    replay = op.capture()
    with (
        wp.ScopedStream(wp.Stream(run.device)),
        pytest.raises(RuntimeError, match="stream"),
    ):
        replay.launch()


@pytest.mark.parametrize("solver", ["dense", "recursive"])
@pytest.mark.parametrize("steps", [1, 2, 3])
@pytest.mark.parametrize(
    "method", [smx.SemiImplicitEuler(), smx.LinearlyImplicitEuler()]
)
def test_consecutive_steps(
    solver: str, steps: int, method: smx.IntegrationMethod
) -> None:
    """Continue from the accepted state on heterogeneous CUDA graphs.

    Args:
        solver: Mechanical solver.
        steps: Consecutive advances per submission.
        method: Partitioned Euler method to capture.
    """
    if not wp.is_cuda_available():
        pytest.skip("Requires CUDA")
    rod = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    models = [
        rod,
        serial_model(),
        floating_rod_with_payload(),
        rod,
        coupled_joints(),
        braced_rod(),
        coupled_modes(),
        compound_joint(),
        compound_joint(),
    ]
    run = smx.ModelRuntime.from_models(
        models,
        backend="warp",
        device="cuda:0",
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    params, state, control, status = (
        run.parameters(),
        run.allocate_state(),
        run.control(),
        run.status(),
    )
    integrator = run.integrator(method, dt=1e-5)
    state[rod].v.fill_(0.2)
    with pytest.raises(ValueError, match="positive"):
        integrator.capture(params, state, control, steps=0, status=status)
    graph = integrator.capture(params, state, control, steps=steps, status=status)
    np.testing.assert_array_equal(state[rod].time.numpy(), 0.0)
    # Equal layouts with independent pitch edits reuse the captured launches.
    wrist = models[-1].spec.root_joint
    lead = wrist.coordinate(motion=wrist.motions[1])
    params[lead].pitch.fill_(0.025)
    expected = state
    for iteration in range(2):
        for _ in range(steps):
            expected = integrator.step(params, expected, control)
        assert graph.launch() is state
        status.raise_if_failed()
        for key, x in expected._leaves.items():
            np.testing.assert_allclose(
                state._leaves[key].numpy(), x.numpy(), atol=1e-11
            )
        np.testing.assert_allclose(
            state[rod].time.numpy(), (iteration + 1) * steps * integrator.dt
        )


@pytest.mark.parametrize("mode", ["mixed", "autodiff"])
def test_grouped_products(device: str, mode: str) -> None:
    """Change seeds between launches of heterogeneous derivative programs.

    Args:
        device: CPU or CUDA device.
        mode: Derivative strategy.
    """
    a = rotor()
    b = a.spec.build()
    c = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    run = smx.ModelRuntime.from_models(
        [a, c, b, a], backend="warp", device=device, dtype="float64"
    )
    params, state = run.parameters(), run.allocate_state()
    for model in run.groups:
        state[model].v.fill_(0.3)
    value, linear = run.query(
        "kinetic_energy", wrt=("state",), derivative_mode=mode
    ).linearize(params, state)
    with linear:
        direction = state.tangent()
        seed = {m: wp.ones_like(x) for m, x in value.items()}
        forward, reverse = linear.bind_jvp(state=direction), linear.bind_vjp(seed=seed)
        forward.warmup()
        reverse.warmup()
        if device != "cpu":
            forward, reverse = forward.capture(), reverse.capture()
        for factor in (1.0, 3.0):
            for index, m in enumerate(run.groups):
                direction[m].v.fill_(factor + index)
                seed[m].fill_(factor + index)
            dy = forward.launch()
            grad = reverse.launch().state
            ref = linear.jvp(state=direction)
            adj = linear.vjp(seed).state
            for model in run.groups:
                np.testing.assert_allclose(dy[model].numpy(), ref[model].numpy())
                np.testing.assert_allclose(grad[model].v.numpy(), adj[model].v.numpy())


@pytest.mark.parametrize("solver", ["dense", "recursive"])
def test_packed_steps(device: str, solver: str) -> None:
    """Pack noncontiguous rows and recover independently from an invalid command.

    Args:
        device: CPU or CUDA.
        solver: Forward dynamics algorithm.
    """
    a, b = rotor(), rotor()
    run = smx.ModelRuntime.from_models(
        [a, b, a],
        backend="warp",
        device=device,
        dtype="float64",
        forward_dynamics_solver=solver,
    )
    p, x, y, u = (
        run.parameters(),
        run.allocate_state(),
        run.allocate_state(),
        run.control(),
    )
    status = run.status()
    integrator = run.integrator(smx.SemiImplicitEuler(), dt=0.001)
    step = integrator.query("step")
    with pytest.raises(ValueError, match="independent"):
        step.bind(p, x, u, out=x, status=status)
    forward = step.bind(p, x, u, out=y, status=status)
    backward = step.bind(p, y, u, out=x, status=status)
    forward.warmup()
    backward.warmup()
    graph = forward.capture(backward) if device != "cpu" else None
    x[a].time.zero_()
    x[b].time.zero_()
    u[a].motor.fill_(0.5)
    u[b].motor.fill_(np.nan)
    for fail in (True, False):
        if not fail:
            u[b].motor.fill_(1.25)
            expected = integrator.step(p, integrator.step(p, x, u), u)
        if graph:
            graph.launch()
        else:
            status.clear()
            forward.launch()
            backward.launch()
        if fail:
            np.testing.assert_array_equal(status.step.numpy(), [-1, 0, -1])
            np.testing.assert_allclose(x[a].time.numpy(), 0.002)
            np.testing.assert_allclose(x[b].time.numpy(), 0.0)
            assert x[b].v.numpy().item() == 0.0
        else:
            status.raise_if_failed()
            for key, leaf in x._leaves.items():
                np.testing.assert_allclose(leaf.numpy(), expected._leaves[key].numpy())


def test_packed_binding_count(device: str) -> None:
    """Bind one command sequence per layout regardless of model count.

    Args:
        device: CPU or CUDA.
    """
    counts = []
    for count in (2, 16):
        run = smx.ModelRuntime.from_models(
            [rotor() for _ in range(count)], backend="warp", device=device
        )
        step = run.integrator(smx.SemiImplicitEuler(), dt=0.001).query("step")
        with patch.object(submit, "launch", wraps=submit.launch) as launches:
            step.bind(
                run.parameters(),
                run.allocate_state(),
                run.control(),
                out=run.allocate_state(),
                status=run.status(),
            )
            counts.append(launches.call_count)
    assert counts[0] == counts[1] > 0
