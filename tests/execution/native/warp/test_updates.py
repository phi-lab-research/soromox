"""Design replacements at Warp episode boundaries."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

import soromox as smx
from soromox import model as sm
from soromox.execution.warp import updates
from soromox.execution.warp.derivatives import products
from soromox.model import presets
from tests.cases.mechanisms import filtered_flexor, hinged_rod
from tests.execution.integration_cases import rotor


def test_replacement(device: str) -> None:
    """Replace world three and check retained memory, capacity and reset.

    Args:
        device: CPU or CUDA.
    """
    a, b = rotor(), rotor()
    choice = sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    rod = filtered_flexor().build(spatial_discretization=choice)
    run = smx.ModelRuntime.from_models(
        [a, b, a, b, a], backend="warp", device=device, dtype="float64"
    )
    p, x, u = run.parameters(), run.allocate_state(), run.control()
    x[b].q.fill_(0.25)
    x[b].actuator_state.fill_(1.5)
    x[b].time.fill_(2.0)
    u[b].u.fill_(0.5)
    p[b][b.spec.root].mass.fill_(2.0)
    old_a = x[a].q.ptr
    old_b = x[b].q.ptr
    solver = run.integrator(smx.RK4(), dt=1e-4)
    checkpoint = solver.rollout(p, x, u, duration=1e-4).continuation
    plan = run.plan_update({3: rod})
    assert plan.explain()["worlds"] == (3,)
    assert plan.explain()["recapture"]
    next_run, params, state, controls = plan.apply(p, x, u)
    assert state[a].q.ptr == old_a
    assert state[b].q.ptr == old_b
    assert state[rod].world_ids == (3,)
    np.testing.assert_equal(state[b].q.numpy(), [[0.25]])
    np.testing.assert_equal(state[b].actuator_state.numpy(), [[1.5]])
    np.testing.assert_equal(state[rod].actuator_state.numpy(), [[0.0]])
    np.testing.assert_equal(state[rod].time.numpy(), [[0.0]])
    np.testing.assert_equal(controls[rod].u.numpy(), [[0.0]])
    np.testing.assert_equal(controls[b].u.numpy(), [[0.5]])
    np.testing.assert_equal(params[b][b.spec.root].mass.numpy(), [2.0])
    reference = rod.prepare(backend="warp", device=device, dtype="float64")
    ref = reference.integrator(smx.RK4(), dt=1e-4).step(
        reference.parameters(), reference.allocate_state(), reference.control()
    )
    result = next_run.integrator(smx.RK4(), dt=1e-4).step(params, state, controls)
    np.testing.assert_allclose(result[rod].v.numpy(), ref.v.numpy())
    with pytest.raises(RuntimeError, match="retired"):
        solver.resume(checkpoint, p, u, duration=1e-4)
    with pytest.raises(RuntimeError, match="retired"):
        plan.apply(p, x, u)
    back = next_run.plan_update({3: b})
    final, params, state, controls = back.apply(params, state, controls)
    assert state[b].q.ptr == old_b
    assert back.explain()["capacity_overflows"] > 0
    np.testing.assert_equal(state[b].q.numpy(), [[0.25], [0.0]])
    np.testing.assert_equal(params[b][b.spec.root].mass.numpy(), [2.0, 1.0])
    np.testing.assert_equal(controls[b].u.numpy(), [[0.5], [0.0]])
    assert final.models == (a, b, a, b, a)


def test_update_guards(device: str) -> None:
    """Reject live recordings and leave the old runtime valid after a failure.

    Args:
        device: CPU or CUDA.
    """
    model = rotor()
    run = model.prepare(backend="warp", device=device)
    p, x, u = run.parameters(), run.allocate_state(), run.control()
    with pytest.raises(ValueError):
        run.plan_update({-1: model})
    plan = run.plan_update({0: rotor()})
    query = run.query("inertia_matrix", wrt=("state",))
    with query.linearize(p, x)[1], pytest.raises(RuntimeError, match="recordings"):
        plan.apply(p, x, u)
    with wp.Tape(), pytest.raises(RuntimeError, match="recordings"):
        plan.apply(p, x, u)
    x.q.fill_(0.2)
    with (
        patch.object(updates.defaults, "control", side_effect=MemoryError),
        pytest.raises(MemoryError),
    ):
        plan.apply(p, x, u)
    np.testing.assert_allclose(x.q.numpy(), 0.2)
    np.testing.assert_allclose(run.inertia_matrix(p, x).numpy(), 1.0)
    plan.apply(p, x, u)
    with pytest.raises(RuntimeError, match="retired"):
        query.linearize(p, x)


def test_material_rows(device: str) -> None:
    """Keep the correct point inertia abscissa after removing an occurrence.

    Args:
        device: CPU or CUDA.
    """
    spec = filtered_flexor()
    tip = sm.InertiaSpec(
        "sensor", frame=spec.root.frame(fraction=(0.25, 0.5, 0.75)), mass=0.01
    )
    model = spec.with_inertias(tip).build(
        spatial_discretization=sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    )
    run = model.prepare(backend="warp", device=device, num_worlds=3, dtype="float64")
    p, x, u = run.parameters(), run.allocate_state(), run.control()
    expected = run.inertia_matrix(p, x).numpy()
    assert expected[0, 0, 0] < expected[2, 0, 0]
    new, p, x, u = run.plan_update({1: rotor()}).apply(p, x, u)
    np.testing.assert_allclose(
        new.inertia_matrix(p, x)[model].numpy(), expected[[0, 2]]
    )


def test_reuse_cuda_graph() -> None:
    """Retain graph addresses across a gravity edit and reject a changed basis."""
    if not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    a = rotor()
    b = replace(a.spec, gravity=(1.0, 0.0, -9.81)).build()
    run = a.prepare(backend="warp", device="cuda:0")
    p, x, y, u, status = (
        run.parameters(),
        run.allocate_state(),
        run.allocate_state(),
        run.control(),
        run.status(),
    )
    op = run.integrator(smx.RK4(), dt=1e-4).query("step")
    ab = op.bind(p, x, u, out=y, status=status)
    ba = op.bind(p, y, u, out=x, status=status)
    ab.warmup()
    ba.warmup()
    graph = ab.capture(ba)
    plan = run.plan_update({0: b})
    assert not plan.explain()["recapture"]
    new, p, x, u = plan.apply(p, x, u)
    with pytest.raises(RuntimeError, match="retired"):
        graph.launch()
    replay = plan.rebind(graph)
    assert replay.graph is graph.graph
    assert plan.explain()["reused_graphs"] == 1
    u.motor.fill_(1.0)
    replay.launch()
    status.raise_if_failed()
    np.testing.assert_allclose(x.time.numpy(), 2e-4)
    assert x.v.numpy().item() > 0
    rod = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    change = new.plan_update({0: rod})
    change.apply(p, x, u)
    with pytest.raises(ValueError, match="new graph"):
        change.rebind(replay)
    with pytest.raises(RuntimeError, match="retired"):
        replay.launch()


def test_reuse_workspace(device: str) -> None:
    """Rebind an existing inertia workspace to an independently built pendulum.

    Args:
        device: CPU or CUDA.
    """
    first, second = (
        presets.pendulum(lengths=(0.4,), masses=(mass,)).build() for mass in (1.0, 2.0)
    )
    run = first.prepare(backend="warp", device=device, dtype="float64")
    p, x = run.parameters(), run.allocate_state()
    before = run.inertia_matrix(p, x).numpy().copy()
    plan = run.plan_update({0: second})
    new, p, x, _ = plan.apply(p, x, run.control())
    assert plan.explain()["reused_workspaces"] == 1
    np.testing.assert_allclose(new.inertia_matrix(p, x).numpy(), 2 * before)


def test_distinct_masses(device: str) -> None:
    """Share a program while preserving each model's inertia and gradient.

    Args:
        device: CPU or CUDA.
    """
    a, b = (
        presets.pendulum(lengths=(0.4,), masses=(mass,)).build() for mass in (1.0, 2.0)
    )
    run = smx.ModelRuntime.from_models(
        [a, b, a], backend="warp", device=device, dtype="float64"
    )
    p, x = run.parameters(), run.allocate_state()
    for model in run.groups:
        x[model].v.fill_(1.0)
    op = run.query("kinetic_energy", wrt=("state",))
    with patch.object(products, "record", wraps=products.record) as compile_program:
        value, linear = op.linearize(p, x)
        with linear:
            grad = linear.vjp({m: wp.ones_like(y) for m, y in value.items()}).state
            for m, mass in ((a, 1.0), (b, 2.0)):
                inertia = mass * 0.4**2 / 3
                np.testing.assert_allclose(value[m].numpy(), inertia / 2)
                np.testing.assert_allclose(grad[m].v.numpy(), inertia)
        assert compile_program.call_count == 1


def test_strain_after_mount_selection(device: str) -> None:
    """Select surviving mount rows for both forward queries and products.

    Args:
        device: CPU or CUDA.
    """
    spec = filtered_flexor().with_actuators()
    a, b = spec.root, hinged_rod().links[1]
    basis = sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    m = spec.attach(b, parent=a.frame(fraction=(0.25, 0.5, 0.75))).build(
        spatial_discretization=basis
    )
    other = spec.build(spatial_discretization=basis)
    run = m.prepare(backend="warp", device=device, dtype="float64", num_worlds=3)
    p, x, u = run.parameters(), run.allocate_state(), run.control()
    x.q.fill_(0.1)
    reference = run.strain(p, x, b.tip).numpy()[[0, 2]]
    poses = run.forward_kinematics(p, x, b.tip).numpy()[[0, 2]]
    run, p, x, u = run.plan_update({1: other}).apply(p, x, u)
    frames = {m: b.tip, other: a.tip}
    np.testing.assert_allclose(run.forward_kinematics(p, x, frames)[m].numpy(), poses)
    direction = x.tangent()
    direction[m].q.fill_(1.0)
    for name in ("strain", "forward_kinematics"):
        value, linear = run.query(name, wrt=("state",)).linearize(p, x, frames)
        with linear:
            delta = linear.jvp(state=direction)
            grad = linear.vjp({k: wp.ones_like(y) for k, y in value.items()}).state
            np.testing.assert_allclose(delta[m].numpy().sum(), grad[m].q.numpy().sum())
            if name == "strain":
                np.testing.assert_allclose(value[m].numpy(), reference)
                np.testing.assert_allclose(delta[m].numpy()[:, 2], 2.0)


def test_program_reuse(device: str) -> None:
    """Reuse instructions across a mass edit and evaluate fresh partials.

    Args:
        device: CPU or CUDA.
    """
    first, second = (
        presets.pendulum(lengths=(0.4,), masses=(mass,)).build() for mass in (1.0, 2.0)
    )
    run = first.prepare(backend="warp", device=device, dtype="float64")
    p, x, u = run.parameters(), run.allocate_state(), run.control()
    with patch.object(products, "_compile", wraps=products._compile) as compile_program:
        for mass in (1.0, 2.0):
            x.v.fill_(1.0)
            value, linear = run.query("kinetic_energy", wrt=("state",)).linearize(p, x)
            with linear:
                grad = linear.vjp(wp.ones_like(value)).state
                np.testing.assert_allclose(grad.v.numpy(), mass * 0.4**2 / 3)
            if mass == 1.0:
                plan = run.plan_update({0: second})
                run, p, x, u = plan.apply(p, x, u)
        assert compile_program.call_count == 1
        assert plan.explain()["program_hits"] == 1
        assert plan.explain()["program_builds"] == 0
        run.query("gravitational_energy", wrt=("state",)).linearize(p, x)[1].close()
        assert plan.explain()["program_builds"] == 1


@pytest.mark.parametrize("consecutive", [False, True])
def test_graph_entry_state(consecutive: bool) -> None:
    """Require the original graph entry when transferring an odd sequence.

    Args:
        consecutive: Use automatic continuation or a single manual buffer swap.
    """
    if not wp.is_cuda_available():
        pytest.skip("Requires CUDA")
    m = rotor()
    run = m.prepare(backend="warp", device="cuda:0", dtype="float64")
    p, x, u, status = (
        run.parameters(),
        run.allocate_state(),
        run.control(),
        run.status(),
    )
    solver = run.integrator(smx.SemiImplicitEuler(), dt=0.001)
    if consecutive:
        graph = solver.capture(p, x, u, steps=3, status=status)
    else:
        op = solver.query("step").bind(p, x, u, out=run.allocate_state(), status=status)
        op.warmup()
        graph = op.capture()
    x.time.fill_(9.0)
    accepted = graph.launch()
    plan = run.plan_update({0: replace(m.spec, gravity=(0.0, 0.0, -1.0)).build()})
    _, _, updated, _ = plan.apply(p, accepted, u)
    if consecutive:
        assert plan.rebind(graph).launch() is updated
        np.testing.assert_allclose(updated.time.numpy(), 0.003)
    else:
        with pytest.raises(ValueError, match="entry state"):
            plan.rebind(graph)
        np.testing.assert_allclose(updated.time.numpy(), 0.0)


def test_packed_workspace(device: str) -> None:
    """Refresh in-place inputs and retain packed scratch across a compatible edit.

    Args:
        device: CPU or CUDA.
    """
    a, b, c = (
        presets.pendulum(lengths=(0.4,), masses=(mass,)).build()
        for mass in (1.0, 2.0, 3.0)
    )
    run = smx.ModelRuntime.from_models(
        [a, b, a], backend="warp", device=device, dtype="float64"
    )
    p, x, u = run.parameters(), run.allocate_state(), run.control()
    before = run.inertia_matrix(p, x)[a].numpy().copy()
    p[b][b.spec.root].mass.fill_(4.0)
    with patch(
        "soromox.execution.warp.groups.describe_fields", side_effect=AssertionError
    ):
        np.testing.assert_allclose(
            run.inertia_matrix(p, x)[b].numpy(), 2 * before[:1] + (4 - 2) * 0.2**2
        )
    plan = run.plan_update({1: c})
    run, p, x, u = plan.apply(p, x, u)
    assert plan.explain()["reused_workspaces"] == 1
    np.testing.assert_allclose(run.inertia_matrix(p, x)[c].numpy(), 3 * before[:1])
