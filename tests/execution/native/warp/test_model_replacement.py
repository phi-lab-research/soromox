"""Change model assignments on Warp."""

from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

import soromox as smx
from soromox import model as sm
from soromox.execution import ModelReplacementResult, ModelReplacementStats
from soromox.execution.warp import layouts, model_replacement
from soromox.execution.warp.api import CudaGraph, warmup_kernels
from soromox.execution.warp.derivatives import instructions
from soromox.execution.warp.mechanics import workspace
from soromox.model import presets
from tests.cases.mechanisms import filtered_flexor, hinged_rod, uniform_rod
from tests.execution.integration_cases import coupled_joints, rotor


def test_replace_models(device: str) -> None:
    """Change the model in world 3 and check retained memory, capacity and reset.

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
    replacement = run.replace_models({3: rod}, p, x, u)
    assert isinstance(replacement, ModelReplacementResult)
    assert isinstance(replacement.stats, ModelReplacementStats)
    assert replacement.stats.changed_worlds == (3,)
    assert 0 < replacement.stats.allocated_bytes <= replacement.stats.storage_bytes
    with pytest.raises(FrozenInstanceError):
        replacement.stats.reused_fields = 0
    next_run, params = replacement.runtime, replacement.params
    state, controls = replacement.state, replacement.control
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
    updated = next_run.integrator(smx.RK4(), dt=1e-4)
    result = updated.step(params, state, controls)
    np.testing.assert_allclose(result[rod].v.numpy(), ref.v.numpy())
    history = updated.rollout(params, state, controls, duration=1e-4, save_dt=1e-4)
    for model in next_run.groups:
        np.testing.assert_allclose(
            history.state[model].v.numpy()[:, 1], result[model].v.numpy()
        )
    np.testing.assert_allclose(history.times[b].numpy(), [[2.0, 2.0001]])
    np.testing.assert_allclose(history.times[rod].numpy(), [[0.0, 0.0001]])
    with pytest.raises(RuntimeError, match="retired"):
        solver.resume(checkpoint, p, u, duration=1e-4)
    with pytest.raises(RuntimeError, match="retired"):
        run.replace_models({3: rod}, p, x, u)
    back = next_run.replace_models({3: b}, params, state, controls)
    final, params = back.runtime, back.params
    state, controls = back.state, back.control
    assert state[b].q.ptr == old_b
    assert back.stats.capacity_overflows > 0
    np.testing.assert_equal(state[b].q.numpy(), [[0.25], [0.0]])
    np.testing.assert_equal(params[b][b.spec.root].mass.numpy(), [2.0, 1.0])
    np.testing.assert_equal(controls[b].u.numpy(), [[0.5], [0.0]])
    assert final.models == (a, b, a, b, a)


def test_replace_models_in_multiple_worlds(device: str) -> None:
    """Move two worlds across groups and reset only the selected rows.

    Args:
        device: CPU or CUDA.
    """
    a, b = rotor(), rotor()
    run = smx.ModelRuntime.from_models([a, b, a, b], backend="warp", device=device)
    params, state, control = run.parameters(), run.allocate_state(), run.control()
    state[a].q.fill_(0.25)
    state[b].q.fill_(0.75)
    result = run.replace_models({3: a, 0: b}, params, state, control)
    assert result.runtime.models == (b, b, a, a)
    assert result.stats.changed_worlds == (0, 3)
    assert result.state[a].world_ids == (2, 3)
    assert result.state[b].world_ids == (0, 1)
    np.testing.assert_equal(result.state[a].q.numpy(), [[0.25], [0.0]])
    np.testing.assert_equal(result.state[b].q.numpy(), [[0.0], [0.75]])


def test_model_replacement_guards(device: str) -> None:
    """Reject live recordings and leave the old runtime valid after a failure.

    Args:
        device: CPU or CUDA.
    """
    model = rotor()
    run = model.prepare(backend="warp", device=device)
    p, x, u = run.parameters(), run.allocate_state(), run.control()
    with pytest.raises(ValueError):
        run.replace_models({-1: model}, p, x, u)
    replacements = {0: rotor()}
    query = run.query("inertia_matrix", wrt=("state",))
    with query.linearize(p, x)[1], pytest.raises(RuntimeError, match="recordings"):
        run.replace_models(replacements, p, x, u)
    with wp.Tape(), pytest.raises(RuntimeError, match="recordings"):
        run.replace_models(replacements, p, x, u)
    x.q.fill_(0.2)
    with (
        patch.object(model_replacement.defaults, "control", side_effect=MemoryError),
        pytest.raises(MemoryError),
    ):
        run.replace_models(replacements, p, x, u)
    q, v = x.q, x.v
    original_copy = wp.copy
    injected = False

    def fail_after_write(dest: wp.array, source: wp.array) -> None:
        """Fail once after overwriting the accepted configuration.

        Args:
            dest: Reused field or backup destination.
            source: Staged field or original value.
        """
        nonlocal injected
        original_copy(dest, source)
        if dest.ptr == x.q.ptr and not injected:
            injected = True
            raise RuntimeError("injected write failure")

    with (
        patch.object(model_replacement.wp, "copy", side_effect=fail_after_write),
        pytest.raises(RuntimeError, match="injected"),
    ):
        run.replace_models(replacements, p, x, u)
    np.testing.assert_allclose(x.q.numpy(), 0.2)
    np.testing.assert_allclose(run.inertia_matrix(p, x).numpy(), 1.0)
    run.replace_models(replacements, p, x, u)
    with pytest.raises(RuntimeError, match="retired"):
        query.linearize(p, x)
    for operation in (
        run.configuration_derivative,
        run.retract_configuration,
        run.configuration_difference,
    ):
        with pytest.raises(RuntimeError, match="retired"):
            operation(q, v)
    with pytest.raises(RuntimeError, match="retired"):
        run.status()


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
    result = run.replace_models({1: rotor()}, p, x, u)
    new, p, x = result.runtime, result.params, result.state
    np.testing.assert_allclose(
        new.inertia_matrix(p, x)[model].numpy(), expected[[0, 2]]
    )


@pytest.mark.parametrize("removed", [(1, 2), (0, 2), (0, 1, 2)])
def test_restore_mounts(device: str, removed: tuple[int, ...]) -> None:
    """Recover original coordinates after removal and noncontiguous reinsertion.

    Args:
        device: CPU or CUDA.
        removed: Global IDs temporarily assigned to a rigid rotor.
    """
    spec = filtered_flexor()
    mass = sm.InertiaSpec(
        "sensor", frame=spec.root.frame(fraction=(0.25, 0.5, 0.75)), mass=0.01
    )
    model = spec.with_inertias(mass).build(
        spatial_discretization=sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    )
    run = model.prepare(backend="warp", device=device, num_worlds=3, dtype="float64")
    p, x, u = run.parameters(), run.allocate_state(), run.control()
    expected = run.inertia_matrix(p, x).numpy().copy()
    result = run.replace_models(dict.fromkeys(removed, rotor()), p, x, u)
    operands = (result.params, result.state, result.control)
    retained = result.runtime._capacity
    assert result.stats.storage_bytes == sum(
        retained.get(key, leaf).capacity
        for obj in operands
        for key, leaf in obj._leaves.items()
    )
    if len(removed) < 3:
        assert result.stats.storage_bytes > sum(
            leaf.capacity for obj in operands for leaf in obj._leaves.values()
        )
    for world in reversed(removed):
        result = result.runtime.replace_models(
            {world: model}, result.params, result.state, result.control
        )
        ids = result.state[model].world_ids
        value = result.runtime.inertia_matrix(result.params, result.state)
        np.testing.assert_allclose(
            value[model].numpy() if isinstance(value, dict) else value.numpy(),
            expected[list(ids)],
        )


def test_signature_lifetime() -> None:
    """A live model keeps its key when many other designs are inspected."""
    models = [rotor() for _ in range(256)]
    keys = [layouts.layout_signature(model) for model in models]
    with patch.object(layouts, "parameter_values", side_effect=AssertionError):
        for model, key in zip(models, keys, strict=True):
            assert layouts.layout_signature(model) is key


def test_independent_workspace_reuse(device: str) -> None:
    """Keep packed scratch even if another layout changes.

    Args:
        device: CPU or CUDA.
    """
    first, second = rotor(), rotor()
    other = presets.pendulum(lengths=(0.4, 0.2), masses=(1.0, 2.0)).build()
    run = smx.ModelRuntime.from_models(
        [first, other, second], backend="warp", device=device
    )
    p, x, u = run.parameters(), run.allocate_state(), run.control()
    solver = run.integrator(smx.SemiImplicitEuler(), dt=0.001)
    warmup_kernels(solver)
    before = run.inertia_matrix(p, x)[first].numpy().copy()
    rod = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    result = run.replace_models({1: rod}, p, x, u)
    assert result.stats.reused_workspaces == 2
    after = result.runtime.inertia_matrix(result.params, result.state)
    np.testing.assert_allclose(after[first].numpy(), before)
    assert result.state[first].time.numpy().item() == 0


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
    assert isinstance(graph, CudaGraph)
    result = run.replace_models({0: b}, p, x, u)
    new, p, x, u = result.runtime, result.params, result.state, result.control
    with pytest.raises(RuntimeError, match="retired"):
        graph.launch()
    with wp.ScopedStream(wp.Stream(run.device)):
        assert not result.can_rebind_graph(graph)
        with pytest.raises(RuntimeError, match="stream"):
            result.rebind_graph(graph)
    with patch.dict(x._leaves, {key: wp.clone(arr) for key, arr in x._leaves.items()}):
        assert not result.can_rebind_graph(graph)
        with pytest.raises(RuntimeError, match="storage"):
            result.rebind_graph(graph)
    # Identical addresses with the retired field owners must still fail.
    with patch.object(x, "_leaves", graph.operations[0].inputs[1]._leaves):
        assert not result.can_rebind_graph(graph)
    assert result.can_rebind_graph(graph)
    rebound = result.rebind_graph(graph)
    assert rebound.graph is graph.graph
    u.motor.fill_(1.0)
    rebound.launch()
    status.raise_if_failed()
    np.testing.assert_allclose(x.time.numpy(), 2e-4)
    assert x.v.numpy().item() > 0
    rod = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(order=1, strain_components=("kappa_z",))
    )
    change = new.replace_models({0: rod}, p, x, u)
    assert not result.can_rebind_graph(graph)
    assert not change.can_rebind_graph(rebound)
    with pytest.raises(ValueError, match="new graph"):
        change.rebind_graph(rebound)
    with pytest.raises(RuntimeError, match="retired"):
        rebound.launch()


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
    result = run.replace_models({0: second}, p, x, run.control())
    new, p, x = result.runtime, result.params, result.state
    assert result.stats.reused_workspaces == 1
    np.testing.assert_allclose(new.inertia_matrix(p, x).numpy(), 2 * before)


def test_distinct_masses(device: str) -> None:
    """Share derivative instructions while preserving each model's inertia and gradient.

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
    with patch.object(
        instructions, "record", wraps=instructions.record
    ) as build_instructions:
        value, linear = op.linearize(p, x)
        with linear:
            grad = linear.vjp({m: wp.ones_like(y) for m, y in value.items()}).state
            for m, mass in ((a, 1.0), (b, 2.0)):
                inertia = mass * 0.4**2 / 3
                np.testing.assert_allclose(value[m].numpy(), inertia / 2)
                np.testing.assert_allclose(grad[m].v.numpy(), inertia)
        assert build_instructions.call_count == 1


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
    result = run.replace_models({1: other}, p, x, u)
    run, p, x = result.runtime, result.params, result.state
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


def test_derivative_instruction_reuse(device: str) -> None:
    """Reuse instructions across a mass edit and evaluate fresh partials.

    Args:
        device: CPU or CUDA.
    """
    first, second = (
        presets.pendulum(lengths=(0.4,), masses=(mass,)).build() for mass in (1.0, 2.0)
    )
    run = first.prepare(backend="warp", device=device, dtype="float64")
    p, x, u = run.parameters(), run.allocate_state(), run.control()
    with patch.object(
        instructions, "_build_instructions", wraps=instructions._build_instructions
    ) as build_instructions:
        for mass in (1.0, 2.0):
            x.v.fill_(1.0)
            value, linear = run.query("kinetic_energy", wrt=("state",)).linearize(p, x)
            with linear:
                grad = linear.vjp(wp.ones_like(value)).state
                np.testing.assert_allclose(grad.v.numpy(), mass * 0.4**2 / 3)
            if mass == 1.0:
                result = run.replace_models({0: second}, p, x, u)
                run, p, x = result.runtime, result.params, result.state
        assert build_instructions.call_count == 1
        assert run._derivative_cache.hits == 1
        assert run._derivative_cache.misses == 0
        run.query("gravitational_energy", wrt=("state",)).linearize(p, x)[1].close()
        assert run._derivative_cache.misses == 1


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
    replacement = replace(m.spec, gravity=(0.0, 0.0, -1.0)).build()
    result = run.replace_models({0: replacement}, p, accepted, u)
    updated = result.state
    assert result.can_rebind_graph(graph) == consecutive
    if consecutive:
        rebound = result.rebind_graph(graph)
        assert rebound.operations[0] is rebound.operations[2]
        assert rebound.launch() is updated
        np.testing.assert_allclose(updated.time.numpy(), 0.003)
    else:
        with pytest.raises(ValueError, match="entry state"):
            result.rebind_graph(graph)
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
    result = run.replace_models({1: c}, p, x, u)
    run, p, x = result.runtime, result.params, result.state
    assert result.stats.reused_workspaces == 1
    np.testing.assert_allclose(run.inertia_matrix(p, x)[c].numpy(), 3 * before[:1])


def test_rebind_packed_graph() -> None:
    """Retain inputs through warmup and compare a rebound graph to eager steps."""
    if not wp.is_cuda_available():
        pytest.skip("Requires CUDA")
    a, b, c = (
        presets.pendulum(lengths=(0.4,), masses=(m,)).build() for m in (1.0, 2.0, 3.0)
    )
    other = rotor()
    run = smx.ModelRuntime.from_models(
        [a, b, a, other], backend="warp", device="cuda:0", dtype="float64"
    )
    p, x, u = run.parameters(), run.allocate_state(), run.control()
    status = run.status()
    x[a].v.fill_(1.0)
    x[other].time.fill_(2.0)
    solver = run.integrator(smx.SemiImplicitEuler(), dt=0.001)
    initial = {key: leaf.numpy().copy() for key, leaf in x._leaves.items()}
    graph = solver.capture(p, x, u, steps=5, status=status)
    for key, leaf in x._leaves.items():
        np.testing.assert_array_equal(leaf.numpy(), initial[key])
    result = run.replace_models({1: c}, p, x, u)
    assert result.can_rebind_graph(graph)
    updated = result.rebind_graph(graph)
    assert len(set(updated.operations)) == 2
    solver = result.runtime.integrator(smx.SemiImplicitEuler(), dt=0.001)
    expected = result.state
    result.params[c].gravity.fill_(1.5)
    for _ in range(5):
        expected = solver.step(result.params, expected, result.control)
    updated.launch()
    status.raise_if_failed()
    for key, leaf in result.state._leaves.items():
        np.testing.assert_allclose(leaf.numpy(), expected._leaves[key].numpy())


def test_replace_coupled_joints(device: str) -> None:
    """Rebind a grouped implicit step after changing one world's joint layout.

    Args:
        device: CPU or CUDA device.
    """
    first, second = coupled_joints(), coupled_joints()
    run = smx.ModelRuntime.from_models(
        [first, second, first],
        backend="warp",
        device=device,
        dtype="float64",
        forward_dynamics_solver="recursive",
    )
    p, x, u = run.parameters(), run.allocate_state(), run.control()
    method = smx.LinearlyImplicitEuler()
    stepper = run.integrator(method, dt=0.001)
    expected = stepper.step(p, x, u)
    with patch.object(workspace, "_allocate_workspace", side_effect=AssertionError):
        repeated = stepper.step(p, x, u)
    np.testing.assert_allclose(repeated[second].v.numpy(), expected[second].v.numpy())
    velocities = {m: expected[m].v.numpy()[:1].copy() for m in (first, second)}
    changed = run.replace_models({2: rotor()}, p, x, u)
    updated = changed.runtime.integrator(method, dt=0.001)
    history = updated.rollout(
        changed.params, changed.state, changed.control, duration=0.001
    )
    for model in (first, second):
        np.testing.assert_allclose(
            history.continuation.state[model].v.numpy(), velocities[model]
        )


@pytest.mark.parametrize("shared", [False, True])
def test_partitioned_closure_frames(device: str, shared: bool) -> None:
    """Keep physical attachment rows through uneven splits and model changes.

    Args:
        device: CPU or CUDA device.
        shared: Use the same attachment in every world.
    """
    rod = uniform_rod("rod", 0.2)
    spec = sm.ModelSpec(rod, root_joint=sm.JointSpec.free())
    fractions = 0.5 if shared else (0.4, 0.5, 0.6, 0.55, 0.45)
    anchor = sm.world_frame.offset(sm.Transform(xyz=(0.1, 0, 0)))
    model = spec.constrain(
        "pin", anchor, rod.frame(fraction=fractions), kind="point"
    ).build(
        spatial_discretization=sm.GVS.legendre(
            order=1, strain_components=("kappa_y", "kappa_z")
        )
    )
    cpu = wp.get_device(device).is_cpu
    run = model.prepare(
        backend="warp",
        device=device,
        dtype="float64",
        num_worlds=5,
        num_threads=2 if cpu else None,
    )
    params = run.parameters()
    state = run.state(params)
    dt = 0.0001
    method = smx.LinearlyImplicitEuler()
    solver = run.integrator(method, dt=dt)
    expected = solver.step(params, state)
    actual = solver.rollout(params, state, duration=dt).continuation.state
    np.testing.assert_allclose(actual.q.numpy(), expected.q.numpy(), atol=1e-11)
    np.testing.assert_allclose(actual.v.numpy(), expected.v.numpy(), atol=1e-11)
    rows = [0, 2, 3, 4]
    expected_q, expected_v = expected.q.numpy()[rows], expected.v.numpy()[rows]
    other = rotor()
    change = run.replace_models({1: other}, params, state, run.control())
    new = change.runtime
    result = new.integrator(method, dt=dt).rollout(
        change.params, change.state, duration=dt
    )
    final = result.continuation.state[model]
    np.testing.assert_allclose(final.q.numpy(), expected_q, atol=1e-11)
    np.testing.assert_allclose(final.v.numpy(), expected_v, atol=1e-11)
    # A caller-specified local query grid already uses the surviving row order.
    targets = {
        model: rod.frame(fraction=(0.1, 0.2, 0.3, 0.4)),
        other: other.spec.root.tip,
    }
    poses = new.forward_kinematics(change.params, change.state, targets)[model]
    np.testing.assert_allclose(
        poses.numpy()[:, 0, 3], [0.02, 0.04, 0.06, 0.08], atol=1e-11
    )
