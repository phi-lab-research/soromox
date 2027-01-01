"""Verify Warp query command reuse, tape recording and graph ownership."""

import gc
from dataclasses import replace
from unittest.mock import patch
from weakref import ref

import numpy as np
import pytest
import warp as wp

from soromox import ModelRuntime
from soromox import model as sm
from soromox.execution.mechanics import TERM_NAMES
from soromox.execution.warp import api
from soromox.execution.warp.mechanics.workspace import observe_solve
from soromox.execution.warp.scheduling import commands
from tests.cases.mechanisms import bending_rod, compliant_arm, filtered_flexor


@pytest.mark.parametrize(
    "name", [*TERM_NAMES, "dynamics_terms", "inverse_dynamics", "forward_dynamics"]
)
def test_reuse_query_commands(name: str) -> None:
    """Reuse stable buffers, but record every launch for a tape or outer step.

    Args:
        name: Mechanical query with explicit output and status buffers.
    """
    run = compliant_arm().build().prepare(backend="warp", device="cpu")
    params = run.parameters()
    state = run.state(params)
    query = run.query(name)
    args = (params, state, state.v) if name == "inverse_dynamics" else (params, state)
    options = {
        "out": api.allocate_output(run, name),
        "status": run.status(),
        "errors": "return",
    }
    with wp.Tape() as cold:
        query(*args, **options)
    query(*args, **options)
    with patch.object(wp, "launch", wraps=wp.launch) as launches:
        query(*args, **options)
        launches.assert_not_called()
    with wp.Tape() as warm:
        query(*args, **options)
    assert cold.launches
    assert [entry[0] for entry in warm.launches] == [
        entry[0] for entry in cold.launches
    ]
    with commands.prepare(commands.FieldTables()) as sequence:
        query(*args, **options)
    assert sequence


@pytest.mark.parametrize(
    "name, field",
    [("inverse_dynamics", "acceleration"), ("forward_dynamics", "external_force")],
)
def test_replace_query_operands(name: str, field: str) -> None:
    """Bind loads in model order and notice storage changes in one group.

    Args:
        name: Query taking an additional generalized vector.
        field: Public argument selecting that vector.
    """
    arm = compliant_arm().build()
    rod = (
        filtered_flexor()
        .with_actuators()
        .build(spatial_discretization=sm.GVS.legendre(order=0))
    )
    run = ModelRuntime.from_models([arm, rod, arm], backend="warp", device="cpu")
    params = run.parameters()
    state = run.state(params)
    query = run.query(name)
    out = api.allocate_output(run, name)
    status = run.status()
    values = {model: wp.zeros_like(state[model].v) for model in (rod, arm)}
    query(params, state, **{field: values}, out=out, status=status)
    initial = out[arm].numpy().copy()
    with patch.object(wp, "launch", wraps=wp.launch) as launches:
        query(
            params,
            state,
            **{field: dict(reversed(values.items()))},
            out=out,
            status=status,
        )
        launches.assert_not_called()
    values[arm] = wp.ones_like(values[arm])
    for load in (0.1, 0.2):
        values[arm].fill_(load)
        query(params, state, **{field: values}, out=out, status=status)
        expected = query(params, state, **{field: values})
        for model in (arm, rod):
            np.testing.assert_array_equal(out[model].numpy(), expected[model].numpy())
        assert not np.array_equal(out[arm].numpy(), initial)


def test_forward_dynamics_observer() -> None:
    """A cached solve must still notify an enclosing inertia response."""
    run = compliant_arm().build().prepare(backend="warp", device="cpu")
    params = run.parameters()
    state = run.state(params)
    out = api.allocate_output(run, "forward_dynamics")
    status = run.status()
    run.forward_dynamics(params, state, out=out, status=status)
    observed = []
    token = observe_solve.set(observed.append)
    try:
        run.forward_dynamics(params, state, out=out, status=status)
    finally:
        observe_solve.reset(token)
    assert len(observed) == 1


@pytest.mark.parametrize("threads", [1, 2])
def test_captured_parameter_views(device: str, threads: int) -> None:
    """Alternate captured and eager queries without redirecting old graphs.

    Args:
        device: CPU or CUDA device.
        threads: CPU worker count. CUDA uses the active stream.
    """
    if device != "cpu" and threads != 1:
        pytest.skip("CPU worker partitioning only")
    model = compliant_arm().build()
    run = model.prepare(
        backend="warp",
        device=device,
        num_worlds=3,
        num_threads=threads if device == "cpu" else None,
    )
    link = model.spec.links[-1]
    params = run.parameters()
    state = run.state(params)
    out = api.allocate_output(run, "dynamics_terms")
    status = run.status()
    designs = [
        params.at[link].set(mass=wp.full(3, mass, device=device, dtype=wp.float32))
        for mass in (0.25, 0.5, 0.75)
    ]
    graphs = []
    for design in designs[:2]:
        run.dynamics_terms(design, state, out=out, status=status)
        with wp.ScopedCapture(
            device=device, apic=device == "cpu", force_module_load=False
        ) as capture:
            run.dynamics_terms(design, state, out=out, status=status, errors="return")
        graphs.append(capture.graph)
    designs[0][link].mass.fill_(0.35)
    for index in (0, 1, 0):
        expected = (
            run.dynamics_terms(designs[index], state).gravity_force.numpy().copy()
        )
        run.dynamics_terms(designs[2], state, out=out, status=status)
        assert not np.array_equal(expected, out.gravity_force.numpy())
        wp.capture_launch(graphs[index])
        status.raise_if_failed()
        np.testing.assert_array_equal(out.gravity_force.numpy(), expected)


def test_rebind_query_destinations() -> None:
    """Refresh bound state, scratch, diagnostics and result buffers independently."""
    rod = (
        filtered_flexor()
        .with_actuators()
        .build(spatial_discretization=sm.GVS.legendre(order=0))
    )
    run = rod.prepare(backend="warp", device="cpu", num_worlds=2)
    link = rod.spec.root
    params = run.parameters().at[link].set(density=wp.full(2, 1050.0, device="cpu"))
    state = run.state(params)
    out = api.allocate_output(run, "forward_dynamics")
    workspace = api.allocate_workspace(run, "forward_dynamics")
    status = run.status()
    query = run.query("forward_dynamics")
    query(params, state, workspace=workspace, out=out, status=status)
    original = out.numpy().copy()
    moved = run.state(params)
    moved.q.fill_(0.01)
    query(params, moved, workspace=workspace, out=out, status=status)
    assert not np.array_equal(original, out.numpy())
    np.testing.assert_array_equal(out.numpy(), query(params, moved).numpy())
    other = api.allocate_workspace(run, "forward_dynamics")
    with patch.object(wp, "launch", wraps=wp.launch) as launches:
        query(params, moved, workspace=other, out=out, status=status)
        assert launches.called
    newer = run.status()
    params[link].density.assign(np.array([1050.0, 0.0], dtype=np.float32))
    query(params, moved, workspace=other, out=out, status=newer, errors="return")
    np.testing.assert_array_equal(newer.code.numpy(), [0, 2])
    status.raise_if_failed()
    assert np.isnan(out.numpy()[1]).all()
    params[link].density.fill_(1050.0)
    fresh = wp.empty_like(out)
    query(params, moved, workspace=other, out=fresh, status=newer, errors="return")
    np.testing.assert_array_equal(fresh.numpy(), query(params, moved).numpy())
    np.testing.assert_array_equal(newer.code.numpy(), [0, 2])
    assert np.isnan(out.numpy()[1]).all()


def test_capture_releases_replaced_inputs(device: str) -> None:
    """Retain indirect field pointers only while a live graph can read them.

    Args:
        device: CPU or CUDA device owning the graph.
    """
    model = compliant_arm().build()
    run = model.prepare(backend="warp", device=device)
    params = run.parameters()
    design = params.at[model.spec.links[-1]].set(
        mass=wp.full(1, 0.3, dtype=wp.float32, device=device)
    )
    original = ref(design)
    state = run.state(params)
    out = api.allocate_output(run, "gravity_force")
    status = run.status()
    run.gravity_force(design, state, out=out, status=status)
    expected = out.numpy().copy()
    with wp.ScopedCapture(
        device=device, apic=device == "cpu", force_module_load=False
    ) as capture:
        run.gravity_force(design, state, out=out, status=status, errors="return")
    run.gravity_force(params, state, out=out, status=status)
    del design
    gc.collect()
    assert original() is not None
    wp.capture_launch(capture.graph)
    status.raise_if_failed()
    np.testing.assert_array_equal(out.numpy(), expected)
    del capture
    gc.collect()
    assert original() is None


def test_bound_mixed_terms(device: str) -> None:
    """Check unequal groups, in-place changes and replacement of a single output.

    Args:
        device: Warp device for command and graph replay.
    """
    arm = compliant_arm().build()
    rod = (
        filtered_flexor()
        .with_actuators()
        .build(spatial_discretization=sm.GVS.legendre(order=1))
    )
    runtime = ModelRuntime.from_models(
        [arm, rod, arm, arm], backend="warp", device=device
    )
    params = runtime.parameters()
    state = runtime.state(params)
    query = runtime.query("dynamics_terms")
    out = api.allocate_output(runtime, "dynamics_terms")
    status = runtime.status()
    binding = query.bind(params, state, out=out, status=status)
    binding.warmup()
    replay = binding.capture() if device != "cpu" else binding
    state[rod].q.fill_(0.04)
    expected = query(params, state)
    status.code.fill_(1)
    assert replay.launch() is out
    np.testing.assert_array_equal(status.code.numpy(), [1] * 4)
    for model in (arm, rod):
        for name in TERM_NAMES:
            np.testing.assert_array_equal(
                getattr(out[model], name).numpy(),
                getattr(expected[model], name).numpy(),
            )
    out[arm] = expected[arm]
    with pytest.raises(RuntimeError, match="storage changed"):
        replay.launch()


def test_bound_diagnostic_storage() -> None:
    """Protect first failure diagnostics from aliased and mistyped destinations."""
    run = bending_rod(rolling=False).prepare(
        backend="warp", device="cpu", dtype="float64", num_worlds=3
    )
    params = run.parameters()
    state = run.state(params)
    query = run.query("dynamics_terms")
    out, status = query(params, state, errors="return")
    status.code.fill_(1)
    status.time.fill_(31.0)
    alias = replace(out, gravity_force=status.time.reshape((3, 1)))
    with pytest.raises(ValueError, match="independent"):
        query.bind(params, state, out=alias, status=status)
    with pytest.raises(ValueError, match="independent"):
        query.bind(params, state, out=out, status=replace(status, field=status.step))
    for invalid in (
        replace(status, step=status.time),
        replace(status, time=status.time[:2]),
    ):
        with pytest.raises(ValueError, match="status"):
            query.bind(params, state, out=out, status=invalid)
    query.bind(params, state, out=out, status=status).launch()
    np.testing.assert_array_equal(status.time.numpy(), 31.0)


def test_external_capture_owns_binding(device: str) -> None:
    """Keep indirect pointers valid through replay of an externally captured query.

    Args:
        device: CPU or CUDA device recording the query.
    """
    first = bending_rod(rolling=False)
    second = compliant_arm().build()
    run = ModelRuntime.from_models(
        [first, second, first], backend="warp", device=device
    )
    params = run.parameters()
    state = run.state(params)
    out = api.allocate_output(run, "dynamics_terms")
    status = run.status()
    binding = run.query("dynamics_terms").bind(params, state, out=out, status=status)
    binding.warmup()
    expected = out[first].inertia_matrix.numpy().copy()
    owner = ref(binding)
    with wp.ScopedCapture(
        device=device, apic=device == "cpu", force_module_load=False
    ) as capture:
        binding.launch()
    del binding
    gc.collect()
    assert owner() is not None
    out[first].inertia_matrix.zero_()
    wp.capture_launch(capture.graph)
    status.raise_if_failed()
    np.testing.assert_array_equal(out[first].inertia_matrix.numpy(), expected)
    del capture
    gc.collect()
    assert owner() is None
