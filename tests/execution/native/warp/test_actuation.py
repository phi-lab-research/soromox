"""Actuator projection in Warp."""

from unittest.mock import patch

import numpy as np
import warp as wp

from soromox import ModelRuntime
from soromox import model as sm
from tests.cases.mechanisms import compliant_arm, filtered_flexor
from tests.execution.actuation_cases import (
    check_actuation,
    check_coordinate_transmissions,
    check_mixed_actuation,
    check_transmissions,
    mixed_actuators,
)


def test_actuation(device: str) -> None:
    """Exercise both physical references.

    Args:
        device: CPU or CUDA device.
    """
    check_actuation(
        lambda m: m.prepare(
            backend="warp", device=device, num_worlds=2, dtype="float64"
        ),
        lambda x: wp.array(x, dtype=wp.float64, device=device),
        lambda x: x.numpy(),
    )


def test_coordinate_transmissions(device: str) -> None:
    """Check joint and strain transmission coordinates.

    Args:
        device: CPU or CUDA device.
    """
    check_coordinate_transmissions(
        lambda m: m.prepare(
            backend="warp", device=device, num_worlds=2, dtype="float64"
        ),
        lambda x: wp.array(x, dtype=wp.float64, device=device),
        lambda x: x.numpy(),
    )


def test_transmissions(device: str) -> None:
    """Exercise both physical references.

    Args:
        device: CPU or CUDA device.
    """
    check_transmissions(
        lambda m: m.prepare(
            backend="warp", device=device, num_worlds=2, dtype="float64"
        ),
        lambda x: wp.array(x, dtype=wp.float64, device=device),
        lambda x: x.numpy(),
    )


def test_mixed_actuation(device: str) -> None:
    """Exercise shared geometry, distinct commands and edited buffers.

    Args:
        device: CPU or CUDA device.
    """
    runtime = mixed_actuators().prepare(
        backend="warp", device=device, num_worlds=2, dtype="float64"
    )
    check_mixed_actuation(
        runtime,
        lambda values: wp.array(values, dtype=wp.float64, device=device),
        lambda values: values.numpy(),
    )


def test_batched_projection(device: str) -> None:
    """Keep launch count independent of channels and read current input buffers.

    Args:
        device: CPU or CUDA device.
    """
    model = mixed_actuators()
    motor = model.spec.actuators[0]
    runtime = model.prepare(backend="warp", device=device, num_worlds=2)
    params = runtime.parameters()
    state = runtime.state(params)
    control = runtime.control(motor=wp.array([[0.5]], dtype=wp.float32, device=device))
    query = runtime.query("actuation_force")
    np.testing.assert_allclose(query(params, state, control).numpy()[:, 0], -1.0)
    params[motor].assign(gear=wp.array([4.0], dtype=wp.float32, device=device))
    control[motor].assign(u=wp.array([[-0.5]], dtype=wp.float32, device=device))
    with patch.object(wp, "launch", wraps=wp.launch) as launches:
        force, status = query(params, state, control, errors="return")
    status.raise_if_failed()
    # One channel grid, one world reduction and one diagnostic update.
    assert launches.call_count == 3
    assert launches.call_args_list[0].kwargs["dim"] == (2, model.num_efforts)
    np.testing.assert_allclose(force.numpy()[:, 0], -2.0)
    updated = params.at[motor].set(
        gear=wp.array([1.0, 2.0], dtype=wp.float32, device=device)
    )
    commands = control.at[motor].set(
        u=wp.array([[0.25], [0.75]], dtype=wp.float32, device=device)
    )
    np.testing.assert_allclose(
        query(updated, state, commands).numpy()[:, 0], [0.25, 1.5]
    )
    np.testing.assert_allclose(query(params, state, control).numpy()[:, 0], -2.0)


def test_heterogeneous_actuation(device: str) -> None:
    """Keep diagnostics in global order and effort columns local to each model.

    Args:
        device: CPU or CUDA device.
    """
    mixed = mixed_actuators()
    rigid = filtered_flexor().build(spatial_discretization=sm.GVS.rigid())
    runtime = ModelRuntime.from_models(
        [mixed, rigid, mixed], backend="warp", device=device
    )
    motor = mixed.spec.actuators[0]
    params = (
        runtime.parameters()
        .at[mixed][motor]
        .set(gear=wp.array([-2.0, 0.0], dtype=wp.float32, device=device))
    )
    state = runtime.state(params)
    coordinates, status = runtime.transmission_coordinates(
        params, state, errors="return"
    )
    np.testing.assert_array_equal(status.code.numpy(), [0, 0, 1])
    np.testing.assert_allclose(coordinates[rigid].numpy(), [[-0.2]])
    assert coordinates[mixed].shape == (2, 4)
    assert np.isnan(coordinates[mixed].numpy()[1]).all()


def test_mixed_chords(device: str) -> None:
    """Compare chamber loads and chord products across model groups.

    Args:
        device: CPU or CUDA device.
    """
    tree = compliant_arm()
    span = sm.Span(
        sm.world_frame.offset(sm.Transform(xyz=(0.9, 0.0, 0.3))), tree.links[1].tip
    )
    drive = sm.ActuatorSpec(
        "pressure", transmission=sm.Chamber(span, area=2.0e-5), model=sm.DirectEffort()
    )
    model = tree.with_actuators(drive).build()
    other = mixed_actuators()
    run = ModelRuntime.from_models(
        [model, other, model], backend="warp", device=device, dtype="float64"
    )
    params = (
        run.parameters()
        .at[model][drive]
        .set(area=run.import_arrays(np.array([2.0e-5, 3.0e-5])))
    )
    points = run.route_geometry(
        params,
        run.state(params),
        {
            model: span,
            other: other.spec.actuators[1].transmissions[0].route.elements[0],
        },
    )
    assert points[model].shape == (2, 2, 3)
    assert points[other].shape[0] == 1
    result = run.transmission_coordinates(params, run.state(params))
    np.testing.assert_allclose(result[model].numpy(), [[6.0e-6], [9.0e-6]])
    single = model.prepare(backend="warp", device=device, num_worlds=1, dtype="float64")
    p = single.parameters()
    x = single.state(p)
    u = single.control(pressure=single.import_arrays(np.array([[1.0e5]])))
    query = single.query("forward_dynamics", wrt=("control",))
    with query.linearize(p, x, u)[1] as linear:
        direction = linear.jvp(control=u).numpy()
    np.testing.assert_allclose(
        direction,
        (
            single.forward_dynamics(p, x, u).numpy()
            - single.forward_dynamics(p, x).numpy()
        ),
        atol=1e-10,
    )
