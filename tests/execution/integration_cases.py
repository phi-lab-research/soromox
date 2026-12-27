"""Coupled rotor and first order filter with a known solution."""

import numpy as np
import pytest

import soromox as smx
import soromox.model as sm


def rotor():
    """Build a unit inertia rotor.

    Returns:
        Mechanism satisfying q'=v, v'=z, z'=(u-z)/0.02.
    """
    body = sm.LinkSpec(
        "rotor",
        mass=1.0,
        com=(0, 0, 0),
        inertia_com=sm.diagonal_inertia(1.0, 1.0, 1.0),
        tip=(1, 0, 0),
    )
    axle = sm.JointSpec.revolute("axle", axis=(0, 0, 1))
    drive = sm.ActuatorSpec(
        "motor",
        transmission=sm.JointEffort(axle),
        model=sm.DirectEffort(),
        command_filter=sm.FirstOrderFilter(time_constant=0.02),
    )
    return sm.ModelSpec(body, root_joint=axle, actuators=[drive]).build()


def check_steps(run, array, host):
    """Compare the fixed schemes with the analytic response at one time constant.

    Args:
        run: Prepared rotor with two worlds.
        array: Native constructor.
        host: Device to NumPy conversion.
    """
    params = run.parameters()
    x = run.state(params)
    control = run.control(motor=array([[1.0], [2.0]]))
    expected = np.array(
        [0.02**2 * (0.5 - np.exp(-1)), 0.02 * np.exp(-1), 1 - np.exp(-1)]
    )
    for method in (smx.SemiImplicitEuler(), smx.RK4()):
        errors = []
        for n in (80, 160):
            solver = run.integrator(method, dt=0.02 / n)
            result = solver.rollout(params, x, control, duration=0.02, save_dt=0.001)
            assert result.times.shape == (2, 21)
            final = result.continuation.state
            values = np.hstack(
                [host(field) for field in (final.q, final.v, final.actuator_state)]
            )
            np.testing.assert_allclose(values[1], 2 * values[0], rtol=1e-10)
            errors.append(np.abs(values[0] - expected))
        assert np.all(
            errors[1]
            < errors[0] * (0.6 if isinstance(method, smx.SemiImplicitEuler) else 0.1)
        )
    first = solver.rollout(params, x, control, duration=0.01, save_at=[0.005])
    second = solver.resume(first.continuation, params, control, duration=0.01)
    np.testing.assert_allclose(
        host(second.continuation.state.q), host(final.q), atol=1e-14
    )
    np.testing.assert_allclose(host(first.times), 0.005)
    np.testing.assert_allclose(host(second.times), 0.02)
    for dt in (0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            run.integrator(smx.RK4(), dt=dt)
    with pytest.raises(ValueError):
        solver.rollout(params, x, duration=0.01, save_at=[0.00001])
    bad = run.control(motor=array([[1.0], [np.nan]]))
    out = run.allocate_state() if run.backend == "warp" else None
    next_state, status = solver.step(params, x, bad, out=out, errors="return")
    if out is not None:
        assert next_state is out
    assert host(status.code)[1] != 0
    np.testing.assert_allclose(host(next_state.time)[:, 0], [solver.dt, 0])
    for field in next_state._leaves.values():
        np.testing.assert_array_equal(host(field)[1], 0.0)
