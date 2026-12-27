"""Coupled rotor and first order filter with a known solution."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import soromox as smx
import soromox.model as sm
from soromox.execution.integration import Continuation, Rollout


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


def check_rollout(result, host, *, sample_time, end_time):
    """Check a single saved sample and the independent restart clock.

    Args:
        result: Trajectory returned by rollout or resume for two worlds.
        host: Device to NumPy conversion.
        sample_time: Expected absolute time of the saved sample.
        end_time: Expected absolute time of the accepted endpoint.
    """
    assert isinstance(result, Rollout)
    assert isinstance(result.continuation, Continuation)
    assert result.times.shape == (2, 1)
    np.testing.assert_allclose(host(result.times), sample_time)
    np.testing.assert_allclose(host(result.state.time), sample_time)
    np.testing.assert_allclose(host(result.continuation.state.time), end_time)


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
    # Velocity changes during the first step only if the filter starts charged.
    charged = run.state(params, v=array([[0.5]]), actuator_state=array([[0.25]]))
    explicit = smx.ExplicitRungeKutta(stages=(), weights=(1.0,))
    for method, position in ((explicit, 0.005), (smx.SemiImplicitEuler(), 0.005025)):
        solver = run.integrator(method, dt=0.01)
        direct = solver.step(params, charged, control)
        endpoint = solver.rollout(
            params, charged, control, duration=0.01
        ).continuation.state
        for result in (direct, endpoint):
            np.testing.assert_allclose(host(result.q), position)
            np.testing.assert_allclose(host(result.v), 0.5025)
            np.testing.assert_allclose(host(result.actuator_state), [[0.625], [1.125]])
            np.testing.assert_allclose(host(result.time), 0.01)
    np.testing.assert_allclose(host(charged.actuator_state), 0.25)
    expected = np.array(
        [0.02**2 * (0.5 - np.exp(-1)), 0.02 * np.exp(-1), 1 - np.exp(-1)]
    )
    for method in (smx.SemiImplicitEuler(), smx.RK4()):
        errors = []
        for n in (80, 160):
            solver = run.integrator(method, dt=0.02 / n)
            result = solver.rollout(params, x, control, duration=0.02, save_dt=0.001)
            assert result.times.shape == (2, 21)
            assert result.continuation.solver_state is None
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
    check_rollout(first, host, sample_time=0.005, end_time=0.01)
    check_rollout(second, host, sample_time=0.02, end_time=0.02)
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


def midpoint() -> smx.ExplicitRungeKutta:
    """Build a two stage explicit method.

    Returns:
        Method using the midpoint rate for all continuous fields.
    """
    return smx.ExplicitRungeKutta(stages=((0.5,),), weights=(0.0, 1.0))


def check_custom_method(run, array, host):
    """Test a user method and a weighted three-stage formula on the rotor.

    Args:
        run: Two worlds in double precision.
        array: Convert nested lists to native arrays.
        host: Return values for comparison with NumPy.
    """
    params = run.parameters()
    state = run.state(params)
    control = run.control(motor=array([[1.0], [2.0]]))
    method = midpoint()
    assert isinstance(method, smx.IntegrationMethod)
    solver = run.integrator(method, dt=0.01)
    assert isinstance(solver, smx.Integrator)
    backend = run._ops.integration
    with patch.object(backend, "combine", wraps=backend.combine) as combine:
        first = solver.step(params, state, control)
    np.testing.assert_allclose(
        [call.kwargs["elapsed"] for call in combine.call_args_list], [0.005, 0.01]
    )
    np.testing.assert_allclose(host(first.actuator_state), [[0.375], [0.75]])
    np.testing.assert_allclose(host(first.v), [[0.0025], [0.005]])
    np.testing.assert_allclose(host(first.q), 0)
    split = solver.rollout(params, state, control, duration=0.01, save_at=[0.0])
    rest = solver.resume(split.continuation, params, control, duration=0.01)
    second = solver.step(params, first, control)
    for name in ("q", "v", "actuator_state", "time"):
        np.testing.assert_allclose(
            host(getattr(rest.continuation.state, name)), host(getattr(second, name))
        )
    # Kutta's third-order method has a negative trial coefficient and
    # weights on all stages. Check against the cubic Taylor polynomial.
    kutta = run.integrator(
        smx.ExplicitRungeKutta(
            stages=((0.5,), (-1.0, 2.0)), weights=(1 / 6, 2 / 3, 1 / 6)
        ),
        dt=0.01,
    )
    final = kutta.rollout(params, state, control, duration=0.01).continuation.state
    np.testing.assert_allclose(
        host(final.actuator_state)[:, 0],
        np.array([1, 2]) * (0.5 - 0.5**2 / 2 + 0.5**3 / 6),
    )
    np.testing.assert_allclose(
        host(final.q)[:, 0], np.array([1, 2]) * 0.01**3 / (6 * 0.02)
    )
    # A four-stage method can have different weights from classical RK4.
    three_eighths = run.integrator(
        smx.ExplicitRungeKutta(
            stages=((1 / 3,), (-1 / 3, 1.0), (1.0, -1.0, 1.0)),
            weights=(1 / 8, 3 / 8, 3 / 8, 1 / 8),
        ),
        dt=0.01,
    )
    trial = three_eighths.step(params, state, control)
    np.testing.assert_allclose(
        host(trial.actuator_state)[:, 0],
        np.array([1, 2]) * (1 - (1 - 0.5 + 0.5**2 / 2 - 0.5**3 / 6 + 0.5**4 / 24)),
    )
    with pytest.raises(smx.UnsupportedQueryError):
        run.integrator(object(), dt=0.01)
    incomplete = SimpleNamespace(bind=lambda runtime, *, dt: object())
    with pytest.raises(TypeError, match="step, rollout and resume"):
        run.integrator(incomplete, dt=0.01)
    with pytest.raises(ValueError, match="coefficients"):
        smx.ExplicitRungeKutta(stages=((1, 0),), weights=(0, 1))
    with pytest.raises(ValueError, match="coefficients"):
        smx.ExplicitRungeKutta(stages=((np.nan,),), weights=(0.0, 1.0))
    with pytest.raises(ValueError, match="weight"):
        smx.ExplicitRungeKutta(stages=(), weights=(np.inf,))
    with pytest.raises(ValueError, match="weight"):
        smx.ExplicitRungeKutta(stages=((0.5,),), weights=(0.5, 0.6))
