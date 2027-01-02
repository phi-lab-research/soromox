"""Physical references shared by JAX and Warp controllers."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

import soromox as smx
from soromox import model as sm
from tests.cases.mechanisms import compliant_arm
from tests.execution.integration_cases import rotor


def direct_rotor() -> sm.Model:
    """Create a unit rotor with a signed motor.

    Returns:
        A one-coordinate direct effort model.
    """
    model = rotor()
    return model.spec.with_actuators(
        replace(model.spec.actuators[0], command_filter=None)
    ).build()


def check_feedback(backend: str, device: str, host: Callable) -> None:
    """Check force allocation, every control space and sampled step timing.

    Args:
        backend: Backend to exercise.
        device: CPU or CUDA.
        host: Array conversion after execution.
    """
    model = direct_rotor()
    run = model.prepare(backend=backend, device=device, dtype="float64", num_worlds=2)
    p = run.parameters()

    def row(x: float) -> object:
        """Create a shared scalar input.

        Args:
            x: Scalar value.

        Returns:
            Shared device row.
        """
        return run.import_arrays(np.full((1, 1), float(x)))

    x = run.state(p, q=row(0.1), v=row(0.2))
    for law in (
        smx.control.ComputedTorqueTracker,
        smx.control.FeedforwardCompensationTracker,
        smx.control.MixedStateFeedbackTracker,
        smx.control.ImpedanceTracker,
        smx.control.GravityCancellationRegulator,
        smx.control.ActuationSpaceImpedanceTracker,
    ):
        c = run.controller(law(model=model, joints=[model.spec.root_joint]))
        g = c.parameters(kp=row(2), kd=row(3))
        z = c.state()
        ref = c.reference(q=row(0.3), v=row(0.4), a=row(0.5))
        u, check = c.evaluate(p, g, x, z, ref)
        check.raise_if_failed()
        dynamic = law in (
            smx.control.ComputedTorqueTracker,
            smx.control.FeedforwardCompensationTracker,
            smx.control.MixedStateFeedbackTracker,
        )
        np.testing.assert_allclose(host(u.u), 1.5 if dynamic else 1.0)
    c = run.controller(smx.control.ComputedTorqueTracker(model=model))
    u, _ = c.step(p, g, x, z, ref, dt=0.01)
    solver = run.integrator(smx.SemiImplicitEuler(), dt=0.0001)
    manual = solver.rollout(p, x, u, duration=0.01).continuation.state
    loop = solver.closed_loop(c, control_dt=0.01)
    result, _, held = loop.step(p, g, x, z, ref)
    np.testing.assert_allclose(host(held.u), 1.5)
    np.testing.assert_allclose(host(result.q), host(manual.q))
    np.testing.assert_allclose(host(result.v), 0.215)
    np.testing.assert_allclose(host(result.time), 0.01)
    with pytest.raises(ValueError, match="align"):
        solver.closed_loop(c, control_dt=0.00015)
    with pytest.raises(ValueError, match="state_map"):
        run.controller(smx.control.ComputedTorqueTracker(model=direct_rotor()))
    with pytest.raises(smx.UnsupportedQueryError, match="command_map"):
        filtered = rotor()
        filtered.prepare(backend=backend, device=device).controller(
            smx.control.ComputedTorqueTracker(model=filtered)
        )
    # A point on the unit circle has tangent (-sin(q), cos(q), 0).
    op = run.controller(
        smx.control.OperationalSpaceImpedanceTracker(
            model=model, target=model.spec.root.tip
        )
    )
    ones = run.import_arrays(np.ones((1, 3)))
    zero = run.import_arrays(np.zeros((1, 3)))
    u, check = op.evaluate(
        p, op.parameters(kp=ones, kd=ones), x, z, op.reference(q=ones, v=zero)
    )
    check.raise_if_failed()
    np.testing.assert_allclose(host(u.u), np.cos(0.1) - np.sin(0.1) - 0.2)
    singular = p.at[model.spec.actuators[0]].set(gear=run.import_arrays(np.zeros(1)))
    _, check = c.evaluate(singular, g, x, z, ref)
    assert np.all(host(check.code) != 0)


def check_mixed_feedback(backend: str, device: str, host: Callable) -> None:
    """Verify mixed feedback and transmission order on a two-axis mechanism.

    Args:
        backend: Backend under test.
        device: CPU or GPU.
        host: Host array conversion.
    """
    spec = compliant_arm()
    joints = [layout.joint for layout in spec.build().joint_layouts]
    drives = [
        sm.ActuatorSpec(
            "motor_" + joint.name,
            transmission=sm.FixedRatioTransmission(joint.coordinate(), gear=gear),
            model=sm.DirectEffort(),
        )
        for joint, gear in zip(joints[::-1], (-2.0, 3.0), strict=True)
    ]
    m = spec.with_actuators(*drives).build()
    run = m.prepare(backend=backend, device=device, dtype="float64")
    ctrl = run.controller(smx.control.MixedStateFeedbackTracker(model=m, joints=joints))
    p = run.parameters()
    q, v, a, v_ref, zeros = [
        run.import_arrays(np.array([values]))
        for values in ((0.1, 0.5), (0.3, 0.4), (-0.3, 0.7), (0.5, -0.2), (0.0, 0.0))
    ]
    x = run.state(p, q=q, v=v)
    ref = ctrl.reference(q=zeros, v=v_ref, a=a)
    g = ctrl.parameters(kp=zeros, kd=zeros)
    u, status = ctrl.evaluate(p, g, x, ctrl.state(), ref)
    status.raise_if_failed()
    expected = (
        host(run.inertia_matrix(p, x))[0] @ host(a)[0]
        + host(run.coriolis_matrix(p, x))[0] @ host(v_ref)[0]
        + host(run.gravity_force(p, x))[0]
        + host(run.elastic_force(p, run.state(p)))[0]
        + host(run.damping_matrix(p, x))[0] @ host(v_ref)[0]
    )
    np.testing.assert_allclose(host(u.u)[0], expected[::-1] / [-2.0, 3.0], atol=1e-10)
    ctrl = run.controller(smx.control.GravityCancellationRegulator(model=m))
    u, status = ctrl.evaluate(p, g, x, ctrl.state(), ref)
    status.raise_if_failed()
    np.testing.assert_allclose(
        host(u.u)[0], host(run.gravity_force(p, x))[0, ::-1] / [-2.0, 3.0], atol=1e-10
    )
