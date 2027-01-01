"""Ordinary solver calls must work without differentiation services."""

from importlib import import_module
from importlib.util import find_spec

import pytest

import soromox as smx
from soromox import model as sm
from tests.cases.mechanisms import bending_rod, compliant_arm


def _forbid_autodiff(*args: object, **kwargs: object) -> None:
    """Reject an attempted differentiation during ordinary execution.

    Args:
        *args: Positional arguments to the intercepted transform.
        **kwargs: Keyword arguments to the intercepted transform.

    Raises:
        AssertionError: Always, with the attempted operation in the traceback.
    """
    raise AssertionError("Autodiff entered an ordinary forward operation")


def check_forward_execution(
    monkeypatch: pytest.MonkeyPatch, backend: str, solver: str, device: str
) -> None:
    """Exercise a strain field, implicit step and welded mechanism with AD disabled.

    Args:
        monkeypatch: Restore the backend functions after the test.
        backend: Numerical backend.
        solver: Forward dynamics solver.
        device: CPU or CUDA device.
    """
    native = pytest.importorskip(backend)
    if backend == "jax":
        # Equinox registers transform types at import time. Guard execution after registration.
        if find_spec("diffrax") is not None:
            import_module("diffrax")
        for name in (
            "grad",
            "jacfwd",
            "jacobian",
            "jacrev",
            "jvp",
            "vjp",
            "linearize",
            "hessian",
            "value_and_grad",
        ):
            monkeypatch.setattr(native, name, _forbid_autodiff)
    else:
        monkeypatch.setattr(native.Tape, "__init__", _forbid_autodiff)
        monkeypatch.setattr(native.Tape, "backward", _forbid_autodiff)
        monkeypatch.setattr(native, "grad", _forbid_autodiff)
    model = bending_rod(rolling=False, plane=None, order=1)
    run = model.prepare(backend=backend, device=device, forward_dynamics_solver=solver)
    params = run.parameters()
    state = run.state(params)
    tip = model.spec.links[0].tip
    run.forward_kinematics(params, state, tip)
    run.jacobian(params, state, tip)
    acceleration = run.forward_dynamics(params, state)
    run.inverse_dynamics(params, state, acceleration)
    if backend == "jax":
        run.stiffness_matrix(params, state)
        run.damping_matrix(params, state)
        run.coriolis_matrix(params, state)
        run.kinetic_energy(params, state)
    for method in (smx.SemiImplicitEuler(), smx.LinearlyImplicitEuler(), smx.RK4()):
        integrator = run.integrator(method, dt=1e-4)
        integrator.rollout(params, state, duration=2e-4)
        if backend == "warp" and device != "cpu":
            with native.ScopedCapture(device=device) as capture:
                _, status = integrator.rollout(
                    params, state, duration=2e-4, errors="return"
                )
            native.capture_launch(capture.graph)
            status.raise_if_failed()

    tree = compliant_arm()
    drive = sm.ActuatorSpec(
        "motor",
        transmission=sm.FixedRatioTransmission(tree.joints[0].coordinate()),
        model=sm.DirectEffort(),
    )
    actuated = (
        tree.with_actuators(drive)
        .build()
        .prepare(backend=backend, device=device, forward_dynamics_solver=solver)
    )
    params = actuated.parameters()
    state = actuated.state(params)
    actuated.actuation_force(params, state, actuated.control())
    actuated.transmission_rates(params, state)
    closed = tree.constrain(
        "weld",
        sm.world_frame.offset(sm.Transform(xyz=(0.9, 0, 0))),
        tree.links[1].tip,
        kind="weld",
    )
    run = closed.build().prepare(
        backend=backend, device=device, forward_dynamics_solver=solver
    )
    params = run.parameters()
    state = run.state(params)
    run.constraint_equations(params, state)
    run.project_state(params, state)
    run.forward_dynamics(params, state)
