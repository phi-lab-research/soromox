"""Shared public frontend examples for both numerical backends."""

from collections.abc import Callable
from typing import Any, Literal

import soromox.model as sm
from soromox import RK4
from soromox.execution.integration import Rollout
from soromox.rendering.geometry import GeometryRequest


def bending_rod() -> sm.Model:
    """Build a 20 cm tendon driven rod.

    Returns:
        One bending mode with a filtered 3 mm offset tendon.
    """
    rod = sm.LinkSpec(
        "rod",
        length=0.2,
        density=1050.0,
        material=sm.IsotropicMaterial(2e6, 0.45),
        cross_section=sm.CrossSection.rectangular(height=0.012, width=0.008),
    )
    offset = (0.003, 0.0)
    span = sm.Span(
        rod.frame(fraction=0, offset_yz=offset),
        rod.frame(fraction=1, offset_yz=offset),
        routing=sm.routing.PrescribedPath.linear(intercept_yz=offset),
    )
    drive = sm.ActuatorSpec(
        "motor",
        model=sm.DirectEffort(),
        transmission=sm.Tendon(span),
        command_filter=sm.FirstOrderFilter(0.02),
    )
    return sm.ModelSpec(rod, actuators=[drive], gravity=(0.0, 0.0, 0.0)).build(
        spatial_discretization=sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    )


def articulated() -> sm.Model:
    """Build two rigid bodies with joint compliance.

    Returns:
        An actuated shoulder and a passive elbow.
    """
    upper = sm.LinkSpec(
        "upper",
        mass=1.0,
        com=(0.25, 0, 0),
        tip=(0.5, 0, 0),
        inertia_com=sm.diagonal_inertia(0.02, 0.03, 0.04),
    )
    lower = sm.LinkSpec(
        "lower",
        mass=0.8,
        com=(0.2, 0, 0),
        tip=(0.4, 0, 0),
        inertia_com=sm.diagonal_inertia(0.01, 0.02, 0.03),
    )
    shoulder = sm.JointSpec.revolute(
        "shoulder", axis=(0, 0, 1), stiffness=0.5, damping=0.02
    )
    elbow = sm.JointSpec.revolute("elbow", axis=(0, 1, 0), stiffness=0.3, damping=0.01)
    motor = sm.ActuatorSpec(
        "motor", model=sm.DirectEffort(), transmission=sm.JointEffort(shoulder)
    )
    return (
        sm.ModelSpec(upper, root_joint=shoulder, actuators=[motor])
        .attach(lower, parent=upper.tip, joint=elbow)
        .build()
    )


def simulate(
    model: sm.Model,
    backend: Literal["jax", "warp"],
    array: Callable[..., Any],
    worlds: int = 2,
) -> Rollout:
    """Evaluate poses, loads and an RK4 trajectory.

    Args:
        model: Built rod or articulated mechanism.
        backend: JAX or Warp.
        array: Double precision CPU constructor.
        worlds: Number of independent instances.

    Returns:
        Rollout with worlds first, samples second and a checkpoint at 10 ms.
    """
    run = model.prepare(
        backend=backend, device="cpu", dtype="float64", num_worlds=worlds
    )
    params = run.parameters()
    link = model.spec.links[-1]
    if link.length:
        params = params.at[link].set(
            density=array([1050.0 + 50 * i for i in range(worlds)])
        )
        geometry = GeometryRequest(("centerline", "surface")).bind(run)
        target = link.frame(fraction=((0.0, 0.5, 1.0),))
        vertices = geometry["section_contours"](
            params, run.state(params), target, points=4
        )
        assert vertices.shape == (worlds, 3, 4, 3)
    else:
        params = params.at[link].set(mass=array([0.7 + 0.2 * i for i in range(worlds)]))
        geometry = GeometryRequest(("joint_frames",)).bind(run)
        target = model.spec.joints[-1].child_anchor
    state = run.state(params)
    control = run.control(motor=array([[1.0]]))
    pose = geometry["forward_kinematics"](params, state, target)
    assert pose.shape[0] == worlds
    rates = run.state_derivative(params, state, control)
    effort = run.inverse_dynamics(params, state, rates.v_dot)
    assert effort.shape == state.v.shape
    solver = run.integrator(RK4(), dt=0.0001)
    return solver.rollout(params, state, control, duration=0.01, save_dt=0.001)
