"""Check recorded products against closed form dynamics and virtual work."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import soromox as smx
from soromox import model as sm
from soromox.execution.runtime import ModelRuntime
from tests.cases.mechanisms import compliant_arm, filtered_flexor
from tests.execution.integration_cases import midpoint, rotor


def check_products(
    prepare: Callable[[sm.Model], ModelRuntime],
    array: Callable[..., Any],
    host: Callable[[Any], np.ndarray],
) -> None:
    """Compare products on the articulated and tendon examples.

    Args:
        prepare: Bind two worlds in float64.
        array: Native array constructor.
        host: Convert to NumPy.

    Returns:
        None. Check the analytical products and transpose identities.
    """
    model = compliant_arm().build()
    run = prepare(model)
    link = model.spec.links[1]
    mass = model.parameters[link].mass
    p = run.parameters().at[link].set(mass=array([0.7, 0.9]))
    x = run.state(p)
    direction = p.tangent({mass: array([1.0, 1.0])})
    op = run.query("forward_dynamics", wrt=(mass,))
    assert op.explain()["derivative_mode"] == "mixed"
    with pytest.raises(ValueError, match="mixed"):
        run.query("forward_dynamics", derivative_mode="invalid")
    a, linear = op.linearize(p, x, external_force=array([[1.0, 0.0]]))
    expected = 9.81 * 0.2 * 0.02 / (0.02 + np.array([0.7, 0.9]) * 0.04) ** 2
    seed = array([[0.0, 1.0], [0.0, 1.0]])
    with linear:
        for _ in range(2):
            np.testing.assert_allclose(
                host(linear.jvp(params=direction))[:, 1], expected
            )
            np.testing.assert_allclose(
                host(linear.vjp(seed).params[link].mass), expected
            )
        with pytest.raises(ValueError):
            linear.vjp(array([[1.0]]))
    with pytest.raises(RuntimeError):
        linear.vjp(seed)
    with pytest.raises(smx.UnsupportedQueryError):
        run.query("forward_dynamics", derivative_mode="analytic")
    automatic = run.query("forward_dynamics", derivative_mode="autodiff", wrt=(mass,))
    assert automatic.explain()["derivative_mode"] == "autodiff"
    with automatic.linearize(p, x, external_force=array([[1.0, 0.0]]))[1] as linear:
        np.testing.assert_allclose(host(linear.jvp(params=direction))[:, 1], expected)
        np.testing.assert_allclose(host(linear.vjp(seed).params[link].mass), expected)
    _, terms = run.query("dynamics_terms", wrt=(mass,)).jvp(
        p, x, tangents={"params": direction}
    )
    np.testing.assert_allclose(host(terms.inertia_matrix)[:, 1, 1], 0.04)
    np.testing.assert_allclose(host(terms.gravity_force)[:, 1], -9.81 * 0.2)
    np.testing.assert_allclose(host(terms.coriolis_force), 0.0)
    np.testing.assert_allclose(host(terms.passive_force), 0.0)
    _, effort = run.query("inverse_dynamics", wrt=(mass,)).jvp(
        p, x, a, tangents={"params": direction}
    )
    np.testing.assert_allclose(host(effort)[:, 1], host(a)[:, 1] * 0.04 - 9.81 * 0.2)
    model = filtered_flexor().build(
        spatial_discretization=sm.GVS.legendre(order=0, strain_components=("kappa_z",))
    )
    run = prepare(model)
    density = model.parameters[model.spec.root].density
    p = run.parameters()
    x = run.state(p, q=array([[0.02]]), v=array([[0.1]]))
    u = run.control(flexor=array([[1.0]]))
    solver = run.integrator(smx.RK4(), dt=0.0001)
    for mode in ("mixed", "autodiff"):
        step = solver.query(
            "step", derivative_mode=mode, wrt=("state", density, "control")
        )
        assert step.explain()["derivative_mode"] == mode
        y, linear = step.linearize(p, x, u)
        with linear:
            dy = linear.jvp(state=x.tangent(q=array([[1.0], [1.0]])))
            grad = linear.vjp(y.tangent(v=array([[1.0], [1.0]])))
            du = u.tangent(flexor=array([[1.0]]))
            response = host(linear.jvp(control=du).v)
            assert np.any(response)
            np.testing.assert_allclose(
                host(grad.control.flexor), response.sum(), rtol=1e-8
            )
            np.testing.assert_allclose(host(dy.v), -0.02851443, rtol=2e-6)
            np.testing.assert_allclose(host(grad.state.q), host(dy.v), rtol=1e-9)
            np.testing.assert_allclose(
                host(grad.params[model.spec.root].density), 2 * 4.55013874e-7, rtol=1e-6
            )

    # For midpoint, dv_next/dz = dt * (1 - dt / (2 * time_constant)).
    run = prepare(rotor())
    p = run.parameters()
    x = run.state(p)
    u = run.control(motor=array([[1.0], [2.0]]))
    seed = array([[1.0], [1.0]])
    rates = run.query("state_derivative", wrt=("state", "control"))
    with rates.linearize(p, x, u)[1] as record:
        change = record.jvp(
            state=x.tangent(actuator_state=seed), control=u.tangent(motor=seed)
        )
        np.testing.assert_allclose(host(change.v_dot), 1.0)
        np.testing.assert_allclose(host(change.actuator_state_dot), 0.0)
        adjoint = record.vjp(change)
        np.testing.assert_allclose(host(adjoint.state.actuator_state), 1.0)
    # Only the partitioned step feeds the new velocity into q for Euler.
    explicit = smx.ExplicitRungeKutta(stages=(), weights=(1.0,))
    for method, dq, dv in (
        (explicit, 0.0, 0.01),
        (smx.SemiImplicitEuler(), 0.0001, 0.01),
        (midpoint(), 0.00005, 0.0075),
    ):
        solver = run.integrator(method, dt=0.01)
        step = solver.query("step", wrt=("state",))
        y, linear = step.linearize(p, x, u)
        with linear:
            dy = linear.jvp(state=x.tangent(actuator_state=seed))
            grad = linear.vjp(y.tangent(q=seed, v=seed))
            np.testing.assert_allclose(host(dy.q), dq)
            np.testing.assert_allclose(host(dy.v), dv)
            np.testing.assert_allclose(host(grad.state.actuator_state), dq + dv)
            np.testing.assert_allclose(host(grad.state.v), 1.01)
